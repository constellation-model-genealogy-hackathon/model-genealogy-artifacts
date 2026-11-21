from weakref import ref

import pytest
import torch
from torch.nn import functional as F

from genealogy_artifacts.fused_loss import patch_fused_loss
from genealogy_artifacts.packing import collate


@pytest.mark.parametrize("contiguous", [False, True])
def test_fused_loss_preserves_assistant_mask_and_global_denominator(contiguous):
    class TinyDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            from types import SimpleNamespace

            self.config = SimpleNamespace()
            self.base_model = torch.nn.Embedding(8, 4)
            self.head = torch.nn.Linear(4, 8, bias=False)
            self.base_model.forward = lambda input_ids, **kwargs: SimpleNamespace(
                last_hidden_state=F.embedding(input_ids, self.base_model.weight)
            )

        def get_output_embeddings(self):
            return self.head

        def forward(self, input_ids, **kwargs):
            return self.head(self.base_model(input_ids).last_hidden_state)

    def summed_cross_entropy(weight, hidden, target, bias):
        if not contiguous:
            assert decoder_output() is None
        return F.cross_entropy(F.linear(hidden, weight, bias), target, reduction="sum")

    rows = [
        {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]},
    ]
    if not contiguous:
        rows.append({"input_ids": [2, 1, 4], "labels": [-100, -100, 4]})
    device = torch.device("cpu")
    reference = TinyDecoder()
    # Set weights explicitly in the separately constructed mock decoder, so its
    # test forward closure references the right instance.
    model = TinyDecoder()
    model.load_state_dict(reference.state_dict())
    original_decoder = model.base_model.forward
    decoder_output = None

    def track_decoder_output(*args, **kwargs):
        nonlocal decoder_output
        output = original_decoder(*args, **kwargs)
        decoder_output = ref(output.last_hidden_state)
        return output

    model.base_model.forward = track_decoder_output
    patch_fused_loss(model, summed_cross_entropy)
    packed = collate(rows, device, "eager", preselect_labels=True)
    positions = packed["loss_hidden_positions"]
    if contiguous:
        assert positions == slice(1, 3)
        assert packed["loss_targets"].tolist() == [3, 4]
    else:
        assert positions.tolist() == [1, 2, 5]
        assert packed["loss_targets"].tolist() == [3, 4, 4]
    cost = model(**packed, num_items_in_batch=7).loss
    logits = reference(packed["input_ids"])
    labels = collate(rows, device, "eager")["labels"]
    expected = (
        F.cross_entropy(
            logits[:, :-1].reshape(-1, 8),
            labels[:, 1:].reshape(-1),
            reduction="sum",
        )
        / 7
    )
    torch.testing.assert_close(cost, expected)
    cost.backward()
    expected.backward()
    for actual, target in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, target.grad)
    model.zero_grad(set_to_none=True)
    empty = collate([], device, "eager", preselect_labels=True)
    loss = model(**empty, num_items_in_batch=7).loss
    loss.backward()
    assert loss.item() == 0
    assert all(not parameter.grad.any() for parameter in model.parameters())


def test_best_fit_packing_keeps_every_sequence_inside_its_context():
    from genealogy_artifacts.packing import best_fit_packs, next_fit_packs

    lengths = [6] * 64 + [4] * 64
    packed = best_fit_packs(lengths, 10)
    assert packed == best_fit_packs(lengths, 10)
    assert len(packed) == 64 < len(next_fit_packs(lengths, 10))
    assert sorted(index for pack in packed for index in pack) == list(
        range(len(lengths))
    )
    assert all(sum(lengths[index] for index in pack) == 10 for pack in packed)
    assert packed[:2] == [[0, 64], [1, 65]]
    assert best_fit_packs(lengths, 10, window=64) == [
        [index] for index in range(64)
    ] + [[index, index + 1] for index in range(64, 128, 2)]


def test_packed_epoch_schedule_matches_a_materialized_repeat():
    from genealogy_artifacts.packing import PackedData

    rows = [
        {"request_id": str(i), "input_ids": [0] * (i + 2), "supervised_tokens": i + 1}
        for i in range(5)
    ]
    packs = [[0, 3], [1], [4, 2]]
    virtual = PackedData(rows, packs, "digest", epochs=4)
    materialized = PackedData(rows, packs * 4, "digest")
    assert len(virtual.packs) == 3
    assert len(virtual) == len(materialized) == 12
    assert virtual.steps(5) == materialized.steps(5) == 3
    for position in range(14):
        assert virtual.next_request(position) == materialized.next_request(position)
        for width in (1, 2, 5, 12):
            assert virtual.microbatch(position, width) == materialized.microbatch(
                position, width
            )
            assert virtual.statistics(position, width) == materialized.statistics(
                position, width
            )
    assert virtual.statistics(11, 5) == {
        "examples": 2,
        "input_tokens": 10,
        "supervised_tokens": 8,
        "causal_attention_pairs": 31,
    }
    assert virtual.statistics(2, 4) == {
        "examples": 7,
        "input_tokens": 30,
        "supervised_tokens": 23,
        "causal_attention_pairs": 86,
    }


def test_fused_chunk_multiplier_is_inherited_and_cannot_change_on_resume():
    from types import SimpleNamespace

    from genealogy_artifacts.training import fused_loss_chunk_multiplier

    args = SimpleNamespace(loss="fused", fused_loss_chunk_multiplier=None)
    assert fused_loss_chunk_multiplier(args, {}) == 1
    assert fused_loss_chunk_multiplier(args, {"fused_loss_chunk_multiplier": 4}) == 4
    args.fused_loss_chunk_multiplier = 2
    assert fused_loss_chunk_multiplier(args) == 2
    with pytest.raises(ValueError, match="Cannot change.*on resume"):
        fused_loss_chunk_multiplier(args, {"fused_loss_chunk_multiplier": 4})
    args.loss = "chunked"
    with pytest.raises(ValueError, match="requires --loss fused"):
        fused_loss_chunk_multiplier(args)


@pytest.mark.parametrize("pin_memory", [False, True])
def test_flash_collation_preserves_sequence_positions_and_sparse_targets(
    monkeypatch, pin_memory
):
    calls = []
    allocations = []
    original_to = torch.Tensor.to
    original_empty = torch.empty

    def empty(*args, **kwargs):
        requested = kwargs.pop("pin_memory", False)
        tensor = original_empty(*args, **kwargs)
        if requested:
            allocations.append(tensor)
        return tensor

    def track(tensor, *args, **kwargs):
        calls.append((tensor.numel() * tensor.element_size(), kwargs))
        if pin_memory:
            assert tensor.data_ptr() == allocations[0].data_ptr()
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", track)
    monkeypatch.setattr(torch, "empty", empty)
    rows = iter(
        [
            {"input_ids": [1, 2, 3, 4], "labels": [-100, 2, -100, 4]},
            {"input_ids": [5, 6], "labels": [-100, 6]},
        ]
    )
    batch = collate(
        rows, "cpu", "flash_attention_2", preselect_labels=True, pin_memory=pin_memory
    )
    assert calls == [(160, {"device": "cpu", "non_blocking": True})]
    assert len(allocations) == int(pin_memory)
    expected = {
        "input_ids": [[1, 2, 3, 4, 5, 6]],
        "position_ids": [[0, 1, 2, 3, 0, 1]],
        "loss_hidden_positions": [0, 2, 4],
        "loss_targets": [2, 4, 6],
    }
    for key, values in expected.items():
        assert batch[key].is_contiguous()
        torch.testing.assert_close(batch[key], torch.tensor(values, dtype=torch.long))
    assert batch["cu_seq_lens_q"] is batch["cu_seq_lens_k"]
    torch.testing.assert_close(
        batch["cu_seq_lens_q"], torch.tensor([0, 4, 6], dtype=torch.int32)
    )
    assert batch["max_length_q"] == batch["max_length_k"] == 4


def test_packed_validation_checks_row_boundaries_in_sliced_arrow_batches(monkeypatch):
    import pyarrow as pa

    from genealogy_artifacts import packing

    def batch_rows(labels, counts):
        batch = pa.record_batch(
            [
                pa.array(["outside", "first", "second"]),
                pa.array([[None], [1, 2, 3], [4, 5]], type=pa.list_(pa.int32())),
                pa.array([[None], *labels], type=pa.list_(pa.int32())),
                pa.array([0, *counts], type=pa.int32()),
            ],
            names=["request_id", "input_ids", "labels", "supervised_tokens"],
        ).slice(1)
        monkeypatch.setattr(packing, "frozen_batches", lambda *args: iter([batch]))
        return list(packing.packed_rows(None, {}, limits=(3, 6, 6)))

    rows = batch_rows([[-100, 2, 3], [-100, 5]], [2, 1])
    assert [row["input_ids"].tolist() for row in rows] == [[1, 2, 3], [4, 5]]
    assert [row["labels"].tolist() for row in rows] == [[-100, 2, 3], [-100, 5]]
    assert all(not row["input_ids"].flags.writeable for row in rows)
    with pytest.raises(ValueError, match="Invalid packed example second"):
        batch_rows([[-100, 2, 3], [-100, 4]], [2, 1])
    with pytest.raises(ValueError, match="Invalid packed example first"):
        batch_rows([[-100, 2, 3], [-100, 5]], [1, 2])
    with pytest.raises(ValueError, match="Invalid packed example first"):
        batch_rows([[-100, 2], [-100, 5, 5]], [1, 2])
    with pytest.raises(ValueError, match="missing tokens"):
        batch_rows([[-100, 2, None], [-100, 5]], [2, 1])
