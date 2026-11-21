import io
import mmap
import os
import shlex
import shutil
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from genealogy_artifacts.adam_moment_codec import BF16MomentCodec, CompressedAdamMoments
from genealogy_artifacts.adam_moments import FileBackedAdamMoments
from genealogy_artifacts.fused_cpu_adam import (
    configure_fused_cpu_adam,
    supports_fused_cpu_adam,
)


@pytest.mark.skipif(not hasattr(mmap, "MADV_WILLNEED"), reason="Requires madvise")
def test_compressed_adam_read_ahead_stays_inside_its_budget_and_allocation():
    page = os.sysconf("SC_PAGE_SIZE")
    controller = CompressedAdamMoments(None, prefetch_bytes=3 * page)
    requests = []

    def advise(start, length, mode):
        requests.append((start, length, mode))
        return 0

    controller._madvise = advise
    first = torch.empty(4 * page, dtype=torch.bfloat16)
    second = torch.empty_like(first)
    param = object()
    optimizer = SimpleNamespace(
        state={
            param: {
                "packed_exp_avg": [(first, (0, first.nbytes))],
                "packed_exp_avg_sq": [(second, (0, second.nbytes))],
            }
        }
    )
    controller.prefetch_initial(optimizer, [param])
    [(start, length, mode)] = requests
    assert start % page == 0
    assert (
        first.data_ptr() <= start <= start + length <= first.data_ptr() + first.nbytes
    )
    assert length == controller.prefetched_bytes == 3 * page
    assert mode == mmap.MADV_WILLNEED


@pytest.mark.parametrize(
    "size,storage",
    [
        (256, None),
        (256, "file"),
        (33, None),
        (543, "file"),
        (7, None),
        (543, "compressed"),
        (7, "compressed"),
        (543, "compressed_file"),
        (543, "discard"),
        (2**20 + 16, "compressed_chunk_local"),
        (543, "compressed_chunk_local"),
        (16384 + 17, "compressed_prefetch"),
        (16384 + 17, "compressed_escape"),
        (16384 + 17, "compressed_direct"),
        (2**20 + 17, "compressed_implicit_sign"),
        (543, "compressed_weights"),
        (543, "compressed_weights_resident"),
    ],
)
def test_fused_cpu_adam_matches_stock_after_resume(
    tmp_path, monkeypatch, size, storage
):
    compiler = shlex.split(os.environ.get("CXX") or "c++")[0]
    implicit_sign = storage == "compressed_implicit_sign"
    exponent_escape = storage == "compressed_escape" or implicit_sign
    if not supports_fused_cpu_adam(
        exponent_escape=exponent_escape, implicit_sign=implicit_sign
    ) or not shutil.which(compiler):
        pytest.skip("Requires an AVX-512 host and C++ compiler")
    cpu_adam = pytest.importorskip("deepspeed.ops.adam").DeepSpeedCPUAdam
    resident_weights = storage == "compressed_weights_resident"
    packed_weights = storage == "compressed_weights" or resident_weights
    if packed_weights:
        if not torch.cuda.is_available():
            pytest.skip("Requires CUDA")
        pytest.importorskip("triton")
        from genealogy_artifacts.packed_weights import PackedWeights

        if resident_weights:
            monkeypatch.setattr(PackedWeights, "tile_elements", 256)

    rng = torch.Generator().manual_seed(12)
    weights = torch.randn(size, generator=rng, dtype=torch.bfloat16).mul_(0.02)
    grads = torch.randn((2, size), generator=rng, dtype=torch.bfloat16).mul_(0.002)

    class ZeroSubgroup:
        loss_scale = 1.0
        clip_grad = 1.0

        def __init__(self, weights, fused, codec=None, num_threads=None):
            self.weight_store = None
            if fused and packed_weights:
                self.weight_store = PackedWeights([weights.numel()], "cuda")
                self.weight_store.initialize(0, weights)
                self.parameter = torch.nn.Parameter(
                    weights.new_zeros(1).expand_as(weights)
                )
            else:
                self.parameter = torch.nn.Parameter(weights.clone())
            self.fp32_partitioned_groups_flat = [self.parameter]
            self.cuda_gradient = (
                torch.empty_like(weights, device="cuda")
                if fused and resident_weights
                else None
            )
            if self.cuda_gradient is not None:
                self.distill_unstaged_gpu_gradients = {0: self.cuda_gradient}
            self.optimizer = cpu_adam(
                [self.parameter],
                lr=2e-5,
                weight_decay=0.01,
                fp32_optimizer_states=False,
            )
            self.packed = (
                CompressedAdamMoments(
                    codec,
                    directory=tmp_path,
                    spill_parameters=[self.parameter]
                    if storage == "compressed_file"
                    else (),
                    chunk_local=storage == "compressed_chunk_local",
                    prefetch_bytes=512 * 2**20
                    if storage == "compressed_prefetch"
                    else 0,
                    cuda_streamed=packed_weights,
                )
                if codec is not None
                else None
            )
            self.counts = (
                configure_fused_cpu_adam(
                    self,
                    self.packed,
                    discard_moments=storage == "discard",
                    num_threads=num_threads,
                    packed_weights=self.weight_store,
                )
                if fused
                else None
            )

        def unscale_and_clip_grads(self, index, norm):
            clip = (norm / self.loss_scale + 1e-6) / self.clip_grad
            clip = torch.clamp(clip, min=1.0)
            self.fp32_partitioned_groups_flat[index].grad.mul_(
                1.0 / (clip * self.loss_scale)
            )

        def update(self, grad, norm):
            if self.cuda_gradient is None:
                self.parameter.grad = grad.clone()
            else:
                self.cuda_gradient.copy_(grad)
            if self.packed and self.packed.prefetch_bytes:
                self.packed.prefetch_initial(self.optimizer, [self.parameter])
            self.unscale_and_clip_grads(0, torch.tensor(norm))
            self.optimizer.step()
            self.parameter.grad = None

        def weights(self):
            if self.weight_store is None:
                return self.parameter.detach()
            output = torch.empty_like(self.parameter, pin_memory=True)
            self.weight_store.load(0, 0, output)
            return output

        def assert_equal(self, other):
            assert torch.equal(self.weights(), other.weights())
            a = self.optimizer.state[self.parameter]
            b = other.optimizer.state[other.parameter]
            assert a["step"] == b["step"]
            for key in ("exp_avg", "exp_avg_sq"):
                moment = (
                    a[key].cpu()
                    if key in a
                    else codec.unpack(a["packed_" + key], self.parameter)
                )
                assert torch.equal(moment, b[key])
                if storage in {"compressed_chunk_local", "compressed_direct"}:
                    actual = a["packed_" + key]
                    control_codec = (
                        BF16MomentCodec() if storage == "compressed_direct" else codec
                    )
                    for (payload, offsets), (expected, expected_offsets) in zip(
                        actual,
                        control_codec.pack(b[key]),
                        strict=True,
                    ):
                        assert offsets == expected_offsets
                        assert torch.equal(
                            payload.view(torch.int16), expected.view(torch.int16)
                        )

    if storage == "compressed_file" or (
        storage == "compressed_chunk_local" and size == 543
    ):
        # Exercise multiple tiles inside one mapping, including a scalar tail.
        monkeypatch.setattr("genealogy_artifacts.adam_moment_codec.BATCH_ELEMENTS", 512)
    if storage == "compressed_prefetch":
        monkeypatch.setattr(
            "genealogy_artifacts.adam_moment_codec.BATCH_ELEMENTS", 8192
        )
    codec = (
        BF16MomentCodec(
            exponent_escape=exponent_escape,
            implicit_sign=implicit_sign,
            direct_pack=storage == "compressed_direct" or implicit_sign,
        )
        if storage and storage.startswith("compressed")
        else None
    )
    stock = ZeroSubgroup(weights, fused=False)
    fused = ZeroSubgroup(weights, fused=True, codec=codec)
    moments = (
        FileBackedAdamMoments(fused.optimizer, tmp_path) if storage == "file" else None
    )
    stock.update(grads[0], 0.8)
    fused.update(grads[0], 0.8)
    if storage == "discard":
        assert torch.equal(fused.parameter, stock.parameter)
        assert fused.optimizer.state[fused.parameter] == {"step": 1}
        assert fused.counts["stock_tail_elements"] == size % 16
        with pytest.raises(ValueError, match="requires a cold update"):
            fused.update(grads[1], 3.7)
        return
    fused.assert_equal(stock)

    state = io.BytesIO()
    torch.save(fused.optimizer.state_dict(), state)
    state.seek(0)
    resumed_codec = codec
    if implicit_sign:
        resumed_codec = BF16MomentCodec(
            exponent_escape=True,
            implicit_sign=True,
            direct_pack=True,
            num_threads=2,
            anonymous_tiles=True,
        )
    resumed = ZeroSubgroup(
        fused.weights(),
        fused=True,
        codec=resumed_codec,
        num_threads=2 if implicit_sign else None,
    )
    resumed.optimizer.load_state_dict(torch.load(state, weights_only=True))
    for trainer in (stock, fused, resumed):
        trainer.update(grads[1], 3.7)
    fused.assert_equal(stock)
    resumed.assert_equal(stock)
    assert fused.counts == {
        "fused": 2 if size >= 16 else 0,
        "stock": 2 if size < 16 else 0,
        "stock_tail_elements": 2 * (size % 16) if size >= 16 else 0,
        **({"cuda_retained": 2} if resident_weights else {}),
    }
    if moments is not None:
        assert moments.bytes == size * 4
        moments.close(fused.optimizer)
    for trainer in (fused, resumed):
        controller = trainer.packed
        if controller is not None:
            stats = controller.stats(trainer.optimizer)
            assert stats["dense_tile_bytes"] <= 4 * size
            if storage == "compressed_chunk_local":
                assert stats["chunk_local_tiles"] == 1
            if storage == "compressed_prefetch":
                assert stats["prefetched_bytes"] > 0
                assert stats["prefetch_errors"] == 0
            if storage == "compressed_file":
                assert stats["file_backed_packed_bytes"] == stats["packed_tensor_bytes"]
                assert stats["file_backing_capacity_bytes"] == size * 4
            else:
                assert stats["file_backing_capacity_bytes"] == 0
            controller.close(trainer.optimizer)
            assert not list(tmp_path.iterdir())


def test_bf16_moment_codec_preserves_all_bits_and_rejects_invalid_blocks():
    compiler = shlex.split(os.environ.get("CXX") or "c++")[0]
    if not supports_fused_cpu_adam() or not shutil.which(compiler):
        pytest.skip("Requires an AVX-512 host and C++ compiler")
    codec = BF16MomentCodec()
    patterns = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    source = torch.cat([patterns, torch.zeros(256, dtype=torch.int16), patterns[:13]])
    tensor = source.view(torch.bfloat16)
    packed = codec.pack(tensor)
    payload, _ = packed[0]
    assert payload.nbytes < tensor.nbytes
    assert torch.equal(codec.unpack(packed, tensor).view(torch.int16), source)

    mixed = patterns[
        torch.randperm(patterns.numel(), generator=torch.Generator().manual_seed(12))
    ]
    tensor = mixed.view(torch.bfloat16)
    raw = codec.pack(tensor)
    assert raw[0][0].nbytes == mixed.nbytes
    assert torch.equal(codec.unpack(raw, tensor).view(torch.int16), mixed)

    payload.view(torch.uint8)[1] = 254
    with pytest.raises(ValueError, match="Invalid compressed Adam moment block"):
        codec.unpack(packed, source.view(torch.bfloat16))


def test_exponent_escape_reduces_outliers_and_reads_legacy_streams():
    compiler = shlex.split(os.environ.get("CXX") or "c++")[0]
    if not supports_fused_cpu_adam(exponent_escape=True) or not shutil.which(compiler):
        pytest.skip("Requires AVX-512 VBMI2 and C++ compiler")
    legacy = BF16MomentCodec()
    escape = BF16MomentCodec(exponent_escape=True)
    # An isolated exponent outlier forces wider bit planes in each legacy block.
    exponent = torch.full((2, 256), 108, dtype=torch.int16)
    exponent[0, 3] = 99
    exponent[1, 7] = 83
    bits = (exponent << 7) | torch.arange(512, dtype=torch.int16).view(2, 256) % 128
    bits[1, ::2] |= -32768
    source = bits.flatten().view(torch.bfloat16)
    legacy_packed = legacy.pack(source)
    packed = escape.pack(source)
    payload, _ = packed[0]
    data = payload.view(torch.uint8)
    first_block_bytes = 3 + 256 + 3 * 32 + 1
    assert data[1].item() == 254 and data[first_block_bytes + 1].item() == 253
    assert payload.nbytes < legacy_packed[0][0].nbytes
    for state in (legacy_packed, packed):
        assert torch.equal(
            escape.unpack(state, source).view(torch.int16), bits.flatten()
        )
    data[2] = 0
    with pytest.raises(ValueError, match="Invalid compressed Adam moment block"):
        escape.unpack(packed, source)


@pytest.mark.parametrize("escape", [False, True])
def test_implicit_sign_preserves_negative_zero_and_reads_old_layout(escape):
    compiler = shlex.split(os.environ.get("CXX") or "c++")[0]
    if not supports_fused_cpu_adam(
        exponent_escape=escape, implicit_sign=True
    ) or not shutil.which(compiler):
        pytest.skip("Requires AVX-512, BMI2 and a C++ compiler")
    control = BF16MomentCodec(exponent_escape=escape, direct_pack=True)
    codec = BF16MomentCodec(
        exponent_escape=escape, implicit_sign=True, direct_pack=True
    )
    bits = torch.arange(256, dtype=torch.int16).remainder(128).repeat(3, 1) | (110 << 7)
    bits[:, 4] = 85 << 7
    bits[1, 17] = -32768
    flat = bits.flatten()
    source = flat.view(torch.bfloat16)
    previous = control.pack(source)
    packed = codec.pack(source)
    assert previous[0][0].nbytes - packed[0][0].nbytes == 64
    for state in (previous, packed):
        assert torch.equal(codec.unpack(state, source).view(torch.int16), flat)
    with pytest.raises(ValueError, match="Invalid compressed Adam moment block"):
        control.unpack(packed, source)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_indexed_cuda_adam_moment_roundtrip_and_bad_block_offset():
    pytest.importorskip("triton")
    from genealogy_artifacts.cuda_adam_moments import CudaStreamedAdam

    bits = torch.randint(0, 65536, (4 * 256 + 17,), dtype=torch.int32).to(torch.int16)
    bits[:256] = 0
    bits[256:512] = torch.arange(256, dtype=torch.int16).remainder(128) | (110 << 7)
    bits[259] = 85 << 7
    bits[517] = -32768
    source = bits.cuda().view(torch.bfloat16)
    streamed = CudaStreamedAdam(bits.numel())
    streamed.initialize()
    codec = streamed.codecs[0]
    offsets = codec.encode(source)
    torch.cuda.synchronize()
    data, indices = codec.download(offsets, anonymous_tiles=True)
    torch.cuda.synchronize()
    recovered = torch.empty_like(bits).view(torch.bfloat16)
    streamed.decode_host((data, indices), recovered)
    assert torch.equal(recovered.view(torch.int16), bits)
    corrupt = indices.clone()
    corrupt.view(torch.int32)[1] = -1
    with pytest.raises(ValueError, match="Invalid packed CUDA Adam moment block"):
        streamed.decode_host((data, corrupt), recovered)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_streamed_adam_weight_callbacks_match_dense_and_reject_bad_input():
    pytest.importorskip("triton")
    from genealogy_artifacts.cuda_adam_moments import CudaStreamedAdam

    count = 521
    adam = CudaStreamedAdam(count)
    dense = torch.linspace(-0.02, 0.03, count, dtype=torch.bfloat16).pin_memory()
    gradient = torch.linspace(0.003, -0.001, count, dtype=torch.bfloat16).pin_memory()
    packed = dense.cuda()
    hyper = (0.73, 2e-5, 0.9, 0.999, 1e-8, 0.01)
    dense_state = packed_state = None

    def load_weights(dest, _):
        dest.copy_(packed)

    def save_weights(updated):
        packed.copy_(updated)

    def load_gradient(dest, _):
        dest.copy_(gradient, non_blocking=True)

    for step in (1, 2):
        dense_state = adam.update(dense, gradient, dense_state, hyper, step)
        packed_state = adam.update_packed_weights(
            count,
            packed_state,
            hyper,
            step,
            load_weights=load_weights,
            save_weights=save_weights,
            load_gradient=load_gradient,
        )
        torch.testing.assert_close(
            packed.cpu().view(torch.int16), dense.view(torch.int16)
        )
        for actual, expected in zip(packed_state, dense_state, strict=True):
            for left, right in zip(actual, expected, strict=True):
                torch.testing.assert_close(
                    left.view(torch.int16), right.view(torch.int16)
                )

    def load_invalid_weights(dest, error):
        dest.zero_()
        error.fill_(1)

    def fail_if_called(_):
        pytest.fail("Invalid input must not be stored")

    with pytest.raises(ValueError, match="Invalid packed CUDA Adam input block"):
        adam.update_packed_weights(
            count,
            packed_state,
            hyper,
            3,
            load_weights=load_invalid_weights,
            save_weights=fail_if_called,
            load_gradient=load_gradient,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_packed_weight_initialization_reuses_staging_for_unordered_fragments(
    monkeypatch,
):
    pytest.importorskip("triton")
    from genealogy_artifacts.packed_weights import PackedWeights

    monkeypatch.setattr(PackedWeights, "tile_elements", 256)
    source = torch.arange(523, dtype=torch.bfloat16)
    store = PackedWeights([source.numel()], "cuda")

    def visit(write):
        for begin, end in ((300, 523), (120, 300), (0, 120)):
            write(0, begin, source[begin:end])

    store.initialize_fragments(visit)
    result = torch.empty_like(source, pin_memory=True)
    store.load(0, 0, result)
    assert torch.equal(result.view(torch.int16), source.view(torch.int16))
    assert store.setup_staging_peak == 512
    assert store.setup_mapped_fragments_peak > store.setup_staging_peak


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("storage", ["ram", "spill", "pinned", "deferred"])
def test_packed_adam_subgroup_updates_cross_tile_fetch_and_resume(
    monkeypatch, tmp_path, storage
):
    pytest.importorskip("triton")
    import genealogy_artifacts.adam_moment_codec as moments_module
    from genealogy_artifacts.gradient_accumulation import PackedGradientAccumulator
    from genealogy_artifacts.packed_weights import PackedWeights

    tile = 2**20
    monkeypatch.setattr(moments_module, "BATCH_ELEMENTS", tile)
    monkeypatch.setattr(PackedWeights, "tile_elements", tile)
    monkeypatch.setattr(PackedGradientAccumulator, "minimum_elements", 256)
    count = tile + 33
    dense = torch.nn.Parameter(
        torch.linspace(-0.02, 0.03, count, dtype=torch.bfloat16).pin_memory()
    )
    # Preserve the subgroup identity, shape and dtype with a two-byte placeholder.
    logical = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16).expand(count))
    assert logical.untyped_storage().nbytes() == 2
    hyper = (0.73, 2e-5, 0.9, 0.999, 1e-8, 0.01)
    store = PackedWeights([count], "cuda")
    store.initialize(0, dense.detach())
    assert store.stats()["pinned_bytes_saved"] > 0
    codec = BF16MomentCodec()
    controller = CompressedAdamMoments(
        codec,
        cuda_streamed=True,
        directory=tmp_path,
        spill_parameters=(logical,) if storage == "spill" else (),
        pinned_parameters=(logical,) if storage in ("pinned", "deferred") else (),
    )
    dense_state, packed_state = {}, {}

    def update_tail(weight, grad, moments):
        assert weight.numel() == 33
        weight.add_(grad * 0.001)
        for moment in moments:
            if not dense_state.get("step"):
                moment.zero_()
            moment.add_(grad * 0.01)

    @torch.no_grad()
    def update_pair(step):
        gradient = torch.full(
            (count,), 0.002 * step, dtype=torch.bfloat16, pin_memory=True
        )
        dense.grad = logical.grad = gradient
        native = (None, hyper, step)
        controller.defer_first_moments = False
        controller.update(dense, dense_state, update_tail, native_update=native)

        # Use the same cold/warm mode when the second subgroup uses the CPU tail.
        controller.defer_first_moments = storage == "deferred"
        controller.update(
            logical,
            packed_state,
            update_tail,
            native_update=native,
            load_weight=partial(store.load, 0),
            save_weight=partial(store.save, 0),
        )
        dense_state["step"] = packed_state["step"] = step
        for moment, key in enumerate(("packed_exp_avg", "packed_exp_avg_sq")):
            for size, dense_tile, packed_tile in zip(
                (tile, count - tile),
                dense_state[key],
                packed_state[key],
                strict=True,
            ):
                expected = torch.empty(size, dtype=torch.bfloat16)
                actual = torch.empty_like(expected)
                controller.decode_batch(dense_tile, expected)
                controller.decode_batch(packed_tile, actual, moment=moment)
                assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        output = torch.empty(21, dtype=torch.bfloat16, device="cuda")
        store.load(0, tile - 9, output)
        store.finish()
        assert torch.equal(output.cpu(), dense[tile - 9 : tile + 12])
        host = torch.empty(count, dtype=torch.bfloat16, pin_memory=True)
        store.load(0, 0, host)
        assert torch.equal(host, dense)
        return host

    snapshot = update_pair(1)
    if storage == "deferred":
        first_moment = packed_state["packed_exp_avg"][0]
        square_moment = packed_state["packed_exp_avg_sq"][0]
        assert len(first_moment) == 3 and first_moment is square_moment
    checkpoint = io.BytesIO()
    torch.save({"weights": snapshot, "state": packed_state}, checkpoint)
    checkpoint.seek(0)
    restored = torch.load(checkpoint, weights_only=True)
    store = PackedWeights([count], "cuda")
    store.initialize(0, restored["weights"])
    packed_state = restored["state"]
    update_pair(2)
    if storage in ("pinned", "deferred"):
        assert all(
            packed_state[f"packed_{key}"][0][1].is_pinned()
            for key in ("exp_avg", "exp_avg_sq")
        )
    if storage == "deferred":
        assert len(packed_state["packed_exp_avg"][0]) == 2
        assert (
            controller.deferred_first_moment_tiles
            == controller.restored_first_moment_tiles
            == 1
        )
        prior_indices = [
            packed_state[key][0][1] for key in ("packed_exp_avg", "packed_exp_avg_sq")
        ]
        update_pair(3)
        for key, indices in zip(
            ("packed_exp_avg", "packed_exp_avg_sq"), prior_indices, strict=True
        ):
            assert packed_state[key][0][1].data_ptr() == indices.data_ptr()
    assert controller.cuda_tiles == (6 if storage == "deferred" else 4)
    assert controller.cuda_file_backed_tiles == (2 if storage == "spill" else 0)
    assert controller.weight_tile.numel() == 33
    optimizer = SimpleNamespace(state={logical: packed_state, dense: dense_state})
    stats = controller.stats(optimizer)
    assert (stats["file_backed_packed_bytes"] > 0) == (storage == "spill")
    assert (stats["pinned_moment_payload_capacity_bytes"] > 0) == (
        storage in ("pinned", "deferred")
    )
    assert (stats["pinned_moment_index_bytes"] > 0) == (
        storage in ("pinned", "deferred")
    )
    assert (
        stats["pinned_moment_payload_capacity_bytes"]
        <= stats["pinned_moment_dense_budget_used_bytes"]
    )
    controller.close(optimizer)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_packed_cuda_gradient_duplex_across_parameters_and_streams(monkeypatch):
    pytest.importorskip("triton")
    from genealogy_artifacts.gradient_accumulation import PackedGradientAccumulator

    count = 2**18 + 17
    parameters = [
        SimpleNamespace(ds_id=i, partition_numel=lambda: count) for i in range(2)
    ]
    monkeypatch.setattr(PackedGradientAccumulator, "minimum_elements", 256)
    monkeypatch.setattr(PackedGradientAccumulator, "tile_elements", 2**16)
    packed = PackedGradientAccumulator(parameters, fuse_add=True, duplex=True)
    generator = torch.Generator(device="cuda").manual_seed(25)
    pieces = torch.randn(
        3, 2, count, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    expected = pieces[2] + (pieces[1] + pieces[0])
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    for step, stream in enumerate((*streams, streams[0])):
        with torch.cuda.stream(stream):
            for index in (1, 0):
                packed.accumulate(index, pieces[step, index].clone(), first=step == 0)
    recovered = torch.empty_like(expected, device="cpu", pin_memory=True)
    for index in range(2):
        packed.materialize(index, recovered[index])
    packed.finish_materialize()
    assert packed.downloads > 0 and packed.fused_adds > 0
    assert torch.equal(expected.cpu().view(torch.int16), recovered.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_packed_cuda_gradient_falls_back_to_exact_dense_storage(monkeypatch):
    pytest.importorskip("triton")
    from genealogy_artifacts.gradient_accumulation import PackedGradientAccumulator

    count = 4096
    param = SimpleNamespace(ds_id=1, partition_numel=lambda: count)
    monkeypatch.setattr(PackedGradientAccumulator, "minimum_elements", 256)
    accumulator = PackedGradientAccumulator([param])
    original = torch.full((count,), 0.002, dtype=torch.bfloat16, device="cuda")
    accumulator.accumulate(param.ds_id, original, first=True)
    assert accumulator.stats()["packed_updates"] == 1
    exponents = (
        torch.arange(count, device="cuda", dtype=torch.int32).remainder(117) + 138
    )
    bits = ((exponents << 7) | ((exponents & 1) << 15)).to(torch.int16)
    addition = bits.view(torch.bfloat16)
    expected = (original + addition).cpu()
    accumulator.accumulate(param.ds_id, addition, first=False)
    host = accumulator.pinned(count)
    accumulator.materialize(param.ds_id, host)
    accumulator.finish_materialize()
    assert accumulator.stats()["dense_fallbacks"] == 1
    assert accumulator.stats()["pinned_bytes"] == host.nbytes
    assert torch.equal(host.view(torch.int16), expected.view(torch.int16))
    accumulator.accumulate(param.ds_id, original, first=True)
    assert accumulator.stats()["packed_updates"] == 2
    assert accumulator.stats()["pinned_bytes"] < host.nbytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("compact", [False, True])
def test_packed_cuda_gradient_grows_without_changing_the_sum(monkeypatch, compact):
    pytest.importorskip("triton")
    from genealogy_artifacts.gradient_accumulation import PackedGradientAccumulator

    count = 2**20
    param = SimpleNamespace(ds_id=1, partition_numel=lambda: count)
    monkeypatch.setattr(PackedGradientAccumulator, "minimum_elements", 256)
    accumulator = PackedGradientAccumulator(
        [param],
        compact=compact,
        fuse_add=compact,
        duplex=compact,
    )
    original = torch.full((count,), 0.002, dtype=torch.bfloat16, device="cuda")
    accumulator.accumulate(param.ds_id, original, first=True)
    initial_bytes = accumulator.stats()["pinned_bytes"]
    rng = torch.Generator(device="cuda").manual_seed(29)
    addition = torch.randn(
        count, dtype=torch.bfloat16, device="cuda", generator=rng
    ).mul_(0.003)
    expected = (original + addition).cpu()
    accumulator.accumulate(param.ds_id, addition, first=False)
    host = accumulator.pinned(count)
    accumulator.materialize(param.ds_id, host)
    accumulator.finish_materialize()
    stats = accumulator.stats()
    assert stats["packed_growths"] == 1 and stats["dense_fallbacks"] == 0
    assert initial_bytes < stats["pinned_bytes"] < host.nbytes
    assert torch.equal(host.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_packed_subgroup_tile_spans_parameters_and_returns_exact_cpu_tail(monkeypatch):
    pytest.importorskip("triton")
    from genealogy_artifacts.gradient_accumulation import PackedGradientAccumulator

    monkeypatch.setattr(PackedGradientAccumulator, "tile_elements", 256)
    monkeypatch.setattr(PackedGradientAccumulator, "minimum_elements", 256)
    params = [
        SimpleNamespace(ds_id=10, partition_numel=lambda: 319),
        SimpleNamespace(ds_id=11, partition_numel=lambda: 291),
    ]
    accumulator = PackedGradientAccumulator(params)
    first = torch.full((319,), 0.25, device="cuda", dtype=torch.bfloat16)
    second = torch.full((291,), -0.125, device="cuda", dtype=torch.bfloat16)
    accumulator.accumulate(10, first, first=True)
    accumulator.accumulate(11, second, first=True)
    layout = ((10, 0, 319), (11, 319, 610))
    device_tile = torch.empty(143, device="cuda", dtype=torch.bfloat16)
    error = torch.zeros((), device="cuda", dtype=torch.int32)
    accumulator.load_subgroup_tile(layout, 256, device_tile, error)
    assert int(error) == 0
    expected = torch.cat([first, second])
    assert torch.equal(device_tile, expected[256:399])
    cpu_tail = accumulator.pinned(211)
    accumulator.load_subgroup_tile(layout, 399, cpu_tail)
    assert torch.equal(cpu_tail, expected[399:].cpu())
