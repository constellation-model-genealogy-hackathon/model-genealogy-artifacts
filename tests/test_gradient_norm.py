import pytest
import torch


@pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(), reason="requires CUDA"
)
def test_bf16_gradient_norm_handles_partial_blocks_and_fp64_range():
    pytest.importorskip("triton")

    from genealogy_artifacts.gradient_norm import bf16_gradient_norm

    finfo = torch.finfo(torch.bfloat16)
    values = torch.zeros(4097, dtype=torch.bfloat16, device="cuda")
    for samples in (
        [1.0, -2.0, 3.0],
        [1e-40, -finfo.tiny, finfo.tiny],
        [finfo.max, -finfo.max, 2.0],
        [1.0, float("inf"), -1.0],
        [float("nan"), 1.0, float("inf")],
    ):
        values[-len(samples) :] = torch.tensor(
            samples, dtype=values.dtype, device=values.device
        )
        reference = torch.linalg.vector_norm(values.double())
        torch.testing.assert_close(
            bf16_gradient_norm(values), reference, rtol=5e-12, atol=0, equal_nan=True
        )
