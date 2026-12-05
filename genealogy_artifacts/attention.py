"""Compiled FlexAttention backends for packed text SFT."""

from functools import cache
from importlib.metadata import version

import numpy as np

FLEX_FA4 = "flex_fa4"


@cache
def fa4_runtime(device):
    import torch

    if device.type != "cuda" or torch.version.cuda is None:
        raise ValueError("flex_fa4 requires an NVIDIA CUDA device")
    capability = torch.cuda.get_device_capability(device)
    if capability[0] not in (9, 10):
        raise ValueError(
            f"flex_fa4 requires Hopper or datacenter Blackwell, got SM {capability}"
        )
    try:
        from torch.nn.attention.flex_attention import FlexKernelOptions
    except ImportError as error:
        raise ValueError("flex_fa4 requires PyTorch FlexAttention") from error
    if "BACKEND" not in FlexKernelOptions.__annotations__:
        raise ValueError("flex_fa4 requires PyTorch FlexAttention with BACKEND='FLASH'")
    try:
        from flash_attn.cute import interface

        package_version = version("flash-attn-4")
    except (AttributeError, ImportError, OSError) as error:
        raise RuntimeError(
            "flex_fa4 could not import flash_attn.cute. Install the locked fa4 extra."
        ) from error
    if not all(
        callable(getattr(interface, name, None))
        for name in ("_flash_attn_fwd", "_flash_attn_bwd")
    ):
        raise RuntimeError(
            "flex_fa4 requires the CuTeDSL forward and backward interfaces"
        )
    return {
        "implementation": "FlexAttention",
        "kernel_backend": "FLASH",
        "kernel_family": "FlashAttention-4/CuTeDSL",
        "flash_attn_4": package_version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": version("transformers"),
        "device": torch.cuda.get_device_name(device),
        "compute_capability": list(capability),
        "block_size": [128 if capability[0] == 9 else 256, 128],
    }


def block_indices(active):
    """Convert a tile grid to ordered row counts and indices in linear time."""
    rows, columns = np.nonzero(active)
    counts = active.sum(axis=1, dtype=np.int32)
    offsets = np.cumsum(counts) - counts
    # Keep the trailing dimension stable across document layouts with equal length.
    indices = np.zeros(active.shape, dtype=np.int32)
    indices[rows, np.arange(len(rows)) - offsets[rows]] = columns
    return counts[None, None], indices[None, None]


def packed_block_mask(boundaries, device, block_size, *, pin_memory=False, window=None):
    """Build forward and backward tile lists directly from document boundaries."""
    import torch
    from torch.nn.attention.flex_attention import BlockMask

    if len(boundaries) < 2 or boundaries[0] != 0 or np.any(np.diff(boundaries) <= 0):
        raise ValueError("FA4 requires nonempty sequences and increasing boundaries")
    total = boundaries[-1]
    query_tile, key_tile = block_size
    starts = np.asarray(boundaries[:-1], dtype=np.int32)
    documents = np.repeat(starts, np.diff(boundaries))
    q_first = np.arange(0, total, query_tile)[:, None]
    k_first = np.arange(0, total, key_tile)[None, :]
    q_last = np.minimum(q_first + query_tile, total) - 1
    k_last = np.minimum(k_first + key_tile, total) - 1
    earliest = documents[q_first]
    # A query tile can see keys from its first document through its last token.
    # A full tile must keep all pairs in one document and in causal order.
    active = (earliest <= k_last) & (k_first <= q_last)
    full = (earliest == documents[q_last]) & (earliest <= k_first) & (k_last <= q_first)
    if window is not None:
        active &= k_last > q_first - window
        full &= k_first > q_last - window
    partial_tiles = active & ~full
    arrays = (
        *block_indices(partial_tiles),
        *block_indices(full),
        *block_indices(partial_tiles.T),
        *block_indices(full.T),
        np.pad(documents, (0, (-total) % query_tile)),
    )
    # Copy metadata once per microbatch. No device-to-host reads or GPU sorting.
    sizes = [a.size for a in arrays]
    host = torch.empty(sum(sizes), dtype=torch.int32, pin_memory=pin_memory)
    staging = host.numpy()
    for array, offset in zip(arrays, np.cumsum([0, *sizes[:-1]]), strict=True):
        staging[offset : offset + array.size] = array.reshape(-1)
    parts = [
        tensor.view(array.shape)
        for tensor, array in zip(
            host.to(device, non_blocking=True).split(sizes), arrays, strict=True
        )
    ]
    document_start = parts[-1]

    def causal_document_mask(batch, head, query, key):
        allowed = (key <= query) & (key >= document_start[query])
        if window is not None:
            allowed = allowed & (key > query - window)
        return allowed

    mask = BlockMask((total, total), *parts[:-1], block_size, causal_document_mask)
    mask.pack_boundaries = tuple(map(int, boundaries))
    mask.pack_window = window
    return mask


@cache
def compiled_fa4(backend="FLASH", *, probe=False):
    """Give the synthetic preflight and the trainer independent Dynamo caches."""
    import torch
    from torch.nn.attention.flex_attention import AuxRequest, flex_attention

    options = {"BACKEND": backend}
    if backend == "TRITON":
        # Wide Gemma heads need smaller tiles to fit backward in shared memory.
        options.update(
            fwd_BLOCK_M=32,
            fwd_BLOCK_N=32,
            bwd_BLOCK_M1=16,
            bwd_BLOCK_N1=32,
            bwd_BLOCK_M2=32,
            bwd_BLOCK_N2=16,
            num_stages=1,
        )

    @torch.compile(
        backend="inductor", fullgraph=True, dynamic=True, isolate_recompiles=True
    )
    def flash(query, key, value, block_mask, scale, enable_gqa, return_lse):
        if not torch.compiler.is_compiling():
            raise RuntimeError("flex_fa4 requires torch.compile with Inductor enabled")
        return flex_attention(
            query,
            key,
            value,
            block_mask=block_mask,
            scale=scale,
            enable_gqa=enable_gqa,
            kernel_options=options,
            return_aux=AuxRequest(lse=True) if return_lse else None,
        )

    return flash


@cache
def probe_gemma_layer(
    device, heads, kv_heads, width, window, *, fused_global_backward=False
):
    """Select a packed training kernel on this rank, including GQA backward."""
    import torch

    tile = tuple(fa4_runtime(device)["block_size"])
    if width == 256 and torch.cuda.get_device_capability(device)[0] == 9:
        # On SM90 the sparse hd256 backward kernel requires a 64-column tile.
        tile = (128, 64)
    # Deliberately cross a window and an unaligned example boundary in a small
    # reference. Only the probe constructs a dense mask, capped at 199 tokens.
    boundaries = (0, 137, 199)
    length = boundaries[-1]
    probe_window = min(window, 79) if window else None
    with torch.inference_mode(False), torch.enable_grad():
        generator = torch.Generator(device=device).manual_seed(1729)
        mask = packed_block_mask(boundaries, device, tile, window=probe_window)

        def inputs(nheads):
            x = torch.randn(
                1,
                nheads,
                length,
                width,
                device=device,
                dtype=torch.bfloat16,
                generator=generator,
            )
            return x.transpose(1, 2).contiguous().transpose(1, 2).requires_grad_()

        q, k, v = inputs(heads), inputs(kv_heads), inputs(kv_heads)
        # Gemma uses unit scale on its normalized Q/K. Probe normalized-magnitude
        # scores without saturating the reference softmax.
        q = (q * width**-0.5).detach().requires_grad_()
        grad = inputs(heads).detach() * width**-0.5
        t = torch.arange(length, device=device)
        allowed = (t[:, None] >= t) & (
            (t[:, None] < boundaries[1]) == (t < boundaries[1])
        )
        if probe_window:
            allowed &= t[:, None] - t < probe_window
        keys = k.float().repeat_interleave(heads // kv_heads, dim=1)
        values = v.float().repeat_interleave(heads // kv_heads, dim=1)
        scores = (q.float() @ keys.transpose(-1, -2)).masked_fill(~allowed, -torch.inf)
        ref = scores.softmax(-1) @ values
        refs = torch.autograd.grad(ref, (q, k, v), grad.float())
        failures = {}
        backends = ("FLASH", "TRITON")
        if width == 512 and window is None:
            if fused_global_backward:
                backends += ("TRITON_FUSED_BMM_BACKWARD",)
            backends += ("TRITON_BMM_BACKWARD",)
        for backend in backends:
            try:
                if backend in {"TRITON_FUSED_BMM_BACKWARD", "TRITON_BMM_BACKWARD"}:
                    from .gemma_global_attention import packed_global_bmm_backward

                    result = packed_global_bmm_backward(
                        q,
                        k,
                        v,
                        mask,
                        1.0,
                        fused_weights=backend == "TRITON_FUSED_BMM_BACKWARD",
                    )
                else:
                    result = compiled_fa4(backend, probe=True)(
                        q, k, v, mask, 1.0, heads != kv_heads, False
                    )
                grads = torch.autograd.grad(result, (q, k, v), grad)
                torch.testing.assert_close(result.float(), ref, atol=0.025, rtol=0.025)
                for actual, expected in zip(grads, refs, strict=True):
                    torch.testing.assert_close(actual, expected, atol=0.012, rtol=0.04)
                    relative_rms = (
                        actual.float() - expected.float()
                    ).norm() / expected.float().norm()
                    if not relative_rms < 0.025:
                        raise ValueError(
                            f"Relative gradient RMS error {relative_rms.item()}"
                        )
            except torch.OutOfMemoryError:
                raise
            except Exception as error:
                failures[backend] = f"{type(error).__name__}: {error}"[:1500]
                continue
            return {
                "backend": backend,
                "head_dim": width,
                "query_heads": heads,
                "kv_heads": kv_heads,
                "window": window,
                "block_size": list(tile),
                "rejected": failures,
            }
    raise ValueError(
        f"No qualified packed backend for Gemma head_dim={width}: {failures}"
    )


def flex_fa4_forward(
    module,
    query,
    key,
    value,
    attention_mask,
    *,
    dropout=0.0,
    scaling=None,
    empty_pack=False,
    s_aux=None,
    **kwargs,
):
    import torch
    from torch.nn.attention.flex_attention import BlockMask

    if dropout:
        raise ValueError("flex_fa4 requires zero attention dropout")
    if query.dtype != torch.bfloat16 or query.shape[0] != 1:
        raise ValueError("flex_fa4 requires a flattened BF16 pack")
    if empty_pack:
        if any(t.shape[-2] != 1 for t in (query, key, value)):
            raise ValueError("Empty-pack padding requires exactly one token")
        # A synthetic padding slot attends to its sole value. Keep the zero
        # Q/K gradients in the graph for sharded training and avoid compiling
        # a singleton shape on ranks that exhaust the final batch.
        zero = query[..., :0].sum() + key[..., :0].sum()
        if s_aux is not None:
            zero = zero + s_aux[:0].sum().to(zero.dtype)
        output = value.repeat_interleave(query.shape[1] // key.shape[1], dim=1)
        return (output + zero).transpose(1, 2).contiguous(), None
    if not isinstance(attention_mask, BlockMask):
        raise ValueError("flex_fa4 requires a packed BlockMask")
    backend = getattr(module, "_packed_backend", "FLASH")
    if backend in {"TRITON_FUSED_BMM_BACKWARD", "TRITON_BMM_BACKWARD"}:
        from .gemma_global_attention import packed_global_bmm_backward

        if s_aux is not None or query.shape[-1] != 512:
            raise ValueError("The tiled backward requires a 512-wide global Gemma head")
        with torch.autograd.profiler.record_function(
            "distill.gemma_global_bmm_backward"
        ):
            output = packed_global_bmm_backward(
                query,
                key,
                value,
                attention_mask,
                scaling,
                fused_weights=backend == "TRITON_FUSED_BMM_BACKWARD",
            )
        return output.transpose(1, 2).contiguous(), None
    scope = (
        "distill.flex_fa4_attention"
        if backend == "FLASH"
        else "distill.flex_triton_attention"
    )
    with torch.autograd.profiler.record_function(scope):
        output = compiled_fa4(backend)(
            query,
            key,
            value,
            block_mask=attention_mask,
            scale=scaling,
            enable_gqa=query.shape[1] != key.shape[1],
            return_lse=s_aux is not None,
        )
        if s_aux is not None:
            values, aux = output
            # The learned sink adds softmax mass with a zero value. Keep LSE
            # differentiable so Q, K and the sink receive their full gradients.
            mass = (aux.lse - s_aux.float()[None, :, None]).sigmoid()
            output = (values.float() * mass[..., None]).to(values.dtype)
    return output.transpose(1, 2).contiguous(), None


def register_packed_attention(attention):
    if attention != FLEX_FA4:
        return
    from transformers.masking_utils import (
        ALL_MASK_ATTENTION_FUNCTIONS,
        flash_attention_mask,
    )
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS.register(attention, flex_fa4_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(attention, flash_attention_mask)
