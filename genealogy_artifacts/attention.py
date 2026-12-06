"""Compiled FlexAttention backends for packed text SFT."""

import os
from dataclasses import dataclass
from functools import cache
from importlib.metadata import version

import numpy as np

FLEX_FA4 = "flex_fa4"


@dataclass(frozen=True)
class NativePackedMask:
    """Document boundaries used directly by native variable-length FA4."""

    pack_boundaries: tuple[int, ...]
    pack_window: int | None
    _native_causal_geometry: tuple | None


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
    if torch.are_deterministic_algorithms_enabled():
        from torch.nn.attention.flex_attention import (
            _compute_dq_write_order_from_block_mask,
        )

        # Match create_block_mask's descending KV schedule for deterministic FA4.
        mask.dq_write_order, mask.dq_write_order_full = (
            _compute_dq_write_order_from_block_mask(mask, dq_kv_order=True)
        )
        mask.dq_kv_order_spt = True
    # A wide global head can fall back to per-document GEMMs using these same
    # host boundaries, avoiding a GPU mask readback in every decoder layer.
    mask.pack_boundaries = tuple(map(int, boundaries))
    mask.pack_window = window
    return mask


def packed_flex_kernel(query, key, value, mask, scale, gqa, lse, backend):
    """Call the same FlexAttention kernel inside a layer or whole-model graph."""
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

    return flex_attention(
        query,
        key,
        value,
        block_mask=mask,
        scale=scale,
        enable_gqa=gqa,
        kernel_options=options,
        return_aux=AuxRequest(lse=True) if lse else None,
    )


@cache
def compiled_fa4(backend="FLASH", *, probe=False):
    """Give the synthetic preflight and the trainer independent Dynamo caches."""
    import torch

    @torch.compile(
        backend="inductor", fullgraph=True, dynamic=True, isolate_recompiles=True
    )
    def flash(query, key, value, mask, scale, gqa, lse):
        if not torch.compiler.is_compiling():
            raise RuntimeError("flex_fa4 requires torch.compile with Inductor enabled")
        return packed_flex_kernel(query, key, value, mask, scale, gqa, lse, backend)

    return flash


def probe_gemma_layer(device, heads, kv_heads, width, window):
    """Select a packed training kernel on this rank, including GQA backward."""
    bmm_mode = os.environ.get("GENEALOGY_EXPERIMENTAL_GEMMA_BMM")
    return _probe_gemma_layer(device, heads, kv_heads, width, window, bmm_mode)


@cache
def _probe_gemma_layer(device, heads, kv_heads, width, window, bmm_mode):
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
            if bmm_mode == "1":
                backends += ("TRITON_BMM_BACKWARD",)
            elif bmm_mode == "prefer":
                backends = ("TRITON_BMM_BACKWARD", *backends)
        for backend in backends:
            try:
                if backend == "TRITON_BMM_BACKWARD":
                    from .gemma_global_attention import packed_global_bmm_backward

                    result = packed_global_bmm_backward(q, k, v, mask, 1.0)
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
    sequence_group=None,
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
    backend = getattr(module, "_packed_backend", "FLASH")
    if isinstance(attention_mask, NativePackedMask):
        if (
            backend not in {"VARLEN_FA4", "SINK_FA4"}
            or sequence_group is not None
            or attention_mask.pack_boundaries[-1] != query.size(-2)
        ):
            raise ValueError("Native FA4 boundaries require a complete unsharded pack")
    elif not isinstance(attention_mask, BlockMask):
        raise ValueError("flex_fa4 requires a packed BlockMask")
    scope = {
        "FLASH": "distill.flex_fa4_attention",
        "VARLEN_FA4": "distill.native_causal_fa4",
        "SINK_FA4": "distill.native_sink_fa4",
        "TRITON": "distill.flex_triton_attention",
        "TRITON_BMM_BACKWARD": "distill.gemma_global_bmm_backward",
    }[backend]
    with torch.autograd.profiler.record_function(scope):
        if sequence_group is not None:
            output = sequence_fa4(
                query,
                key,
                value,
                attention_mask,
                scaling,
                sequence_group,
                backend=backend,
                sinks=s_aux,
            )
            return output, None
        output = packed_heads(
            query, key, value, attention_mask, scaling, backend, s_aux
        )
    return output.transpose(1, 2).contiguous(), None


def packed_heads(query, key, value, mask, scale, backend, sinks):
    import torch

    if backend == "VARLEN_FA4":
        if sinks is not None or mask.pack_window is not None:
            raise ValueError("Native causal FA4 requires global attention and no sinks")
        return native_causal_fa4(query, key, value, mask, scale)

    if backend == "SINK_FA4":
        if sinks is None:
            raise ValueError("Native GPT-OSS FA4 requires learned attention sinks")
        return native_causal_fa4(query, key, value, mask, scale, sinks=sinks)

    if backend == "TRITON_BMM_BACKWARD":
        from .gemma_global_attention import packed_global_bmm_backward

        if sinks is not None:
            raise ValueError("Gemma global attention does not support attention sinks")
        return packed_global_bmm_backward(query, key, value, mask, scale)

    args = (
        query,
        key,
        value,
        mask,
        scale,
        query.shape[1] != key.shape[1],
        sinks is not None,
    )
    if torch.compiler.is_compiling():
        output = packed_flex_kernel(*args, backend)
    else:
        output = compiled_fa4(backend)(*args)
    if sinks is None:
        return output
    values, aux = output
    # A zero-value learned sink contributes to the denominator. The LSE stays
    # differentiable for the Q, K and per-head sink gradients.
    mass = (aux.lse - sinks.float()[None, :, None]).sigmoid()
    return (values.float() * mass[..., None]).to(values.dtype)


def native_causal_fa4(query, key, value, mask, scale, sinks=None):
    """Use FA4's causal or variable-length kernel on whole packed documents."""
    import torch
    from flash_attn.cute.interface import flash_attn_func, flash_attn_varlen_func

    bounds = mask.pack_boundaries
    q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    opts = dict(
        causal=True,
        softmax_scale=scale,
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )
    if sinks is not None:
        window = mask.pack_window
        opts["learnable_sink"] = sinks
        opts["window_size"] = (None, None) if window is None else (window - 1, 0)
    if len(bounds) == 2:
        result = flash_attn_func(q, k, v, **opts)
    else:
        if not hasattr(mask, "_native_causal_geometry"):
            mask._native_causal_geometry = (
                torch.tensor(bounds, device=q.device, dtype=torch.int32),
                max(end - start for start, end in zip(bounds, bounds[1:])),
            )
        cumulative, maximum = mask._native_causal_geometry
        result = flash_attn_varlen_func(
            q[0],
            k[0],
            v[0],
            cu_seqlens_q=cumulative,
            cu_seqlens_k=cumulative,
            max_seqlen_q=maximum,
            max_seqlen_k=maximum,
            **opts,
        )
    output = result[0] if isinstance(result, tuple) else result
    if len(bounds) > 2:
        output = output.unsqueeze(0)
    return output.transpose(1, 2)


def sequence_fa4(
    query, key, value, block_mask, scale, group, *, backend="FLASH", sinks=None
):
    """Ulysses with a single fused QKV exchange and an inverse output exchange."""
    import torch
    from torch.distributed.nn.functional import all_to_all_single

    ranks = group.size()
    _, heads, local_tokens, width = query.shape
    kv = key.shape[1]
    if heads % ranks or heads % kv:
        raise ValueError("Ulysses requires evenly divisible query heads and GQA groups")
    if kv % ranks:
        from math import gcd

        # For e.g. Gemma's single global KV head, give each contiguous group
        # of query heads its KV head. Backward sums the replica gradients.
        copies = ranks // gcd(kv, ranks)
        key = key.repeat_interleave(copies, dim=1)
        value = value.repeat_interleave(copies, dim=1)
    head_counts = [t.shape[1] // ranks for t in (query, key, value)]
    parts = [
        t.reshape(ranks, count, local_tokens, width).transpose(1, 2)
        for t, count in zip((query, key, value), head_counts, strict=True)
    ]
    outgoing = torch.cat(parts, dim=2).contiguous()
    received = all_to_all_single(torch.empty_like(outgoing), outgoing, group=group)
    # Each rank now owns complete sequences for its contiguous group of GQA heads.
    q, k, v = received.flatten(0, 1).split(head_counts, dim=1)
    if sinks is not None:
        sinks = sinks.narrow(0, group.rank() * head_counts[0], head_counts[0])
    context = packed_heads(
        q.transpose(0, 1)[None],
        k.transpose(0, 1)[None],
        v.transpose(0, 1)[None],
        block_mask,
        scale,
        backend,
        sinks,
    )
    outgoing = (
        context[0]
        .transpose(0, 1)
        .reshape(ranks, local_tokens, head_counts[0], width)
        .contiguous()
    )
    received = all_to_all_single(torch.empty_like(outgoing), outgoing, group=group)
    return received.transpose(0, 1).reshape(1, local_tokens, heads, width)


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
