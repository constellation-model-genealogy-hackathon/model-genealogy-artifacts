"""Single-rank ZeRO-3 parameter fetches from lossless packed host weights."""

from functools import partial

import torch

from .packed_weights import PackedWeights


def install_zero3_packed_weights(
    zero,
    device,
    *,
    restore=False,
    checkpoint=None,
    shard_hashes=None,
):
    """Replace dense BF16 partitions with a packed store."""
    from deepspeed import comm
    from deepspeed.checkpoint.constants import (
        FP32_FLAT_GROUPS,
        LOSS_SCALER,
        OPTIMIZER_STATE_DICT,
    )
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

    if restore and checkpoint is not None:
        raise ValueError("Use either native resume or direct packed checkpoint loading")

    if (
        comm.get_world_size() != 1
        or not zero.offload_param
        or not zero.offload_optimizer
        or zero.swap_optimizer
        or zero.params_in_nvme_and_cpu
        or hasattr(zero, "distill_packed_weights")
    ):
        raise ValueError("Packed weights require single-rank ZeRO-3 with CPU offload")
    zero._partition_all_parameters()
    masters = zero.fp32_partitioned_groups_flat
    flats = zero.fp16_partitioned_groups_flat
    by_id = {}
    for index, (master, flat, parameters) in enumerate(
        zip(masters, flats, zero.fp16_groups, strict=True)
    ):
        if (
            flat is None
            or not flat.is_pinned()
            or flat.dtype != torch.bfloat16
            or master.shape != flat.shape
            or master.dtype != flat.dtype
            or master.data_ptr() != flat.data_ptr()
        ):
            raise ValueError(
                "Packed weights require shared pinned BF16 master partitions"
            )
        offset = 0
        for parameter in parameters:
            count = parameter.partition_numel()
            expected = flat.data_ptr()
            if flat.stride() != (0,):
                expected += offset * flat.element_size()
            if (
                count != parameter.ds_numel
                or parameter.ds_secondary_tensor is not None
                or parameter.ds_status != ZeroParamStatus.NOT_AVAILABLE
                or parameter.ds_tensor.data_ptr() != expected
            ):
                raise ValueError("Unexpected ZeRO-3 parameter partition layout")
            by_id[parameter.ds_id] = (index, offset)
            offset += count
        if offset != flat.numel():
            raise ValueError("Parameter partitions do not cover the packed subgroup")
    if len(by_id) != sum(1 for _ in zero.module.parameters()):
        raise ValueError("Packed ZeRO-3 requires full-parameter training")

    store = PackedWeights([flat.numel() for flat in flats], device)
    if checkpoint is not None:
        from .models import load_zero3_text_partitions

        def visit(write):
            def copy(parameter, value):
                index, offset = by_id[parameter.ds_id]
                write(index, offset, value)

            load_zero3_text_partitions(
                zero.module,
                checkpoint,
                expected_shard_hashes=shard_hashes,
                write_partition=copy,
            )

        store.initialize_fragments(visit)
    elif not restore and any(flat.stride() == (0,) for flat in flats):
        raise ValueError("Deferred partitions require a verified checkpoint load")
    placeholder = torch.empty(1, dtype=torch.bfloat16, device="cpu")

    class FetchHandle:
        def __init__(self, parameters):
            self.parameters = parameters
            self.complete = False
            for parameter in parameters:
                if parameter.ds_status != ZeroParamStatus.NOT_AVAILABLE:
                    raise RuntimeError(
                        "Expected a partitioned parameter before packed fetch"
                    )
                index, begin = by_id[parameter.ds_id]
                output = torch.empty(
                    parameter.ds_shape, dtype=parameter.dtype, device=store.device
                )
                store.load(index, begin, output)
                parameter.data = output
                parameter.ds_status = ZeroParamStatus.INFLIGHT
            self.stream = torch.cuda.current_stream(store.device)

        def wait(self, *, handle_dependency=None):
            if self.complete:
                return
            if handle_dependency is None:
                # Generic gathers have no coordinator to establish the CUDA dependency.
                self.stream.synchronize()
                store.finish()
            for parameter in self.parameters:
                parameter.ds_status = ZeroParamStatus.AVAILABLE
            self.complete = True

    def coalesced(parameters, safe_mode=False, quantize=False):
        if quantize:
            raise ValueError("Packed BF16 weights require lossless parameter fetch")
        return FetchHandle(sorted(parameters, key=lambda parameter: parameter.ds_id))

    def gather(parameter, param_list=None, async_op=False, hierarchy=0):
        parameters = [
            value
            for value in ([parameter] if param_list is None else param_list)
            if value.ds_status == ZeroParamStatus.NOT_AVAILABLE
        ]
        handle = coalesced(parameters)
        if async_op:
            return [handle] if parameters else []
        handle.wait()
        return None

    def partition(
        original, param_list=None, hierarchy=0, has_been_updated=False, free_data=True
    ):
        if has_been_updated:
            raise ValueError(
                "Packed weights can only be updated by the packed optimizer"
            )
        return original(param_list, hierarchy, has_been_updated, free_data)

    def read_parameter(parameter):
        index, begin = by_id[parameter.ds_id]
        output = torch.empty(parameter.ds_shape, dtype=parameter.dtype, pin_memory=True)
        store.load(index, begin, output)
        return output

    stock_state_dict = zero.state_dict

    def state_dict():
        state = stock_state_dict()
        del state[FP32_FLAT_GROUPS]
        state["distill_packed_weights"] = store.state_dict()
        return state

    def load_rigid_state_dict(
        state, load_optimizer_states=True, load_from_fp32_weights=True
    ):
        if not load_optimizer_states or not load_from_fp32_weights:
            raise ValueError(
                "Packed ZeRO-3 resume requires the complete optimizer checkpoint"
            )
        if "distill_packed_weights" not in state or FP32_FLAT_GROUPS in state:
            raise ValueError("Expected a packed ZeRO-3 weight checkpoint")
        store.load_state_dict(state["distill_packed_weights"])
        zero.loss_scaler = state[LOSS_SCALER]
        zero.dynamic_loss_scale = state["dynamic_loss_scale"]
        zero.overflow = state["overflow"]
        zero._set_fp32_optimizer_param_groups()
        try:
            zero.optimizer.load_state_dict(state[OPTIMIZER_STATE_DICT])
        finally:
            zero._clear_fp32_optimizer_param_groups()

    for index, (master, flat, parameters) in enumerate(
        zip(masters, flats, zero.fp16_groups, strict=True)
    ):
        if not restore and checkpoint is None:
            store.initialize(index, flat)
        # A narrow view keeps its original base alive even after a data assignment.
        flats[index] = placeholder.expand(flat.shape)
        master.data = placeholder.expand(master.shape)
        for parameter in parameters:
            tensor = parameter.ds_tensor
            tensor.data = placeholder.expand(tensor.shape)
            parameter.all_gather = partial(gather, parameter)
            parameter.all_gather_coalesced = coalesced
            parameter.partition = partial(partition, parameter.partition)
            parameter.distill_read_packed = partial(read_parameter, parameter)
    zero.param_groups_fp16_flat_cpu_memory.clear()
    if restore:
        store.storage.setup_device(store.device)
    stock_partition_all = zero._partition_all_parameters

    def partition_all():
        store.finish()
        stock_partition_all()

    zero._partition_all_parameters = partition_all
    zero._reassign_or_swap_out_partitioned_parameters = lambda index: None
    zero.state_dict = state_dict
    zero._rigid_load_state_dict = load_rigid_state_dict
    zero.distill_packed_weights = store
    return store
