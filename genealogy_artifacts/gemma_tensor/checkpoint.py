"""Portable Gemma text checkpoints from tensor-parallel training ranks."""

from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist

from genealogy_artifacts.posttrain_weights import (
    TensorWriter,
    checkpoint_tensors,
    save_sidecars,
)
from genealogy_artifacts.posttrain_zero3 import (
    export_fingerprint,
    sync_directory,
    sync_file,
)
from genealogy_artifacts.recipe import new_directory, write_json


@torch.no_grad()
def export_weights(
    model, axes, mesh, destination, tokenizer, report, provenance, *, tensor_size=None
):
    """Reassemble unique weights and persistent buffers on CPU, one tensor at a time."""
    tensor_size = tensor_size or mesh.world
    if mesh.world % tensor_size:
        raise ValueError("Incomplete tensor group in Gemma export")
    entries = list(checkpoint_tensors(model))
    destination = Path(destination)
    with ExitStack() as transaction:
        directory = mesh.root(transaction.enter_context, new_directory(destination))
        writer = TensorWriter(directory, len(entries)) if mesh.rank == 0 else None
        for parameter, aliases in entries:
            axis = axes.get(parameter)
            tensor = None
            if axis is None:
                if mesh.rank == 0:
                    tensor = parameter.detach().cpu()
            else:
                shard = parameter.detach().cpu().contiguous()
                shards = (
                    [torch.empty_like(shard) for _ in range(mesh.world)]
                    if mesh.rank == 0
                    else None
                )
                dist.gather(shard, gather_list=shards, dst=0, group=mesh.control)

                def verify_shards():
                    for i in range(tensor_size, len(shards)):
                        if not torch.equal(shards[i], shards[i % tensor_size]):
                            raise ValueError(f"Data replicas disagree on {aliases[0]}")

                mesh.root(verify_shards)
                if mesh.rank == 0:
                    tensor = torch.cat(shards[:tensor_size], dim=axis)
                del shard, shards
            # Propagate writer exceptions before any rank enters the next gather.
            mesh.root(lambda name=aliases[0], value=tensor: writer.add(name, value))
            del tensor

        def commit():
            writer.finish()
            save_sidecars(directory, model.config, tokenizer, model.generation_config)
            write_json(directory / "report.json", report)
            fingerprint = export_fingerprint(directory)
            write_json(
                directory / "export-provenance.json",
                {**provenance, "fingerprint": fingerprint},
            )
            for path in directory.iterdir():
                if path.is_file():
                    sync_file(path)
            sync_directory(directory)
            transaction.close()
            sync_directory(destination.parent)
            return fingerprint

        return mesh.root(commit)
