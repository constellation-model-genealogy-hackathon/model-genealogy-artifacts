"""One tensor group or a pair of tensor groups processing disjoint whole packs."""

import torch.distributed as dist


class TensorMesh:
    def __init__(self, mesh, size):
        if size not in (2, 4, 8) or mesh.world not in (size, 2 * size):
            raise ValueError(
                "Gemma tensor SFT requires one or two complete tensor groups"
            )
        self.size = size
        self.replicas = mesh.world // size
        self.replica, self.tensor_rank = divmod(mesh.rank, size)
        self.replica_group = None
        self.tensor_group = dist.group.WORLD
        if self.replicas > 1:
            for r in range(self.replicas):
                group = dist.new_group(list(range(r * size, (r + 1) * size)))
                if r == self.replica:
                    self.tensor_group = group
            for shard in range(size):
                group = dist.new_group([shard, size + shard])
                if shard == self.tensor_rank:
                    self.replica_group = group

    def packs(self, packs, work, window):
        def cost(pack):
            lengths = [len(row.tokens) for _, row in pack]
            dense = sum(lengths) * (
                work["decoder_linear_parameters"] + work["lm_head_parameters"]
            )
            global_pairs = sum(n * (n + 1) // 2 for n in lengths)
            sliding_pairs = sum(
                min(n, window) * (min(n, window) + 1) // 2 + max(0, n - window) * window
                for n in lengths
            )
            return 6 * dense + 12 * (
                global_pairs * work["full_attention_width"]
                + sliding_pairs * work["sliding_attention_width"]
            )

        ordered = sorted(packs, key=cost, reverse=True)
        if self.replicas == 1:
            return ordered
        lanes, costs = [[], []], [0, 0]
        for pack in ordered:
            index = int(costs[1] < costs[0])
            lanes[index].append(pack)
            costs[index] += cost(pack)
        return lanes[self.replica]
