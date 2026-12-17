"""262K training helpers for packed TP8/CP2 Qwen Flash-Next SFT."""

from contextvars import ContextVar
from functools import lru_cache
from collections import Counter

# The context is installed inside the MCore checkpoint function, including when
# called on the autograd thread. Its lifetime is one invocation of one layer.
_active = ContextVar("sft1216_checkpoint", default=None)
stats = Counter()


def once(key, make):
    active = _active.get()
    if active is None:
        return make()
    cache = active[0].metadata
    if key not in cache:
        cache[key] = make()
    return cache[key]


@lru_cache(maxsize=4)
def copy_stream(device, direction):
    import torch
    return torch.cuda.Stream(device=device)


class Transfer:
    """One pinned checkpoint input. PyTorch's pinned allocator recycles the buffers."""
    def __init__(self, x):
        import torch
        self.device = x.device
        self.host = torch.empty_like(x, device="cpu", pin_memory=True)
        self.ready = None
        stream = copy_stream(self.device, "out")
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            self.host.copy_(x.detach(), non_blocking=True)
            self.written = stream.record_event()
            x.record_stream(stream)
        stats["offload"] += 1

    def prefetch(self):
        import torch
        if self.ready is not None:
            return
        stream = copy_stream(self.device, "in")
        # Allocate on the consumer stream so H2D and normal compute can reuse
        # the same pool. Fence the prior use before overwriting this storage.
        self.gpu = torch.empty_like(self.host, device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        stream.wait_event(self.written)
        with torch.cuda.stream(stream):
            self.gpu.copy_(self.host, non_blocking=True)
            self.gpu.record_stream(stream)
            self.ready = stream.record_event()
        stats["prefetch"] += 1

    def restore(self):
        import torch
        if self.ready is None:
            stats["on_demand"] += 1
            self.prefetch()
        torch.cuda.current_stream(self.device).wait_event(self.ready)
        return self.gpu


class Microbatch:
    def __init__(self):
        self.metadata = {}
        self.transfers = {}
        self.selections = {}

    def bind(self, fn, layer):
        def call(*args, **kwargs):
            import torch
            replay = torch.is_grad_enabled()
            if replay and layer - 1 in self.transfers:
                self.transfers[layer - 1].prefetch()
            token = _active.set((self, layer, replay))
            try:
                return fn(*args, **kwargs)
            finally:
                _active.reset(token)
        return call

    def offload(self, x, layer):
        import torch
        # Do not capture x in either hook: this would keep the GPU tensor alive.
        ptr, shape = x.data_ptr(), x.shape
        def pack(t):
            if t.is_cuda and t.shape == shape and t.data_ptr() == ptr:
                self.transfers[layer] = Transfer(t)
                return self.transfers[layer]
            return t.detach()
        def unpack(item):
            if isinstance(item, Transfer):
                self.transfers.pop(layer, None)
                return item.restore()
            return item
        return torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def replay_selection():
    active = _active.get()
    if active is None or not active[2]:
        return None
    batch, layer, _ = active
    shard, total = batch.selections.pop(layer)
    stats["reused"] += 1
    return gather_selection(shard, total)


def remember_selection(shard, total):
    active = _active.get()
    if active is None:
        return
    batch, layer, replay = active
    if replay or layer in batch.selections:
        raise RuntimeError("Invalid QSA checkpoint order")
    batch.selections[layer] = (shard.detach(), total)
    stats["selected"] += 1


def gather_selection(shard, total):
    import torch.distributed as dist
    from megatron.core import parallel_state as ps
    group = ps.get_tensor_model_parallel_group()
    tp = dist.get_world_size(group)
    width = shard.size(1)
    gathered = shard.new_empty((tp * len(shard), width))
    dist.all_gather_into_tensor(gathered, shard, group=group)
    return gathered.view(tp, -1, width).transpose(0, 1).reshape(-1, width)[:total // 2]



def stable_select(scores, visible, k):
    """Exact top-k set for nonnegative FP32 scores, ties favor lower ids."""
    import torch
    width = scores.size(1)
    if width > 65536 or scores.dtype != torch.float32:
        raise ValueError("Expected FP32 and <= 65536 blocks")
    cols = torch.arange(width, device=scores.device)
    # ReLU scores are nonnegative. Canonicalize -0 and NaN (descending
    # torch.sort puts NaNs first). 16 low bits encode the tie break.
    bits = scores.contiguous().view(torch.int32) & 0x7fffffff
    bits.masked_fill_(bits > 0x7f800000, 0x7fffffff)
    ordered = (bits.long() << 16) | (65535 - cols)
    ordered.masked_fill_(cols[None, :] >= visible[:, None], -1)
    return ordered.topk(min(width, k), dim=1, sorted=False).indices


def local_ends(q, keys, boundaries, k, cp_rank, tp_rank, tp_size, budget):
    """Compute only CP-local, TP-striped queries. Keys are in global pack order."""
    import math
    import torch
    total, heads, dim = q.shape
    if boundaries[0] != 0 or boundaries[-1] != total or any(x % 4 for x in boundaries):
        raise ValueError("Expected packed documents aligned for CP2")
    rows = (total // 2 + tp_size - 1) // tp_size
    result = torch.full((rows, k + 1), -1, dtype=torch.int32, device=q.device)
    for left, right in zip(boundaries, boundaries[1:]):
        quarter = (right - left) // 4
        if not quarter:
            continue
        doc_keys = keys[left // 4:right // 4].float()
        chunk = max(1, budget // (heads * quarter * 4))
        # Same front/back order as _cp_query_global_positions_thd.
        for side, part in enumerate((cp_rank, 3 - cp_rank)):
            base = left // 2 + side * quarter
            offset = (tp_rank - base) % tp_size
            for i in range(offset, quarter, chunk * tp_size):
                end = min(quarter, i + chunk * tp_size)
                start = left + part * quarter
                pos = torch.arange(start + i, start + end, tp_size, device=q.device)
                dest = (base + i) // tp_size
                target = result[dest:dest + len(pos)]
                visible = (pos + 1 - left) // 4
                # Later keys cannot be selected by any query in the chunk.
                limit = (part * quarter + end) // 4
                if limit > k:
                    scores = torch.einsum('thd,kd->thk', q[start+i:start+end:tp_size].float(),
                                          doc_keys[:limit])
                    scores = torch.relu(scores).sum(dim=1) / math.sqrt(dim)
                    chosen = stable_select(scores, visible, k)
                    del scores
                else:
                    chosen = torch.arange(limit, device=q.device)[None, :]
                ends = left + 4 * chosen + 3
                target[:, :chosen.size(1)] = torch.where(chosen < visible[:, None], ends, -1).int()
                target[:, k] = pos.masked_fill((pos + 1) % 4 == 0, -1).int()
    return result


def sharded_ends(q, keys, cu, ratio, k, budget):
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state as ps
    group = ps.get_tensor_model_parallel_group()
    tp = dist.get_world_size(group)
    if tp != 8 or ps.get_context_parallel_world_size() != 2 or ratio != 4 or k != 512:
        raise ValueError("Expected TP8 CP2 QSA with R=4 and K=512")
    shard = local_ends(q, keys, once("qsa_boundaries", cu.tolist), k, ps.get_context_parallel_rank(),
                       dist.get_rank(group), tp, budget)
    remember_selection(shard, len(q))
    return gather_selection(shard, len(q))


def packed_selection(ends, total, block_size):
    """Pack eight 4-token blocks per byte. Bound all scratch space by row chunk."""
    import torch
    if block_size != 4 or ends.dtype != torch.int32 or ends.shape[0] != total:
        raise ValueError("Expected packed THD block ends")
    width = (total + 31) // 32
    packed = ends.new_empty((total, width), dtype=torch.uint8)
    lo = ends.new_empty(total)
    hi = ends.new_empty(total)
    for start in range(0, total, 1024):
        rows = slice(start, start + 1024)
        e = ends[rows]
        blocks = e.clamp_min(0) >> 2
        # Top-k selects distinct full blocks. The partial tail cannot
        # overlap them. Thus addition is exactly OR, including all-pad rows.
        bits = ((1 << (blocks & 7)) * (e >= 0)).int()
        buf = e.new_zeros((len(e), width))
        buf.scatter_add_(1, (blocks >> 3).long(), bits)
        packed[rows] = buf
        lo[rows] = (e.masked_fill(e < 0, 2147483647).amin(1) & -4)
        hi[rows] = e.amax(1)
    return packed, lo, hi


def chunk_loss(model, hidden, labels):
    """Gather sequence shards once; backward reduce-scatters dHidden over TP."""
    from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
    if not model.output_layer.sequence_parallel or model.output_layer.bias is not None:
        raise RuntimeError("Expected SP and bias-free vocabulary shards")
    x = gather_from_sequence_parallel_region(hidden, tensor_parallel_output_grad=True,
                                             group=model.pg_collection.tp)
    return linear_loss(x, model.output_layer.weight, labels, model.compute_language_model_loss)


def linear_loss(x, weight, labels, loss_fn, chunk=2048):
    """Recompute logits per slice. Accumulate partial head gradients in FP32."""
    import torch
    if x.shape[:2] != labels.T.shape:
        raise ValueError("Local CP labels do not match the gathered sequence")

    class LinearCE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, labels):
            ctx.save_for_backward(x, weight, labels)
            return torch.cat([loss_fn(labels[:, i:i+chunk], torch.nn.functional.linear(h, weight))
                              for i, h in zip(range(0, len(x), chunk), x.split(chunk))], dim=1)

        @staticmethod
        def backward(ctx, grad):
            x, weight, labels = ctx.saved_tensors
            dx = torch.empty_like(x)
            dw = torch.zeros_like(weight, dtype=torch.float32)
            for i in range(0, len(x), chunk):
                rows = slice(i, i + chunk)
                h = x[rows]
                with torch.enable_grad():
                    logits = torch.nn.functional.linear(h.detach(), weight.detach()).requires_grad_()
                    loss = loss_fn(labels[:, rows], logits)
                    dl, = torch.autograd.grad(loss, logits, grad[:, rows].contiguous())
                dx[rows] = dl @ weight
                dw.add_(dl.flatten(0, 1).T @ h.flatten(0, 1))
                del logits, loss, dl
            return dx, dw.to(weight.dtype), None

    return LinearCE.apply(x, weight, labels)
