"""The processes of stage rl: one rank per GPU (``rl.loop``).

Each rank is a process with its own GPU (``CUDA_VISIBLE_DEVICES``, set by
the launching process), its own vLLM engine and its own trainer replica
(the LoRA).  The ranks join one process group (NCCL on GPUs, gloo on the
CPU in tests) by an explicit TCP address on this host, set through no
environment variable, so the vLLM engine core processes they start do not
see it.  With one rank there is no process group and every helper is local.
"""

import socket
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, List, Sequence, Tuple

import torch

#: How long a collective may wait for a rank (a rank that died makes the others fail, not hang).
TIMEOUT = timedelta(minutes=60)


@dataclass(frozen=True)
class Ranks:
    rank: int = 0
    world: int = 1

    @property
    def main(self) -> bool:
        return self.rank == 0


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def init(rank: int, world: int, port: int) -> Ranks:
    if world > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if backend == "nccl":
            torch.cuda.set_device(0)  # the rank's one visible GPU
        torch.distributed.init_process_group(backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank,
                                             world_size=world, timeout=TIMEOUT)
    return Ranks(rank, world)


def close(ranks: Ranks) -> None:
    if ranks.world > 1 and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def gather(ranks: Ranks, obj: Any) -> List[Any]:
    """*obj* of every rank, in rank order (on every rank)."""
    if ranks.world == 1:
        return [obj]
    out: List[Any] = [None] * ranks.world
    torch.distributed.all_gather_object(out, obj)
    return out


def broadcast(ranks: Ranks, obj: Any) -> Any:
    """Rank 0's *obj* on every rank."""
    if ranks.world == 1:
        return obj
    box = [obj]
    torch.distributed.broadcast_object_list(box, src=0)
    return box[0]


def sum_floats(ranks: Ranks, values: Sequence[float], device: torch.device) -> List[float]:
    """*values* summed over the ranks."""
    if ranks.world == 1:
        return [float(v) for v in values]
    t = torch.tensor([float(v) for v in values], dtype=torch.float64, device=device)
    torch.distributed.all_reduce(t)
    return t.tolist()


def all_reduce_grads(ranks: Ranks, params: Sequence[torch.nn.Parameter]) -> None:
    """The gradients of *params* summed over the ranks (each rank's loss is
    already scaled by the global count), in one flat buffer."""
    if ranks.world == 1:
        return
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    flat = torch.cat([g.reshape(-1) for g in grads])
    torch.distributed.all_reduce(flat)
    offset = 0
    for p, g in zip(params, grads):
        n = g.numel()
        p.grad = flat[offset:offset + n].view_as(p).to(p.dtype)
        offset += n


def barrier(ranks: Ranks) -> None:
    if ranks.world > 1:
        torch.distributed.barrier()


def balance(costs: Sequence[float], world: int) -> List[List[int]]:
    """The item indices of each rank such that the ranks' summed costs are
    close (longest-processing-time first; ties in index order, so every rank
    computes the same split)."""
    loads: List[Tuple[float, int]] = [(0.0, r) for r in range(world)]
    out: List[List[int]] = [[] for _ in range(world)]
    for i in sorted(range(len(costs)), key=lambda i: (-costs[i], i)):
        load, r = min(loads)
        out[r].append(i)
        loads[r] = (load + costs[i], r)
    return [sorted(o) for o in out]
