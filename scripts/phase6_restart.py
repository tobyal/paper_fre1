"""Recovery for Phase 6 baseline runs. State is local to one seed and stage."""
from pathlib import Path
import random
import time
import numpy as np
import torch

class Recovery:
    def __init__(self, out, stage, epochs, net, opt, sched):
        self.path = out.parents[1] / "checkpoints" / "resume" / (out.stem + "." + stage + ".pt")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state = net, opt, sched
        self.epochs = epochs
        self.start = time.time()
        self.elapsed = 0.
        self.stage = stage

    def load(self, *default):
        if not self.path.exists():
            return (1, *default)
        net, opt, sched = self.state
        saved = torch.load(self.path, map_location="cpu")
        assert saved["epochs"] == self.epochs
        net.load_state_dict(saved["net"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        if saved["after"] is not None:
            sched.after_scheduler.load_state_dict(saved["after"])
        random.setstate(saved["python"])
        np.random.set_state(saved["numpy"])
        torch.set_rng_state(saved["cpu"])
        torch.cuda.set_rng_state(saved["gpu"])
        self.elapsed = saved["elapsed"]
        print("RESUME", self.path.name, saved["epoch"], flush=True)
        return (saved["epoch"] + 1, *saved["best"])

    def save(self, ep, *best):
        net, opt, sched = self.state
        elapsed = time.time() - self.start + self.elapsed
        print(f"[{self.stage}] epoch={ep}/{self.epochs} elapsed={elapsed:.1f}s peak={torch.cuda.max_memory_allocated()/2**20:.0f}MiB",flush=True)
        if ep != self.epochs and ep % (10 if self.epochs >= 50 else 2):
            return
        schedule = sched.state_dict()
        after = schedule.pop("after_scheduler", None)
        tmp = self.path.with_suffix(".tmp")
        torch.save(dict(epoch=ep, epochs=self.epochs, elapsed=elapsed, net=net.state_dict(),
                        opt=opt.state_dict(), sched=schedule, after=after.state_dict() if after else None,
                        best=best, python=random.getstate(), numpy=np.random.get_state(),
                        cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state()), tmp)
        tmp.replace(self.path)


def long_attention(model):
    """Same unmasked softmax(QK^T / sqrt(d))V via PyTorch SDPA for long sequences."""
    from types import MethodType
    from torch.nn.functional import scaled_dot_product_attention
    def efficient(self, q, k, v):
        if max(q.shape[1], k.shape[1]) < 128:
            return type(self).forward(self, q, k, v)
        def split(x):
            return x.view(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)
        y = scaled_dot_product_attention(split(self.to_q(q)), split(self.to_k(k)),
                                         split(self.to_v(v)), scale=self.scale, dropout_p=0.)
        return self.to_out(y.transpose(1, 2).flatten(2))
    for block in model.modules():
        if type(block).__name__ == 'Attention' and all(hasattr(block, k) for k in ('to_q','to_k','to_v','scale','to_out','heads')):
            block.forward = MethodType(efficient, block)
