"""Schedule-Free AdamW, and the few places a training loop touches its optimiser.

Reference: A. Defazio, X. Yang, H. Mehta, K. Mishchenko, A. Khaled, A. Cutkosky, "The Road Less Scheduled",
NeurIPS 2024 (arXiv:2405.15682), Algorithm 1 (Schedule-Free AdamW); the authors' package is
``facebookresearch/schedule_free`` (``AdamWScheduleFree``). Written from the paper's recursions, not copied from
the package, which is not a dependency here.

Three sequences per parameter: ``z`` the base iterate (an AdamW step without momentum), ``x`` the weighted average
of the ``z`` (the weights to evaluate and to save), ``y`` the point between them at which the gradient is taken.
With rate ``lr``, decay ``wd``, ``betas = (b1, b2)`` and ``W`` warm-up steps, at step ``t = 1, 2, ...``::

    y_t      = (1 - b1) z_t + b1 x_t
    g_t      = the gradient at y_t
    v_t      = b2 v_{t-1} + (1 - b2) g_t^2
    rate_t   = lr * sqrt(1 - b2^t) * min(1, t / W)
    z_{t+1}  = z_t - rate_t * g_t / (sqrt(v_t) + eps) - rate_t * wd * y_t
    c_{t+1}  = rate_t^2 / sum_{i <= t} rate_i^2
    x_{t+1}  = (1 - c_{t+1}) x_t + c_{t+1} z_{t+1}

There is no decay of the rate: after the warm-up it is constant, and the averaging does what a schedule does.

What differs from the authors' package (all three give the same sequences in exact arithmetic for a parameter that
has a gradient at every step):

* ``x`` is kept beside ``z``. The package keeps ``z`` alone and recovers ``x`` from the parameter by an
  interpolation, so its ``eval()`` then ``train()`` returns the weights up to rounding. Here ``eval()`` copies
  ``x`` in and ``train()`` recomputes ``y`` from ``x`` and ``z`` by the one expression the step uses: an exact
  round trip, so a run that evaluates, saves and resumes continues as one that did not. The cost is one more
  buffer per parameter.
* A parameter with no gradient at a step is left alone (as ``torch.optim.AdamW`` does), and its bias correction
  and its averaging weights count its own updates, not the group's steps. A training loop that draws one of
  several sources a step gives each source's modules a gradient on a share of the steps only; with the group's
  count, ``c`` would shrink as 1 / (all steps) while such a module moved on few of them, and its average would
  stay near its early values. The warm-up counts the optimiser's steps.
* The bias correction is in the rate (the paper's form), with ``eps`` added to ``sqrt(v_t)``.

A model with batch-norm running statistics collects them at ``y`` while training; the weights saved are ``x``.
The paper's authors say to recompute such statistics at ``x`` before an evaluation; nothing here does that.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch

KINDS = ("adamw", "schedulefree")


class ScheduleFreeAdamW(torch.optim.Optimizer):
    """See the module's text. Starts in train mode (the parameters hold ``y``); :meth:`eval` puts ``x`` in the
    parameters, :meth:`train` puts ``y`` back. The mode and the step count are in the parameter groups, so
    ``state_dict()`` carries them."""

    def __init__(self, params, lr: float = 1e-3, betas: tuple = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, warmup_steps: int = 0) -> None:
        if lr < 0 or eps < 0 or weight_decay < 0 or warmup_steps < 0:
            raise ValueError("lr, eps, weight_decay and warmup_steps are 0 or more")
        if not (0.0 < betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError("betas: 0 < b1 < 1 and 0 <= b2 < 1")
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay,
                                      warmup_steps=int(warmup_steps), k=0, train_mode=True))

    @property
    def train_mode(self) -> bool:
        return all(g["train_mode"] for g in self.param_groups)

    @torch.no_grad()
    def eval(self) -> None:
        """The parameters take the averaged weights ``x``."""
        for group in self.param_groups:
            if group["train_mode"]:
                for p in group["params"]:
                    st = self.state.get(p)
                    if st:
                        p.copy_(st["x"])
                group["train_mode"] = False

    @torch.no_grad()
    def train(self) -> None:
        """The parameters take the gradient point ``y``, from ``x`` and ``z`` as the step computes it."""
        for group in self.param_groups:
            if not group["train_mode"]:
                b1 = group["betas"][0]
                for p in group["params"]:
                    st = self.state.get(p)
                    if st:
                        p.copy_(torch.lerp(st["x"], st["z"], 1.0 - b1))
                group["train_mode"] = True

    @torch.no_grad()
    def step(self, closure=None):
        if not self.train_mode:
            raise RuntimeError("ScheduleFreeAdamW.step() in eval mode: call train() first (the parameters hold "
                               "the averaged weights, not the point the gradient belongs to)")
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            k = group["k"] + 1
            warm = min(1.0, k / group["warmup_steps"]) if group["warmup_steps"] > 0 else 1.0
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("ScheduleFreeAdamW does not take sparse gradients")
                st = self.state[p]
                if not st:
                    st["step"], st["weight_sum"] = 0, 0.0
                    st["z"] = p.detach().clone(memory_format=torch.preserve_format)
                    st["x"] = p.detach().clone(memory_format=torch.preserve_format)
                    st["v"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["step"] += 1
                z, x, v = st["z"], st["x"], st["v"]
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                rate = group["lr"] * warm * math.sqrt(1.0 - b2 ** st["step"])
                st["weight_sum"] += rate * rate
                c = rate * rate / st["weight_sum"] if st["weight_sum"] > 0 else 0.0
                update = g / v.sqrt().add_(group["eps"])
                if group["weight_decay"]:
                    update.add_(p, alpha=group["weight_decay"])          # the decay is taken at y
                z.add_(update, alpha=-rate)
                x.lerp_(z, c)
                p.copy_(torch.lerp(x, z, 1.0 - b1))                      # y of the next step
            group["k"] = k
        return loss


# ------------------------------------------------------------------------------- what a training loop calls

def build(kind: str, params, lr: float, weight_decay: float, warmup: int, betas: tuple = (0.9, 0.95)):
    """The optimiser of a run. ``adamw``: ``torch.optim.AdamW`` as the loops had it, its rate set per step by
    :func:`set_rate`. ``schedulefree``: :class:`ScheduleFreeAdamW` at a constant ``lr`` with ``warmup`` steps of
    its own linear warm-up."""
    if kind == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas)
    if kind == "schedulefree":
        return ScheduleFreeAdamW(params, lr=lr, weight_decay=weight_decay, betas=betas, warmup_steps=warmup)
    raise ValueError(f"optimizer is one of {', '.join(KINDS)}; got {kind!r}")


def set_rate(opt, kind: str, lr: float, step: int, warmup: int, steps: int) -> None:
    """The loop's own schedule, before step ``step`` of ``steps``: a linear warm-up, then a cosine to zero. It is
    applied to ``adamw`` alone; a schedule-free optimiser keeps the rate it was built with."""
    if kind != "adamw":
        return
    for g_ in opt.param_groups:
        g_["lr"] = lr * (step / warmup if step <= warmup
                         else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(steps - warmup, 1))))


def to_train(opt) -> None:
    """After a resume: a schedule-free state was saved in eval mode, the weights beside it are ``x``."""
    if hasattr(opt, "train"):
        opt.train()


@contextmanager
def averaged(opt):
    """Inside: the parameters hold the weights to evaluate and to save (``x`` of a schedule-free optimiser);
    after: what they held. Nothing for an optimiser without modes."""
    switch = hasattr(opt, "eval") and getattr(opt, "train_mode", False)
    if switch:
        opt.eval()
    try:
        yield
    finally:
        if switch:
            opt.train()


def saved_kind(checkpoint: dict) -> str:
    """The optimiser a checkpoint was trained with; one written before the option existed was ``adamw``."""
    return (checkpoint.get("record") or {}).get("optimizer", "adamw")
