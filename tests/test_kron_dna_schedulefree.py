"""``--optimizer schedulefree`` of the JEPA trainer: Schedule-Free AdamW (kron_dna.schedulefree) and what the
training loop does with it. The loop itself needs a card and data; these drive the functions it calls."""
from __future__ import annotations

import io
import math
import re
from pathlib import Path

import pytest
import torch

from kron_dna import schedulefree as SF

SCRIPT = Path(__file__).parents[1] / "scripts" / "kron_dna" / "jepa_tracks.py"


def problem(seed: int = 0, dtype=torch.float32, dev="cpu"):
    """A small least-squares problem (convex) and two parameters of a linear model."""
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(64, 6, generator=g, dtype=torch.float64).to(dtype).to(dev)
    w_true = torch.randn(6, generator=g, dtype=torch.float64).to(dtype).to(dev)
    y = a @ w_true + 0.5
    w = torch.nn.Parameter(torch.zeros(6, dtype=dtype, device=dev))
    b = torch.nn.Parameter(torch.zeros(1, dtype=dtype, device=dev))
    loss = lambda: ((a @ w + b - y) ** 2).mean()                     # noqa: E731
    return w, b, loss, w_true


def one_step(opt, loss):
    opt.zero_grad(set_to_none=True)
    l_ = loss()
    l_.backward()
    opt.step()
    return float(l_)


# ---------------------------------------------------------------------------------------------- (a) adamw

def test_adamw_is_the_optimiser_and_the_schedule_the_loop_had_bit_for_bit():
    lr, warmup, steps, wd = 2e-4, 5, 40, 0.01
    w1, b1, loss1, _ = problem()
    w2, b2, loss2, _ = problem()
    old = torch.optim.AdamW([w1, b1], lr=lr, weight_decay=wd, betas=(0.9, 0.95))          # the loop before
    new = SF.build("adamw", [w2, b2], lr, wd, warmup)
    assert type(new) is torch.optim.AdamW and new.defaults == old.defaults
    for step in range(1, steps + 1):
        for g_ in old.param_groups:                                                        # the lines replaced
            g_["lr"] = lr * (step / warmup if step <= warmup
                             else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(steps - warmup, 1))))
        SF.set_rate(new, "adamw", lr, step, warmup, steps)
        assert new.param_groups[0]["lr"] == old.param_groups[0]["lr"]
        one_step(old, loss1), one_step(new, loss2)
        with SF.averaged(new):                                                             # nothing for adamw
            assert torch.equal(w1, w2) and torch.equal(b1, b2)
    assert new.param_groups[0]["lr"] == 0.0                                                # the cosine ended at zero
    SF.to_train(new)
    assert torch.equal(w1, w2) and not hasattr(new, "eval")
    with pytest.raises(ValueError, match="adamw, schedulefree"):
        SF.build("sgd", [w2], lr, wd, warmup)


# ------------------------------------------------------------------------------ (b) the algorithm, converging

def test_schedule_free_follows_the_papers_recursions_and_x_is_the_weighted_average_of_z():
    lr, wd, b1, b2, eps, warm = 0.05, 0.01, 0.9, 0.95, 1e-8, 4
    w, b, loss, _ = problem(dtype=torch.float64)
    opt = SF.ScheduleFreeAdamW([w, b], lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd, warmup_steps=warm)
    # the recursions written out on their own, for w
    z = w.detach().clone()
    x, v, total = z.clone(), torch.zeros_like(z), 0.0
    zs, rates = [], []
    for t in range(1, 31):
        y = (1 - b1) * z + b1 * x
        assert torch.allclose(w.detach(), y, rtol=0, atol=1e-12)          # the gradient is taken at y
        opt.zero_grad(set_to_none=True)
        loss().backward()
        g = w.grad.clone()
        opt.step()
        v = b2 * v + (1 - b2) * g * g
        rate = lr * math.sqrt(1 - b2 ** t) * min(1.0, t / warm)
        z = z - rate * g / (v.sqrt() + eps) - rate * wd * y
        total += rate ** 2
        c = rate ** 2 / total
        x = (1 - c) * x + c * z
        zs.append(z.clone()), rates.append(rate)
        st = opt.state[w]
        assert torch.allclose(st["z"], z, rtol=0, atol=1e-12) and torch.allclose(st["x"], x, rtol=0, atol=1e-12)
    assert rates[3] / rates[0] == pytest.approx(4 * math.sqrt((1 - b2 ** 4) / (1 - b2)))   # the linear warm-up
    # x is the average of the z the steps gave, each weighted by its squared rate (c_2 = 1: x_1 drops out)
    mean = sum(r ** 2 * z_ for r, z_ in zip(rates, zs)) / sum(r ** 2 for r in rates)
    opt.eval()
    assert torch.allclose(w.detach(), mean, rtol=0, atol=1e-12) and torch.equal(w.detach(), opt.state[w]["x"])
    assert opt.param_groups[0]["k"] == 30 and opt.state[w]["step"] == 30


def test_schedule_free_converges_on_a_convex_problem_and_the_average_is_at_the_solution():
    w, b, loss, w_true = problem()
    opt = SF.build("schedulefree", [w, b], 0.05, 0.0, 20)
    first = float(loss())
    for _ in range(1500):
        one_step(opt, loss)
    at_y = float(loss())
    with SF.averaged(opt):
        at_x = float(loss())
        assert torch.allclose(w.detach(), w_true, atol=2e-2) and abs(float(b.detach()) - 0.5) < 2e-2
    assert first > 1.0 and at_x < 1e-3 and at_y < 1e-3


def test_a_parameter_without_a_gradient_is_left_alone_and_averages_over_its_own_steps():
    """The trainer draws one source a step: another source's modules have no gradient then."""
    w, b, loss, _ = problem(dtype=torch.float64)
    u = torch.nn.Parameter(torch.ones(3, dtype=torch.float64))
    opt = SF.ScheduleFreeAdamW([w, b, u], lr=0.05, betas=(0.9, 0.95))
    seen = []
    for t in range(1, 41):
        opt.zero_grad(set_to_none=True)
        l_ = loss() + ((u - 3.0) ** 2).sum() if t % 4 == 0 else loss()
        before = u.detach().clone()
        l_.backward()
        opt.step()
        if t % 4:
            assert torch.equal(u.detach(), before)
        else:
            seen.append((opt.state[u]["z"].clone(), 0.05 * math.sqrt(1 - 0.95 ** len(seen + [0]))))
    assert opt.state[u]["step"] == 10 and opt.state[w]["step"] == 40 and opt.param_groups[0]["k"] == 40
    mean = sum(r ** 2 * z_ for z_, r in seen) / sum(r ** 2 for _, r in seen)
    assert torch.allclose(opt.state[u]["x"], mean, rtol=0, atol=1e-12)


# ------------------------------------------------------------------------------------- (c) train() / eval()

def test_eval_and_train_are_an_exact_round_trip_and_a_step_in_eval_mode_is_refused():
    w, b, loss, _ = problem()
    opt = SF.build("schedulefree", [w, b], 0.05, 0.01, 5)
    opt.eval(), opt.train()                                           # before any step: nothing to move
    for _ in range(25):
        one_step(opt, loss)
    y = [w.detach().clone(), b.detach().clone()]
    for _ in range(5):
        opt.eval()
        assert not opt.train_mode and torch.equal(w.detach(), opt.state[w]["x"])
        assert not torch.equal(w.detach(), y[0])                      # x is another point than y
        x = [w.detach().clone(), b.detach().clone()]
        opt.eval()                                                    # twice is once
        opt.train()
        assert opt.train_mode and torch.equal(w.detach(), y[0]) and torch.equal(b.detach(), y[1])
        opt.train()
        assert torch.equal(w.detach(), y[0])
        with SF.averaged(opt):
            assert torch.equal(w.detach(), x[0]) and torch.equal(b.detach(), x[1])
        assert opt.train_mode and torch.equal(w.detach(), y[0])
    opt.eval()
    with pytest.raises(RuntimeError, match="eval mode"):
        opt.step()
    with SF.averaged(opt):                                            # already in eval mode: left there
        pass
    assert not opt.train_mode


# ---------------------------------------------------------------------------------- (d) checkpoint and resume

def test_a_checkpoint_saved_in_eval_mode_resumes_and_continues_identically():
    lr, wd, warm = 0.05, 0.01, 30                                     # the save falls inside the warm-up
    w0, b0, loss0, _ = problem()
    straight = SF.build("schedulefree", [w0, b0], lr, wd, warm)
    for _ in range(40):
        one_step(straight, loss0)                                     # never evaluated, never saved

    w1, b1, loss1, _ = problem()
    opt = SF.build("schedulefree", [w1, b1], lr, wd, warm)
    for _ in range(17):
        one_step(opt, loss1)
    buf = io.BytesIO()
    with SF.averaged(opt):                                            # as the trainer saves
        assert torch.equal(w1.detach(), opt.state[w1]["x"])           # the weights of the checkpoint are x
        torch.save(dict(w=w1.detach().clone(), b=b1.detach().clone(), optimizer=opt.state_dict(),
                        record=dict(optimizer="schedulefree")), buf)
    buf.seek(0)
    s = torch.load(buf, map_location="cpu", weights_only=False)
    assert SF.saved_kind(s) == "schedulefree"
    assert s["optimizer"]["param_groups"][0]["train_mode"] is False and s["optimizer"]["param_groups"][0]["k"] == 17

    w2, b2, loss2, _ = problem()
    with torch.no_grad():
        w2.copy_(s["w"]), b2.copy_(s["b"])
    again = SF.build("schedulefree", [w2, b2], lr, wd, warm)
    again.load_state_dict(s["optimizer"])
    assert not again.train_mode and again.param_groups[0]["k"] == 17 and again.state[w2]["step"] == 17
    SF.to_train(again)
    assert again.train_mode and torch.equal(w2.detach(), w1.detach())
    for _ in range(23):
        one_step(again, loss2)
    assert torch.equal(w2.detach(), w0.detach()) and torch.equal(b2.detach(), b0.detach())
    for k_ in ("z", "x", "v"):
        assert torch.equal(again.state[w2][k_], straight.state[w0][k_])
    assert again.state[w2]["weight_sum"] == straight.state[w0]["weight_sum"]
    assert again.param_groups[0]["k"] == 40


def test_a_checkpoint_from_before_the_option_is_adamw():
    assert SF.saved_kind({}) == "adamw" and SF.saved_kind(dict(record=dict(lr=2e-4))) == "adamw"
    assert SF.saved_kind(dict(record=dict(optimizer="schedulefree"))) == "schedulefree"


# ------------------------------------------------------------------------------------- (e) the trainer's side

def test_with_the_option_on_the_loops_decay_is_not_applied_and_the_rate_stays():
    lr, warmup, steps = 0.05, 5, 40
    w, b, loss, _ = problem()
    opt = SF.build("schedulefree", [w, b], lr, 0.0, warmup)
    assert isinstance(opt, SF.ScheduleFreeAdamW) and opt.defaults["betas"] == (0.9, 0.95)
    assert opt.defaults["warmup_steps"] == warmup                    # the method's warm-up takes --warmup
    moved = []
    for step in range(1, steps + 1):
        SF.set_rate(opt, "schedulefree", lr, step, warmup, steps)
        assert opt.param_groups[0]["lr"] == lr                       # never the cosine's value
        before = opt.state[w]["z"].clone() if opt.state[w] else w.detach().clone()
        one_step(opt, loss)
        moved.append(float((opt.state[w]["z"] - before).abs().max()))
    assert moved[-1] > 0 and moved[0] < moved[4]                     # the last step still moves; adamw's is at rate 0


def test_the_trainer_has_the_option_in_its_record_and_switches_modes_where_it_evaluates_and_saves():
    src = SCRIPT.read_text()
    start = src.index("record = dict(code=code")
    record = src[start:src.index('with open(out / "manifest.txt"', start)]
    assert "optimizer=optimizer" in record
    assert 'optimizer: str = typer.Option("adamw"' in src
    assert "opt = SF.build(optimizer, params, lr, weight_decay, warmup)" in src
    assert "SF.set_rate(opt, optimizer, lr, step, warmup, steps)" in src
    assert 'g_["lr"] =' not in src and "torch.optim.AdamW(" not in src       # no second schedule, no second optimiser
    assert re.search(r"with SF\.averaged\(opt\):[^\n]*\n\s+ev = evaluate\(\)", src)
    assert len(re.findall(r"\bevaluate\(\)", src)) == 2                       # its definition and that one call
    saves = [m.start() for m in re.finditer(r"(?<!def )\bsave\((?:ck|out)", src)]
    block = src.index("with SF.averaged(opt):                    # schedulefree: the averaged weights are saved")
    assert len(saves) == 2 and all(block < at < block + 400 for at in saves)  # every save is inside
    assert src.index('opt.load_state_dict(s["optimizer"])') < src.index("SF.to_train(opt)")
    assert "if SF.saved_kind(s) != optimizer:" in src


# ------------------------------------------------------------------------------ mixed precision, on a card

@pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 with a gradient scaler needs a CUDA card")
def test_fp16_with_the_scaler_and_clipping_trains_and_resumes_on_a_card():
    dev = torch.device("cuda")
    torch.manual_seed(0)

    def run(n_first: int, n_more: int):
        torch.manual_seed(0)
        net = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 1)).to(dev)
        a = torch.randn(256, 16, device=dev)
        t = a[:, :1] * 2.0 - a[:, 1:2]
        params = list(net.parameters())
        opt = SF.build("schedulefree", params, 3e-3, 0.01, 10)
        scaler = torch.amp.GradScaler("cuda", enabled=True)

        def steps(k):
            last = None
            for _ in range(k):
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = ((net(a) - t) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                assert torch.isfinite(norm)
                scaler.step(opt)
                scaler.update()
                last = float(loss)
            return last

        first = steps(1)
        steps(n_first - 1)
        if n_more:
            with SF.averaged(opt):
                saved = dict(net={k_: v.clone() for k_, v in net.state_dict().items()}, opt=opt.state_dict(),
                             scaler=scaler.state_dict())
                buf = io.BytesIO()
                torch.save(saved, buf)
            buf.seek(0)
            s = torch.load(buf, map_location="cpu", weights_only=False)
            net.load_state_dict(s["net"])
            opt = SF.build("schedulefree", params, 3e-3, 0.01, 10)
            opt.load_state_dict(s["opt"])
            SF.to_train(opt)
            assert opt.state[params[0]]["z"].device.type == "cuda"
            last = steps(n_more)
        else:
            last = None
        with SF.averaged(opt), torch.no_grad():
            at_x = float(((net(a) - t) ** 2).mean())
        return first, last, at_x, [p.detach().clone() for p in params], opt.param_groups[0]["k"]

    first, _, at_x, whole, k = run(300, 0)
    assert k == 300 and at_x < 0.1 * first                           # every step was taken, the average learned
    _, _, at_x2, parts, k2 = run(120, 180)                           # the same run, saved and resumed at 120
    assert k2 == 300 and at_x2 == at_x and all(torch.equal(p, q) for p, q in zip(whole, parts))
