"""Discrete choices with a hard forward and surrogate backward.

Every choice (which instruction, which tap, which channel) is a categorical over logits. The FORWARD always takes
the argmax, so training computes exactly what the compiled operator computes. The BACKWARD is straight-through
softmax: d logits = softmax Jacobian applied to <grad, candidate output>, and operands get either the selected
instruction's surrogate gradient (operand_grad="hard", default) or the softmax mixture of all candidates' ("soft").
Candidate outputs are recomputed in backward, one at a time, so memory is O(1) in the menu size.

  select_binary(a, b, logits, ops)        a, b [B, O, N, H, W]; logits [O, N, K]   -> [B, O, N, H, W]
  select_unary(x, logits, ops, mask)      x [B, O, N, H, W]; logits [O, N, U]; mask [O, N] ints (xorc / andc)
  tap_select(x, logits, groups, ks)       conv-shaped categorical gather (offsets / channels), see TapSelect
"""
import torch
import torch.nn.functional as F

from .intops import BINARY, UNARY, MASKED, masked_grads

CFG = {"tau": 1.0, "operand_grad": "hard", "noise": 0.0}


def _choice(logits):
    if CFG["noise"] > 0 and torch.is_grad_enabled():
        g = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-9, 1 - 1e-9)))
        return (logits + CFG["noise"] * g).argmax(-1)
    return logits.argmax(-1)


def _bc(t):          # [O, N] -> [1, O, N, 1, 1]
    return t[None, :, :, None, None]


def _softmax_jac(logits, raw):
    tau = CFG["tau"]
    p = torch.softmax(logits / tau, -1)
    return p * (raw - (p * raw).sum(-1, keepdim=True)) / tau, p


class _SelectBinary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, logits, ops):
        idx = _choice(logits)
        y = None
        for k, name in enumerate(ops):
            m = idx == k
            if not bool(m.any()):
                continue
            yk = BINARY[name][0](a, b)
            y = torch.where(_bc(m), yk, y) if y is not None else yk * _bc(m).float()
        ctx.save_for_backward(a, b, logits, idx)
        ctx.ops = ops
        return y

    @staticmethod
    def backward(ctx, g):
        a, b, logits, idx = ctx.saved_tensors
        ops = ctx.ops
        raw = torch.zeros_like(logits)
        da = torch.zeros_like(a) if ctx.needs_input_grad[0] else None
        db = torch.zeros_like(b) if ctx.needs_input_grad[1] else None
        soft = CFG["operand_grad"] == "soft"
        p = torch.softmax(logits / CFG["tau"], -1)
        for k, name in enumerate(ops):
            fwd, grd = BINARY[name]
            raw[..., k] = (g * fwd(a, b)).sum((0, 3, 4))
            w = _bc(p[..., k]) if soft else _bc(idx == k).float()
            if soft or bool((idx == k).any()):
                ga, gb = grd(a, b)
                if da is not None:
                    da += w * ga * g
                if db is not None:
                    db += w * gb * g
        dl, _ = _softmax_jac(logits, raw)
        return da, db, dl, None


def select_binary(a, b, logits, ops):
    return _SelectBinary.apply(a, b, logits, tuple(ops))


def _unary_fwd(name, x, mask_val):
    if name in MASKED:
        return MASKED[name](x, mask_val)
    return UNARY[name][0](x)


class _SelectUnary(torch.autograd.Function):
    """x [B, O, N, H, W]; logits [O, N, U]; mtheta [O, N, b] mask-bit logits (only used by xorc / andc)."""

    @staticmethod
    def forward(ctx, x, logits, mtheta, ops, b):
        idx = _choice(logits)
        mval = mask_value(mtheta, b) if mtheta is not None else None
        mv = _bc(mval) if mval is not None else None
        y = None
        for k, name in enumerate(ops):
            m = idx == k
            if not bool(m.any()):
                continue
            yk = _unary_fwd(name, x, mv)
            y = torch.where(_bc(m), yk, y) if y is not None else yk * _bc(m).float()
        ctx.save_for_backward(x, logits, idx, mtheta if mtheta is not None else torch.empty(0))
        ctx.ops, ctx.b = ops, b
        return y

    @staticmethod
    def backward(ctx, g):
        x, logits, idx, mtheta = ctx.saved_tensors
        ops, b = ctx.ops, ctx.b
        has_m = mtheta.numel() > 0
        mv = _bc(mask_value(mtheta, b)) if has_m else None
        raw = torch.zeros_like(logits)
        dx = torch.zeros_like(x)
        dm = torch.zeros_like(mtheta) if has_m else None
        soft = CFG["operand_grad"] == "soft"
        p = torch.softmax(logits / CFG["tau"], -1)
        for k, name in enumerate(ops):
            yk = _unary_fwd(name, x, mv)
            raw[..., k] = (g * yk).sum((0, 3, 4))
            sel = idx == k
            w = _bc(p[..., k]) if soft else _bc(sel).float()
            if not (soft or bool(sel.any())):
                continue
            if name in MASKED:
                gx, gm = masked_grads(name, x, mv, b)          # gm [B, O, N, H, W, b]
                dx += w * gx * g
                # the mask is learned through the selected slots only (its value is unused elsewhere)
                dm += (gm * (g * _bc(sel).float()).unsqueeze(-1)).sum((0, 3, 4))
            else:
                dx += w * UNARY[name][1](x) * g
        dl, _ = _softmax_jac(logits, raw)
        return dx, dl, dm, None, None


def mask_value(mtheta, b):
    """[O, N, b] bit logits -> [O, N] sign-extended b-bit integer (float)."""
    from .intops import bit_weights
    return ((mtheta > 0).float() * bit_weights(b, mtheta.device)).sum(-1)


def select_unary(x, logits, ops, mtheta=None, b=8):
    return _SelectUnary.apply(x, logits, mtheta, tuple(ops), b)


class _TapSelect(torch.autograd.Function):
    """Categorical gather written as a convolution with a one-hot kernel.
    x [B, Cin, H, W]; logits [O*N, Cin/groups * ks * ks]; out [B, O*N, H, W] (zero padding, stride 1).
    Forward: one-hot kernel, fp32 without TF32, so the gather is exact. Backward: the input gradient goes through the
    one-hot (hard) or softmax (soft) kernel; the logits get the conv weight-gradient pushed through the softmax."""

    @staticmethod
    def forward(ctx, x, logits, groups, ks):
        cin_g = x.shape[1] // groups
        idx = logits.argmax(-1)
        x = x.float()
        w = F.one_hot(idx, logits.shape[-1]).to(x.dtype).view(-1, cin_g, ks, ks)
        with torch.autocast(x.device.type, enabled=False), torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            y = F.conv2d(x, w, padding=ks // 2, groups=groups)
        ctx.save_for_backward(x, logits, w)
        ctx.groups, ctx.ks = groups, ks
        return y

    @staticmethod
    def backward(ctx, g):
        x, logits, w = ctx.saved_tensors
        groups, ks = ctx.groups, ctx.ks
        if CFG["operand_grad"] == "soft":
            w = torch.softmax(logits / CFG["tau"], -1).view_as(w)
        g = g.float()
        with torch.autocast(g.device.type, enabled=False):
            dx = (torch.nn.grad.conv2d_input(x.shape, w, g, padding=ks // 2, groups=groups)
                  if ctx.needs_input_grad[0] else None)
            dw = torch.nn.grad.conv2d_weight(x, w.shape, g, padding=ks // 2, groups=groups)
        dl, _ = _softmax_jac(logits, dw.reshape(logits.shape))
        return dx, dl, None, None


def tap_select(x, logits, groups, ks):
    return _TapSelect.apply(x, logits, groups, ks)


class STRound(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


def quantize(x, s, lo, hi):
    """q = clamp(round(x / s), lo, hi) as an integer-valued float; d/dx = 1/s and d/ds = -x/s^2 inside the range."""
    v = (x / s).clamp(lo, hi)
    return STRound.apply(v)
