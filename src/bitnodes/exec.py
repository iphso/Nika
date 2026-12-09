"""Reference executor of an exported BitNode program: int32 arithmetic only, no training code.

execute(prog, x) -> y with the node's exact semantics:
    q   = int32(rint(clamp(x_fp32 * inv_s[c], -2^(b-1), 2^(b-1) - 1)))
    v   = gathered q (zero padding outside the frame)
    u_n = U_n(v_n) + c_n ; tree of binary instructions ; r (int32)
    y   = fp32(r) * s_out + bias
It also returns r (return_int=True) for bit-exact comparisons.
"""
import torch
import torch.nn.functional as F

_BIN = {
    "add": lambda a, b: a + b, "sub": lambda a, b: a - b, "max": torch.maximum, "min": torch.minimum,
    "avg": lambda a, b: (a + b) >> 1, "absdiff": lambda a, b: (a - b).abs(), "xor": lambda a, b: a ^ b,
    "and": lambda a, b: a & b, "or": lambda a, b: a | b, "andn": lambda a, b: a & ~b,
    "a": lambda a, b: a, "b": lambda a, b: b,
}
_UN = {
    "id": lambda x: x, "neg": lambda x: -x, "shr1": lambda x: x >> 1, "shr2": lambda x: x >> 2,
    "shr3": lambda x: x >> 3, "shl1": lambda x: x << 1, "abs": lambda x: x.abs(),
    "relu": lambda x: x.clamp_min(0), "not": lambda x: ~x,
}


def quant_int(x, inv_s, b):
    lo, hi = -(2 ** (b - 1)), 2 ** (b - 1) - 1
    v = (x.float() * inv_s.view(1, -1, 1, 1)).clamp(lo, hi)
    return torch.round(v).to(torch.int32)


def _shift(q, dy, dx):
    """q[..., y + dy, x + dx] with zeros outside (q [B, H, W] int32)."""
    B, H, W = q.shape
    out = torch.zeros_like(q)
    ys, ye = max(0, -dy), min(H, H - dy)
    xs, xe = max(0, -dx), min(W, W - dx)
    if ys < ye and xs < xe:
        out[:, ys:ye, xs:xe] = q[:, ys + dy:ye + dy, xs + dx:xe + dx]
    return out


def run_tree(leaf_vals, spec):
    u = []
    for v, lf in zip(leaf_vals, spec["leaves"]):
        op = lf["op"]
        if op == "xorc":
            t = v ^ int(lf["mask"])
        elif op == "andc":
            t = v & int(lf["mask"])
        else:
            t = _UN[op](v)
        if lf["c"]:
            t = t + int(lf["c"])
        u.append(t)
    for lv in spec["levels"]:
        u = [_BIN[op](u[2 * i], u[2 * i + 1]) for i, op in enumerate(lv)]
    return u[0]


@torch.no_grad()
def execute(prog, x, return_int=False):
    kind, b = prog["kind"], prog["b"]
    dev = x.device
    inv_s = torch.tensor(prog["inv_s"], device=dev, dtype=torch.float32)
    s_out = torch.tensor(prog["s_out"], device=dev, dtype=torch.float32)
    bias = torch.tensor(prog["bias"], device=dev, dtype=torch.float32)
    if kind == "act" and x.dim() == 4 and prog.get("channels_last"):
        x = x.permute(0, 3, 1, 2)
    q = quant_int(x, inv_s, b)                    # [B, Cin, H, W] int32
    outs = []
    for o, spec in enumerate(prog["outputs"]):
        if kind == "spatial":
            leaves = [_shift(q[:, o], dy, dx) for dy, dx in prog["taps"][o]]
        elif kind == "act":
            leaves = [q[:, o]] * prog["N"]
        elif kind == "mix":
            leaves = [q[:, ci] for ci in prog["chan"][o]]
        else:
            raise ValueError(kind)
        outs.append(run_tree(leaves, spec))
    r = torch.stack(outs, 1)
    y = r.float() * s_out.view(1, -1, 1, 1) + bias.view(1, -1, 1, 1)
    return (y, r) if return_int else y
