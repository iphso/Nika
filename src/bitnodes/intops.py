"""Integer instruction set of a BitNode, its exact semantics and its surrogate gradients.

Values are integers held in float32 tensors during training (exact below 2^24) and in int32 at execution. Word
semantics are "wide": every instruction acts on 32-bit two's complement registers, operands start as signed b-bit
words (b = the node's input width, sign-extended), nothing wraps inside a program (a depth-d tree of add/sub grows by
at most d bits), and the node's output is saturated when it is converted back. Bitwise instructions on sign-extended
b-bit words stay inside the b-bit signed range, so they are closed.

Surrogate gradients (backward only; the forward is always the exact instruction):
  piecewise-linear instructions (add, sub, max, min, avg, absdiff, neg, shifts, abs, relu, not): their exact local
      (sub)gradient, wrap/floor ignored.
  bitwise instructions: the "bit regression surrogate" (BRS). For f(x, y) applied bit by bit, d f / d x is the
      slope of the least-squares line through x -> f(x, y) over uniform B-bit x, which works out to
          d(x & y)/dx = rho(y),  d(x | y)/dx = 1 - rho(y),  d(x ^ y)/dx = 1 - 2 rho(y),
          rho(y) = sum_{j<B} 3 * 4^j / (4^B - 1) * bit_j(y)                 (sign bit = bit B-1, two's complement)
      so AND with all-ones is the identity, XOR with -1 (= NOT) is negation, AND with a small positive mask is ~0.
  Alternatives for the ablation (surrogate="ste": every bitwise instruction passes gradient 1 to both operands;
  surrogate="fd": central finite difference over +-2^(B/2) evaluated on the hard instruction).

Constant-operand bitwise instructions (xorc, andc) learn their mask bit by bit: m = sum_j w_j [theta_j > 0] with
w_j = 2^j (w_{b-1} = -2^{b-1}); d f / d m_j uses the bit's multilinear partial (AND: w_j x_j, XOR: w_j (1 - 2 x_j)).
"""
import torch

SURROGATE = {"mode": "brs", "B": 10}


def set_surrogate(mode="brs", B=10):
    assert mode in ("brs", "ste", "fd")
    SURROGATE.update(mode=mode, B=int(B))


def _i(x):
    return x.to(torch.int32)


def _f(x):
    return x.to(torch.float32)


def rho(v, B=None):
    """BRS response weight of operand v (float holding ints) -> float in [0, 1]."""
    B = B or SURROGATE["B"]
    vi = _i(v)
    acc = torch.zeros_like(v, dtype=torch.float32)
    den = float(4 ** B - 1)
    for j in range(B):
        acc = acc + ((vi >> j) & 1).to(torch.float32) * (3.0 * 4 ** j / den)
    return acc


def bits(v, b):
    """[..., b] float bits of the sign-extended b-bit word v."""
    vi = _i(v)
    return torch.stack([((vi >> j) & 1).to(torch.float32) for j in range(b)], -1)


def bit_weights(b, device):
    w = torch.tensor([2.0 ** j for j in range(b)], device=device)
    w[b - 1] = -(2.0 ** (b - 1))
    return w


# ---------------------------------------------------------------- binary instructions (both operands variable)
# name -> (forward(a, b) exact, grad(a, b) -> (da, db) surrogate, cost in GPU instructions at int32)
def _bw(name):
    def fwd(a, b):
        ai, bi = _i(a), _i(b)
        r = {"xor": ai ^ bi, "and": ai & bi, "or": ai | bi, "andn": ai & ~bi}[name]
        return _f(r)

    def grad(a, b):
        m = SURROGATE["mode"]
        if m == "ste":
            one = torch.ones_like(a)
            return one, (-one if name == "andn" else one)
        if m == "fd":
            h = float(2 ** (SURROGATE["B"] // 2))
            return (fwd(a + h, b) - fwd(a - h, b)) / (2 * h), (fwd(a, b + h) - fwd(a, b - h)) / (2 * h)
        ra, rb = rho(a), rho(b)
        if name == "and":
            return rb, ra
        if name == "or":
            return 1 - rb, 1 - ra
        if name == "xor":
            return 1 - 2 * rb, 1 - 2 * ra
        return 1 - rb, -ra                    # andn: a & ~b
    return fwd, grad


def _sgn(x):
    return (x > 0).float() - (x < 0).float()


BINARY = {
    "add": (lambda a, b: a + b, lambda a, b: (torch.ones_like(a), torch.ones_like(b))),
    "sub": (lambda a, b: a - b, lambda a, b: (torch.ones_like(a), -torch.ones_like(b))),
    "max": (torch.maximum, lambda a, b: ((a > b).float() + 0.5 * (a == b).float(),
                                         (b > a).float() + 0.5 * (a == b).float())),
    "min": (torch.minimum, lambda a, b: ((a < b).float() + 0.5 * (a == b).float(),
                                         (b < a).float() + 0.5 * (a == b).float())),
    "avg": (lambda a, b: torch.floor((a + b) * 0.5), lambda a, b: (torch.full_like(a, 0.5), torch.full_like(b, 0.5))),
    "absdiff": (lambda a, b: (a - b).abs(), lambda a, b: (_sgn(a - b), -_sgn(a - b))),
    "xor": _bw("xor"), "and": _bw("and"), "or": _bw("or"), "andn": _bw("andn"),
    "a": (lambda a, b: a, lambda a, b: (torch.ones_like(a), torch.zeros_like(b))),
    "b": (lambda a, b: b, lambda a, b: (torch.zeros_like(a), torch.ones_like(b))),
}
# int32 C expression for codegen (operands a, b are int32 lvalues)
BINARY_C = {
    "add": "({a} + {b})", "sub": "({a} - {b})", "max": "max({a}, {b})", "min": "min({a}, {b})",
    "avg": "(({a} + {b}) >> 1)", "absdiff": "abs({a} - {b})", "xor": "({a} ^ {b})", "and": "({a} & {b})",
    "or": "({a} | {b})", "andn": "({a} & ~{b})", "a": "{a}", "b": "{b}",
}

# ---------------------------------------------------------------- unary instructions (leaf preprocessing)
UNARY = {
    "id": (lambda x: x, lambda x: torch.ones_like(x)),
    "neg": (lambda x: -x, lambda x: -torch.ones_like(x)),
    "shr1": (lambda x: torch.floor(x * 0.5), lambda x: torch.full_like(x, 0.5)),
    "shr2": (lambda x: torch.floor(x * 0.25), lambda x: torch.full_like(x, 0.25)),
    "shr3": (lambda x: torch.floor(x * 0.125), lambda x: torch.full_like(x, 0.125)),
    "shl1": (lambda x: x * 2, lambda x: torch.full_like(x, 2.0)),
    "abs": (lambda x: x.abs(), lambda x: _sgn(x)),
    "relu": (lambda x: x.clamp_min(0), lambda x: (x > 0).float()),
    "not": (lambda x: -x - 1, lambda x: -torch.ones_like(x)),
}
UNARY_C = {"id": "{x}", "neg": "(-{x})", "shr1": "({x} >> 1)", "shr2": "({x} >> 2)", "shr3": "({x} >> 3)",
           "shl1": "({x} << 1)", "abs": "abs({x})", "relu": "max({x}, 0)", "not": "(~{x})"}

# constant-mask unary instructions: f(x, m) with per-slot b-bit mask m
MASKED = {
    "xorc": (lambda x, m: _f(_i(x) ^ _i(m))),
    "andc": (lambda x, m: _f(_i(x) & _i(m))),
}
MASKED_C = {"xorc": "({x} ^ {m})", "andc": "({x} & {m})"}


def masked_grads(name, x, m, b, gs):
    """-> (dx, dm [O, N, b]) for the mask instruction (BRS / ste / fd on x; multilinear on the mask bits).

    gs [B, O, N, H, W] is the upstream gradient restricted to the slots that selected this instruction.
    dm is reduced bit by bit so the [B, O, N, H, W, b] bit tensor is never materialised.
    """
    mode = SURROGATE["mode"]
    vi = _i(x)
    w = bit_weights(b, x.device)
    dm = []
    for j in range(b):
        bj = ((vi >> j) & 1).to(torch.float32)
        t = gs * (1 - 2 * bj) if name == "xorc" else gs * bj
        dm.append(t.sum((0, 3, 4)) * w[j])
        del bj, t
    dm = torch.stack(dm, -1)
    if mode == "ste":
        dx = torch.ones_like(x)
    elif mode == "fd":
        h = float(2 ** (SURROGATE["B"] // 2))
        dx = (MASKED[name](x + h, m) - MASKED[name](x - h, m)) / (2 * h)
    else:
        dx = 1 - 2 * rho(m) if name == "xorc" else rho(m)
    return dx, dm
