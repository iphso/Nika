"""BitNode modules. One engine (TreeProgram) and three ways to feed it.

TreeProgram(O, N): for each of O outputs, N leaves (N a power of 2) are preprocessed by one learned unary instruction
plus a learned integer constant, then reduced by a binary tree of learned binary instructions (N - 1 of them):

    leaf_n = U_{o,n}(v_{o,n}) + c_{o,n}            U in the unary menu (id, neg, shifts, abs, relu, not, xorc, andc)
    level  = B_{o,l,i}(left, right)                 B in the binary menu (add, sub, max, min, avg, absdiff, xor, ...)

What the leaves v_{o,n} are defines the node:
  BitSpatial(C, ks, N)  depthwise: v_{c,n} = q_c(p + offset_{c,n}), offset learned in a ks x ks window
  BitAct(C, N)          pointwise: v_{c,n} = q_c(p) for every n (a per-channel learned scalar program)
  BitMix(Cin, Cout, N)  channel mixing: v_{o,n} = q_{ch(o,n)}(p), input channel learned
  BitConv(Cin, Cout, ks, N)  both: (channel, offset) learned jointly
Each node quantises its input to signed b-bit integers (q = clamp(rint(x * inv_s)), inv_s per input channel,
learned in log space) and dequantises its integer output r with y = r * s_out + bias (per output channel).

node.program() exports the discrete operator (JSON-able): the selected taps / instructions / constants / scales, and
nothing of the training machinery. execute(program, x) (exec.py) runs it with int32 arithmetic only.
"""
import math

import torch
import torch.nn as nn

from .select import select_binary, select_unary, tap_select, STRound, mask_value

BIN_MENU = ("add", "sub", "max", "min", "avg", "absdiff", "xor", "and", "or", "andn", "a", "b")
UN_MENU = ("id", "neg", "shr1", "shr2", "shr3", "shl1", "abs", "relu", "not", "xorc", "andc")
ARITH_BIN = ("add", "sub", "max", "min", "avg", "absdiff", "a", "b")          # control menus (no bitwise)
ARITH_UN = ("id", "neg", "shr1", "shr2", "shr3", "shl1", "abs", "relu")
TROPICAL_BIN = ("max", "min")                                                 # morphological control
SHIFTADD_UN = ("id", "neg", "shr1", "shr2", "shr3", "shl1")                   # shift-add control
SHIFTADD_BIN = ("add",)


class TreeProgram(nn.Module):
    def __init__(self, O, N, b=8, bin_menu=BIN_MENU, un_menu=UN_MENU, init_bin=None, init_un=None, init_scale=0.1,
                 learn_const=True):
        super().__init__()
        assert N >= 1 and (N & (N - 1)) == 0, "N must be a power of 2"
        self.O, self.N, self.b = O, N, b
        self.bin_menu, self.un_menu = tuple(bin_menu), tuple(un_menu)
        self.ulog = nn.Parameter(torch.randn(O, N, len(self.un_menu)) * init_scale)
        if init_un is not None:
            with torch.no_grad():
                self.ulog[..., self.un_menu.index(init_un)] += 2.0
        self.has_mask = any(u in ("xorc", "andc") for u in self.un_menu)
        self.mtheta = nn.Parameter(torch.randn(O, N, b) * 0.5) if self.has_mask else None
        self.c = nn.Parameter(torch.zeros(O, N)) if learn_const else None
        self.blog = nn.ParameterList()
        n = N
        while n > 1:
            n //= 2
            p = torch.randn(O, n, len(self.bin_menu)) * init_scale
            if init_bin is not None:
                p[..., self.bin_menu.index(init_bin)] += 2.0
            self.blog.append(nn.Parameter(p))

    def forward(self, v):                     # v [B, O, N, H, W] integer-valued float -> [B, O, H, W]
        u = select_unary(v, self.ulog, self.un_menu, self.mtheta, self.b)
        if self.c is not None:
            u = u + STRound.apply(self.c)[None, :, :, None, None]
        for lg in self.blog:
            u = select_binary(u[:, :, 0::2], u[:, :, 1::2], lg, self.bin_menu)
        return u[:, :, 0]

    @torch.no_grad()
    def program(self):
        un = self.ulog.argmax(-1).tolist()
        m = mask_value(self.mtheta, self.b).long().tolist() if self.has_mask else None
        c = torch.round(self.c).long().tolist() if self.c is not None else [[0] * self.N] * self.O
        levels = [lg.argmax(-1).tolist() for lg in self.blog]
        out = []
        for o in range(self.O):
            leaves = []
            for n in range(self.N):
                op = self.un_menu[un[o][n]]
                leaves.append({"op": op, "mask": (m[o][n] if op in ("xorc", "andc") else None), "c": c[o][n]})
            out.append({"leaves": leaves, "levels": [[self.bin_menu[i] for i in lv[o]] for lv in levels]})
        return out

    def usage(self):
        """Histogram of selected instructions (for reporting the discovered operator space)."""
        h = {}
        for name, lg, menu in [("un", self.ulog, self.un_menu)] + [(f"bin{i}", lg, self.bin_menu)
                                                                  for i, lg in enumerate(self.blog)]:
            idx = lg.argmax(-1).flatten().tolist()
            for i in idx:
                key = menu[i]
                h[key] = h.get(key, 0) + 1
        return h


class _Quant(nn.Module):
    """Per-channel signed b-bit input quantiser (lazy data init: inv_s = 2^(b-1) / (k * std))."""

    def __init__(self, C, b, k=3.0):
        super().__init__()
        self.b, self.k = b, k
        self.log_inv_s = nn.Parameter(torch.zeros(C))
        self.register_buffer("inited", torch.zeros((), dtype=torch.bool))

    def forward(self, x):                         # x [B, C, H, W]
        if not bool(self.inited):
            with torch.no_grad():
                sd = x.float().transpose(0, 1).reshape(x.shape[1], -1).std(1).clamp_min(1e-6)
                self.log_inv_s.copy_(torch.log(2 ** (self.b - 1) / (self.k * sd)))
                self.inited.fill_(True)
        inv_s = torch.exp(self.log_inv_s)[None, :, None, None]
        lo, hi = -(2 ** (self.b - 1)), 2 ** (self.b - 1) - 1
        return STRound.apply((x.float() * inv_s).clamp(lo, hi))

    def inv_s(self):
        return torch.exp(self.log_inv_s).float()


class _Dequant(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.log_s = nn.Parameter(torch.zeros(C))
        self.bias = nn.Parameter(torch.zeros(C))

    def forward(self, r):
        return r * torch.exp(self.log_s)[None, :, None, None] + self.bias[None, :, None, None]


class BitNodeBase(nn.Module):
    kind = None

    def export(self):
        p = {"kind": self.kind, "b": self.b, "N": self.N, "inv_s": self.q.inv_s().tolist(),
             "s_out": torch.exp(self.dq.log_s).float().tolist(), "bias": self.dq.bias.float().tolist(),
             "outputs": self.tree.program()}
        p.update(self._export_extra())
        return p


class BitSpatial(BitNodeBase):
    """Depthwise BitNode (replaces a ks x ks depthwise conv). x [B, C, H, W] -> [B, C, H, W]."""
    kind = "spatial"

    def __init__(self, C, ks=7, N=8, b=8, bin_menu=BIN_MENU, un_menu=UN_MENU, init_bin="add", init_un="id",
                 seed=0, out_scale=None):
        super().__init__()
        self.C, self.ks, self.N, self.b = C, ks, N, b
        self.q = _Quant(C, b)
        g = torch.Generator().manual_seed(seed)
        tl = torch.randn(C * N, ks * ks, generator=g) * 0.1
        for c in range(C):
            perm = torch.randperm(ks * ks, generator=g)[:N].tolist()
            center = (ks // 2) * ks + ks // 2
            if center in perm:
                perm.remove(center)
            perm = [center] + perm[:N - 1]
            for n, o in enumerate(perm):
                tl[c * N + n, o] += 3.0
        self.tlog = nn.Parameter(tl)
        self.tree = TreeProgram(C, N, b, bin_menu, un_menu, init_bin=init_bin, init_un=init_un)
        self.dq = _Dequant(C)
        if out_scale is not None:
            with torch.no_grad():
                self.dq.log_s.fill_(math.log(out_scale))

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.q(x)
        v = tap_select(q, self.tlog, C, self.ks).view(B, C, self.N, H, W)
        r = self.tree(v)
        return self.dq(r).to(x.dtype)

    def _export_extra(self):
        idx = self.tlog.argmax(-1).view(self.C, self.N).tolist()
        k = self.ks
        return {"ks": k, "taps": [[(i // k - k // 2, i % k - k // 2) for i in row] for row in idx]}


class BitAct(BitNodeBase):
    """Pointwise BitNode (replaces an activation). Works on channels-first [B, C, H, W] or channels-last [B, H, W, C]
    (channels_last=True). Initialised to exactly ReLU: relu leaves averaged by an avg tree."""
    kind = "act"

    def __init__(self, C, N=4, b=8, bin_menu=BIN_MENU, un_menu=UN_MENU, channels_last=False, init="relu"):
        super().__init__()
        self.C, self.N, self.b, self.cl = C, N, b, channels_last
        self.q = _Quant(C, b)
        self.tree = TreeProgram(C, N, b, bin_menu, un_menu,
                                init_bin="avg" if init == "relu" else None,
                                init_un="relu" if init == "relu" else None)
        self.dq = _Dequant(C)
        self._dq_init = False

    def forward(self, x):
        xc = x.permute(0, 3, 1, 2) if self.cl else x
        q = self.q(xc)
        if not self._dq_init:          # output scale = input step, so the initial node is relu(x) up to rounding
            with torch.no_grad():
                self.dq.log_s.copy_(-self.q.log_inv_s)
            self._dq_init = True
        v = q.unsqueeze(2).expand(-1, -1, self.N, -1, -1)
        r = self.tree(v)
        y = self.dq(r).to(x.dtype)
        return y.permute(0, 2, 3, 1) if self.cl else y

    def _export_extra(self):
        return {}


class BitMix(BitNodeBase):
    """Channel-mixing BitNode (replaces a 1x1 conv / Linear). x [B, Cin, H, W] -> [B, Cout, H, W]."""
    kind = "mix"

    def __init__(self, Cin, Cout, N=8, b=8, bin_menu=BIN_MENU, un_menu=UN_MENU, init_bin="add", init_un="id", seed=0):
        super().__init__()
        self.Cin, self.Cout, self.N, self.b = Cin, Cout, N, b
        self.q = _Quant(Cin, b)
        g = torch.Generator().manual_seed(seed)
        self.tlog = nn.Parameter(torch.randn(Cout * N, Cin, generator=g))
        self.tree = TreeProgram(Cout, N, b, bin_menu, un_menu, init_bin=init_bin, init_un=init_un)
        self.dq = _Dequant(Cout)

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.q(x)
        v = tap_select(q, self.tlog, 1, 1).view(B, self.Cout, self.N, H, W)
        return self.dq(self.tree(v)).to(x.dtype)

    def _export_extra(self):
        return {"Cin": self.Cin, "chan": self.tlog.argmax(-1).view(self.Cout, self.N).tolist()}
