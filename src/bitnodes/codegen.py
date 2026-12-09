"""Compile an exported BitNode program into a specialised Triton kernel.

The generated kernel contains only the selected instructions: every tap offset, instruction, mask, constant and
scale is a literal in the source (no weight loads, no menus, no logits). One program instance handles BLOCK pixels
of one frame for ALL output channels (straight-line code per channel, no divergence: threads map to pixels).

  fn = compile_spatial(prog, out_dtype=torch.bfloat16)   fn(x [B, C, H, W] contiguous) -> y [B, C, H, W]
  fn = compile_act(prog)                                  elementwise, any layout with channel stride given
  src = spatial_source(prog)                              the generated Triton source (for inspection)

Semantics are exec.execute's: fp32 quantise with the exported fp32 inv_s (multiply, clamp, rint), int32 program,
fp32 dequantise (r * s_out + bias), cast to the output dtype. Zero padding outside the frame (q = 0).
"""
import hashlib
import importlib.util
import os
import struct
import tempfile

import torch

_BIN_T = {
    "add": "({a} + {b})", "sub": "({a} - {b})", "max": "tl.maximum({a}, {b})", "min": "tl.minimum({a}, {b})",
    "avg": "(({a} + {b}) >> 1)", "absdiff": "tl.abs({a} - {b})", "xor": "({a} ^ {b})", "and": "({a} & {b})",
    "or": "({a} | {b})", "andn": "({a} & ~{b})",
}
_UN_T = {"id": "{x}", "neg": "(0 - {x})", "shr1": "({x} >> 1)", "shr2": "({x} >> 2)", "shr3": "({x} >> 3)",
         "shl1": "({x} << 1)", "abs": "tl.abs({x})", "relu": "tl.maximum({x}, 0)", "not": "(~{x})"}


def _flit(v):
    """Exact fp32 literal: the float32 value printed with enough digits to round-trip."""
    f = struct.unpack("f", struct.pack("f", float(v)))[0]
    return repr(f)


def leaf_expr(lf, src):
    op = lf["op"]
    if op == "xorc":
        e = f"({src} ^ {int(lf['mask'])})"
    elif op == "andc":
        e = f"({src} & {int(lf['mask'])})"
    else:
        e = _UN_T[op].format(x=src)
    if lf["c"]:
        e = f"({e} + {int(lf['c'])})"
    return e


def _tree_lines(spec, leaf_names, prefix, bin_t=None):
    """Emit straight-line code for one output's tree, from the root down, so pass-through instructions ("a"/"b")
    and everything below their discarded side are compiled away. Returns (lines, result_name, live_leaf_flags)."""
    bin_t = bin_t or _BIN_T
    lines, live = [], [False] * len(spec["leaves"])
    levels = spec["levels"]

    def emit(l, i):                     # node i of level l (l = -1: leaf i)
        if l < 0:
            live[i] = True
            nm = f"{prefix}u{i}"
            lines.append(f"    {nm} = {leaf_expr(spec['leaves'][i], leaf_names[i])}")
            return nm
        op = levels[l][i]
        if op == "a":
            return emit(l - 1, 2 * i)
        if op == "b":
            return emit(l - 1, 2 * i + 1)
        a = emit(l - 1, 2 * i)
        b = emit(l - 1, 2 * i + 1)
        nm = f"{prefix}l{l}_{i}"
        lines.append(f"    {nm} = {bin_t[op].format(a=a, b=b)}")
        return nm

    root = emit(len(levels) - 1, 0)
    return lines, root, live


def spatial_source(prog, name="bitspatial", out_dtype="tl.bfloat16"):
    b = prog["b"]
    lo, hi = -(2 ** (b - 1)), 2 ** (b - 1) - 1
    C = len(prog["outputs"])
    L = ["import triton", "import triton.language as tl", "from triton.language.extra import libdevice", "",
         "@triton.jit",
         f"def {name}(X, Y, H, W, BLOCK: tl.constexpr):",
         "    pid = tl.program_id(0)",
         "    bi = tl.program_id(1)",
         "    offs = pid * BLOCK + tl.arange(0, BLOCK)",
         "    HW = H * W",
         "    inb = offs < HW",
         "    yy = offs // W",
         "    xx = offs - yy * W",
         f"    xb = X + bi * ({C} * HW)",
         f"    yb = Y + bi * ({C} * HW)"]
    # boundary masks per distinct offset (shared across channels)
    offsets = sorted({tuple(t) for row in prog["taps"] for t in row})
    mname = {}
    for dy, dx in offsets:
        key = f"m_{dy + 16}_{dx + 16}"
        mname[(dy, dx)] = key
        conds = ["inb"]
        if dy < 0:
            conds.append(f"(yy >= {-dy})")
        if dy > 0:
            conds.append(f"(yy < H - {dy})")
        if dx < 0:
            conds.append(f"(xx >= {-dx})")
        if dx > 0:
            conds.append(f"(xx < W - {dx})")
        L.append(f"    {key} = {' & '.join(conds)}")
    n_instr = 0
    for c, spec in enumerate(prog["outputs"]):
        inv = _flit(prog["inv_s"][c])
        leaf_names = []
        # emit loads lazily: only live leaves (decided inside _tree_lines); emit all, DCE by Triton is fine, but we
        # avoid the loads of dead leaves explicitly by computing liveness first
        tl_lines, root, live = _tree_lines(spec, [f"q{c}_{n}" for n in range(len(spec["leaves"]))], f"c{c}_")
        used = {f"q{c}_{n}" for n in range(len(spec["leaves"])) if live[n]}
        for n, (dy, dx) in enumerate(prog["taps"][c]):
            qn = f"q{c}_{n}"
            if qn not in used:
                continue
            L.append(f"    t = tl.load(xb + {c} * HW + offs + ({dy} * W + {dx}), mask={mname[(dy, dx)]}, other=0.0)"
                     f".to(tl.float32)")
            L.append(f"    {qn} = libdevice.rint(tl.minimum(tl.maximum(t * {inv}, {float(lo)}), {float(hi)}))"
                     f".to(tl.int32)")
        L += tl_lines
        n_instr += len(tl_lines)
        so, bi_ = _flit(prog["s_out"][c]), _flit(prog["bias"][c])
        if root.startswith("q"):           # whole tree collapsed to one raw tap
            pass
        L.append(f"    tl.store(yb + {c} * HW + offs, ({root}.to(tl.float32) * {so} + {bi_}).to({out_dtype}), "
                 f"mask=inb)")
    return "\n".join(L) + "\n", n_instr


_CACHE = {}


def _load(src, name):
    h = hashlib.sha1(src.encode()).hexdigest()[:16]
    if h in _CACHE:
        return _CACHE[h]
    d = os.path.join(tempfile.gettempdir(), f"bitnodes_{os.getuid()}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{name}_{h}.py")
    with open(path, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(f"{name}_{h}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _CACHE[h] = getattr(mod, name)
    return _CACHE[h]


def compile_spatial(prog, out_dtype=torch.bfloat16, block=512):
    tdt = {torch.bfloat16: "tl.bfloat16", torch.float16: "tl.float16", torch.float32: "tl.float32"}[out_dtype]
    src, n_instr = spatial_source(prog, out_dtype=tdt)
    kern = _load(src, "bitspatial")
    C = len(prog["outputs"])

    def run(x, out=None):
        assert x.is_contiguous() and x.shape[1] == C
        B, _, H, W = x.shape
        y = out if out is not None else torch.empty((B, C, H, W), device=x.device, dtype=out_dtype)
        grid = (triton_cdiv(H * W, block), B)
        kern[grid](x, y, H, W, BLOCK=block)
        return y
    run.source, run.n_instr = src, n_instr
    return run


def triton_cdiv(a, b):
    return (a + b - 1) // b


def dwconv_source(weight, bias, name="dwconv", out_dtype="tl.bfloat16", specialize=True, shiftadd=False):
    """Control kernel with the same structure as the BitSpatial kernel: a ks x ks depthwise conv (fp32 accumulate).
    specialize=True: weights are fp32 literals (constant folding, no weight loads); False: loaded from W.
    shiftadd=True: weights are rounded to signed powers of two (or 0) and applied as exponent shifts (ldexp)."""
    C, ks = weight.shape[0], weight.shape[-1]
    r = ks // 2
    L = ["import triton", "import triton.language as tl", "from triton.language.extra import libdevice", "",
         "@triton.jit",
         f"def {name}(X, Y, Wt, Bs, H, W, BLOCK: tl.constexpr):",
         "    pid = tl.program_id(0)",
         "    bi = tl.program_id(1)",
         "    offs = pid * BLOCK + tl.arange(0, BLOCK)",
         "    HW = H * W",
         "    inb = offs < HW",
         "    yy = offs // W",
         "    xx = offs - yy * W",
         f"    xb = X + bi * ({C} * HW)",
         f"    yb = Y + bi * ({C} * HW)"]
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            conds = ["inb"]
            if dy < 0:
                conds.append(f"(yy >= {-dy})")
            if dy > 0:
                conds.append(f"(yy < H - {dy})")
            if dx < 0:
                conds.append(f"(xx >= {-dx})")
            if dx > 0:
                conds.append(f"(xx < W - {dx})")
            L.append(f"    m_{dy + 16}_{dx + 16} = {' & '.join(conds)}")
    w = weight.reshape(C, ks * ks).float().cpu()
    for c in range(C):
        L.append(f"    acc = tl.zeros([BLOCK], dtype=tl.float32)")
        for i in range(ks * ks):
            dy, dx = i // ks - r, i % ks - r
            wv = float(w[c, i])
            if specialize and wv == 0.0:
                continue
            L.append(f"    t = tl.load(xb + {c} * HW + offs + ({dy} * W + {dx}), mask=m_{dy + 16}_{dx + 16}, "
                     f"other=0.0).to(tl.float32)")
            if shiftadd:
                import math
                e = int(round(math.log2(abs(wv))))
                op = "+" if wv > 0 else "-"
                L.append(f"    acc = acc {op} t * {_flit(2.0 ** e)}")
            elif specialize:
                L.append(f"    acc += t * {_flit(wv)}")
            else:
                L.append(f"    acc += t * tl.load(Wt + {c * ks * ks + i})")
        bv = _flit(float(bias[c])) if specialize else f"tl.load(Bs + {c})"
        L.append(f"    tl.store(yb + {c} * HW + offs, (acc + {bv}).to({out_dtype}), mask=inb)")
    return "\n".join(L) + "\n"


def compile_dwconv(weight, bias, out_dtype=torch.bfloat16, specialize=True, shiftadd=False, block=512):
    tdt = {torch.bfloat16: "tl.bfloat16", torch.float16: "tl.float16", torch.float32: "tl.float32"}[out_dtype]
    if shiftadd:
        w = weight.float()
        e = torch.round(torch.log2(w.abs().clamp_min(1e-30)))
        weight = torch.where(w.abs() < 2.0 ** -12, torch.zeros_like(w), torch.sign(w) * 2.0 ** e)
    src = dwconv_source(weight, bias, out_dtype=tdt, specialize=specialize, shiftadd=shiftadd)
    kern = _load(src, "dwconv")
    C = weight.shape[0]
    wflat = weight.reshape(-1).float().contiguous()
    bflat = bias.float().contiguous()

    def run(x, out=None):
        B, _, H, W = x.shape
        y = out if out is not None else torch.empty((B, C, H, W), device=x.device, dtype=out_dtype)
        kern[(triton_cdiv(H * W, block), B)](x, y, wflat.to(x.device), bflat.to(x.device), H, W, BLOCK=block)
        return y
    run.source, run.weight = src, weight
    return run


# ------------------------------------------------------------------------------------------------------------------
# Generic (table-driven) BitSpatial kernel: one kernel per (N, ks, b) shape serves every program. A program instance
# handles BLOCK pixels of ONE channel; the channel's taps / opcodes / masks / constants / scales are scalar loads from
# a small table (uniform across the instance, so opcode dispatch is a uniform branch amortised over BLOCK pixels and
# the per-pixel work is the selected instruction only). No per-program compilation.
UN_CODES = ("id", "neg", "shr1", "shr2", "shr3", "shl1", "abs", "relu", "not", "xorc", "andc")
BIN_CODES = ("add", "sub", "max", "min", "avg", "absdiff", "xor", "and", "or", "andn", "a", "b")


def _generic_source(N, b):
    lo, hi = -(2 ** (b - 1)), 2 ** (b - 1) - 1
    L = ["import triton", "import triton.language as tl", "from triton.language.extra import libdevice", "",
         "@triton.jit",
         "def _un(x, op, m, k):",
         "    r = x",
         "    if op == 1:", "        r = 0 - x",
         "    elif op == 2:", "        r = x >> 1",
         "    elif op == 3:", "        r = x >> 2",
         "    elif op == 4:", "        r = x >> 3",
         "    elif op == 5:", "        r = x << 1",
         "    elif op == 6:", "        r = tl.abs(x)",
         "    elif op == 7:", "        r = tl.maximum(x, 0)",
         "    elif op == 8:", "        r = ~x",
         "    elif op == 9:", "        r = x ^ m",
         "    elif op == 10:", "        r = x & m",
         "    return r + k", "",
         "@triton.jit",
         "def _bin(a, c, op):",
         "    r = a + c",
         "    if op == 1:", "        r = a - c",
         "    elif op == 2:", "        r = tl.maximum(a, c)",
         "    elif op == 3:", "        r = tl.minimum(a, c)",
         "    elif op == 4:", "        r = (a + c) >> 1",
         "    elif op == 5:", "        r = tl.abs(a - c)",
         "    elif op == 6:", "        r = a ^ c",
         "    elif op == 7:", "        r = a & c",
         "    elif op == 8:", "        r = a | c",
         "    elif op == 9:", "        r = a & ~c",
         "    elif op == 10:", "        r = a",
         "    elif op == 11:", "        r = c",
         "    return r", "",
         "@triton.jit",
         "def bitspatial_generic(X, Y, TI, TF, H, W, C, BLOCK: tl.constexpr, OUT_BF16: tl.constexpr):",
         "    pid = tl.program_id(0)",
         "    c = tl.program_id(1)",
         "    bi = tl.program_id(2)",
         "    offs = pid * BLOCK + tl.arange(0, BLOCK)",
         "    HW = H * W",
         "    inb = offs < HW",
         "    yy = offs // W",
         "    xx = offs - yy * W",
         "    xb = X + (bi * C + c) * HW",
         f"    ti = TI + c * {5 * N + N - 1}",
         "    inv = tl.load(TF + c * 3)",
         "    so = tl.load(TF + c * 3 + 1)",
         "    bs = tl.load(TF + c * 3 + 2)"]
    for n in range(N):
        L += [f"    dy = tl.load(ti + {5 * n})", f"    dx = tl.load(ti + {5 * n + 1})",
              f"    m = (inb & (yy + dy >= 0) & (yy + dy < H) & (xx + dx >= 0) & (xx + dx < W))",
              f"    t = tl.load(xb + offs + dy * W + dx, mask=m, other=0.0).to(tl.float32)",
              f"    q = libdevice.rint(tl.minimum(tl.maximum(t * inv, {float(lo)}), {float(hi)})).to(tl.int32)",
              f"    v{n} = _un(q, tl.load(ti + {5 * n + 2}), tl.load(ti + {5 * n + 3}), tl.load(ti + {5 * n + 4}))"]
    names, node, lvl = [f"v{n}" for n in range(N)], 0, 0
    while len(names) > 1:
        nxt = []
        for i in range(len(names) // 2):
            nm = f"w{lvl}_{i}"
            L.append(f"    {nm} = _bin({names[2 * i]}, {names[2 * i + 1]}, tl.load(ti + {5 * N + node}))")
            nxt.append(nm)
            node += 1
        names, lvl = nxt, lvl + 1
    L += [f"    y = {names[0]}.to(tl.float32) * so + bs",
          "    if OUT_BF16:", "        y = y.to(tl.bfloat16)",
          "    tl.store(Y + (bi * C + c) * HW + offs, y, mask=inb)"]
    return "\n".join(L) + "\n"


def program_tables(prog, device):
    N = prog["N"]
    rows_i, rows_f = [], []
    for c, spec in enumerate(prog["outputs"]):
        r = []
        for n, lf in enumerate(spec["leaves"]):
            dy, dx = prog["taps"][c][n]
            r += [dy, dx, UN_CODES.index(lf["op"]), int(lf["mask"] or 0), int(lf["c"])]
        for lv in spec["levels"]:
            r += [BIN_CODES.index(op) for op in lv]
        rows_i.append(r)
        rows_f.append([prog["inv_s"][c], prog["s_out"][c], prog["bias"][c]])
    return (torch.tensor(rows_i, dtype=torch.int32, device=device).contiguous(),
            torch.tensor(rows_f, dtype=torch.float32, device=device).contiguous())


def compile_spatial_generic(prog, out_dtype=torch.bfloat16, block=512, device=None):
    """device: build the tables now (required under CUDA-graph capture, where a lazy allocation would be left
    alive in the graph pool)."""
    assert out_dtype in (torch.bfloat16, torch.float32)
    N = prog["N"]
    kern = _load(_generic_source(N, prog["b"]), "bitspatial_generic")
    C = len(prog["outputs"])
    tabs = {}
    if device is not None:
        tabs[torch.device(device)] = program_tables(prog, torch.device(device))

    def run(x, out=None):
        if x.device not in tabs:
            tabs[x.device] = program_tables(prog, x.device)
        ti, tf = tabs[x.device]
        B, _, H, W = x.shape
        y = out if out is not None else torch.empty((B, C, H, W), device=x.device, dtype=out_dtype)
        kern[(triton_cdiv(H * W, block), C, B)](x, y, ti, tf, H, W, C, BLOCK=block,
                                                OUT_BF16=out_dtype == torch.bfloat16)
        return y
    run.source = _generic_source(N, prog["b"])
    return run
