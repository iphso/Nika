# nika-bitnodes: hardware-native learned operators (BitNodes) for NIKA

Question (user, 2026-12-08): can learned programs over cheap hardware instructions (shifts, masks, XOR/AND/OR,
integer add/min/max/select, spatial gathers, popcount...) act as differentiable architectural primitives in NIKA,
and move its quality-size-latency Pareto frontier? Primary objective: **reconstruction quality per unit of actual
decoding time**, measured with compiled execution on the target GPU, never assumed from op counts.

Decisions (user, 2026-12-08): decode time is measured on CUDA first (cluster RTX PRO 6000, the camera-ready hardware),
WebGPU/Kuma later for winners. cluster via the shared agent socket. Local GPU1 (RTX 5000 Ada) for short microbenchmarks
and smoke tests only (minutes, <= ~6 GB); local runs go through ./dk.sh (nika-well image: torch 2.7.1, triton 3.3.1,
identical to the cluster env; the host python cannot build Triton kernels).

Code: this repo (src/bitnodes = the library; numbered scripts = experiments). NIKA itself is imported read-only:
Nika-cores/src (model) and nika-well/src (fit.py trainer); nothing in those repos is modified. bitrun.py wraps
fit.main() and swaps modules after build_model.

## Reference model R0 (nika-well §54 arms, minus the loss)
xs2 config, "kf" scale type with 4 segments (4 NikaBlocks, each with its own BasicUpres decoder), one shared
post-readout refiner (width 64, 1 ConvNeXt block, bf16, compiled), 5.775M params, UVG 1080p x 600 frames.
Per frame, everything after the latent heads runs at 270 x 480 (k = 4) and ends in PixelShuffle(4):
  heads (real Tucker + grid + spectral Tucker/irfft2, at t-1, t, t+1) -> GroupNorm -> 2 ConvOperators
  (1x1, GELU, dw3x3, FiLM(t), dw3x3, GELU, 1x1) -> BasicUpres (1x1 12->48, ConvNeXt48: dw7x7, LN, 48->192 GELU ->48,
  1x1 48->48, PS4) -> refiner (unshuffle 48 -> 1x1 ->64, ConvNeXt64: dw7x7, LN, 64->256 GELU ->64, 1x1 ->48, PS4, +y)

## BitNode library v0 (src/bitnodes)
- A BitNode quantises its input to signed b-bit words (per-channel learned scale; q = rint(clamp(x * inv_s))), runs
  a learned integer program per output channel, and dequantises (r * s_out + bias, per channel).
- Program = TreeProgram: N leaves (gathered values) -> one learned unary instruction each (id, neg, shr1-3, shl1,
  abs, relu, not, xor-mask, and-mask) + a learned integer constant -> binary tree of N-1 learned binary instructions
  (add, sub, max, min, avg, absdiff, xor, and, or, andn, pass-a, pass-b). Leaves define the node: BitSpatial
  (per-channel learned tap offsets in a ks x ks window: depthwise replacement), BitAct (the input itself:
  pointwise), BitMix (learned input channels: channel mixing).
- Training: every choice is a categorical; the FORWARD is always hard (argmax), so training computes exactly what
  the compiled operator computes. Backward: straight-through softmax for the logits (candidate outputs recomputed
  in backward, O(1) memory in the menu size), the selected instruction's surrogate gradient for the operands
  (option: softmax mixture). Surrogates: exact (sub)gradients for piecewise-linear instructions; for bitwise
  instructions the bit-regression surrogate (BRS): d(x op y)/dx = slope of the least-squares line of x -> x op y
  over uniform B-bit x (AND: rho(y), OR: 1 - rho(y), XOR: 1 - 2 rho(y), rho(y) = sum_j 3 4^j/(4^B-1) bit_j(y)).
  Masks are learned per bit through the multilinear partial; integer constants by STE rounding.
- Compilation: node.export() -> JSON program (taps, instructions, masks, constants, fp32 scales; no training
  machinery). exec.execute() = int32 reference executor. codegen.compile_spatial() = a Triton kernel with every
  offset / instruction / constant / scale as a literal, dead code (pass-through subtrees) eliminated, one program
  instance per BLOCK pixels x all channels, quantisation fused on load, dequantisation fused on store, zero
  padding at frame edges.
- Tests (test_bitnodes.py, test_codegen.py): train-forward == exec == compiled kernel, bit-exact on the integer
  root for random programs exercising every instruction and frame-boundary taps (5 shapes incl. 48 ch x 7x7 x N8);
  compiled fp32 output == exec exactly; BRS == exact regression slope (B = 8, all bitwise ops); all grads finite.

## §1 Cost anatomy of R0 decode (2026-12-08, job 2100430, RTX PRO 6000; src/prof01.py; random weights)
Whole decode of one segment block, ms per 1080p frame:
   mode                                       bs1    bs8
   camera-ready (eager fp32/TF32, refiner bf16 compiled)   2.66   2.73
   eager bf16 autocast                        2.76   2.40
   torch.compile, bf16                        1.48   1.49
   torch.compile max-autotune, bf16           0.83   1.27
(the spectral head stays fp32: no bf16 complex.) The strongest conventional baseline is ~0.83 ms/frame, 3.2x the
camera-ready protocol: every BitNode claim is measured against compiled baselines, not eager.
Components, compiled bf16 in isolation (ms/frame bs1 / bs8; effective GB/s on unfused bytes at bs8):
   heads (3 times/frame)       0.53 / 0.11        launch-bound at bs1
   GroupNorm + 2 operators     0.38 / 0.45  27 GB/s   (contains 4 dw3x3 + 4 GELU + 6 1x1 at 48 ch)
   decoder (BasicUpres)        0.31 / 0.42
     proj_in 1x1               0.06 / 0.03
     dw7x7 (48 ch)             0.14 / 0.20  125 GB/s
     LN + MLP 48-192-48        0.15 / 0.19  733 GB/s
     proj_out + PS             0.08 / 0.06
   refiner                     0.37 / 0.61
     dw7x7 (64 ch)             0.16 / 0.27  123 GB/s
     LN + MLP 64-256-64        0.17 / 0.25  743 GB/s
   GELU alone (192 ch)         0.15 / 0.14  712 GB/s
Eager bf16 bs8 kernel table: depthwise convs are the top kernel class (0.36 ms dw7x7 + 0.23 ms dw3x3 of 2.4 ms),
then LayerNorm 0.28, elementwise 0.27, GELU 0.23; the tensor-core GEMMs total ~0.37 ms.
Read:
 1. The depthwise convolutions, not the GEMMs, dominate: dw7x7 alone is ~0.47 ms/frame of ~1.5 compiled at bs8,
    and they run at 120-200 GB/s (memory floor would be ~25-33 MB per frame each, ~20 us). Inductor calls cuDNN
    for them; bf16 depthwise in cuDNN is far from the memory roofline.
 2. The MLPs are already bandwidth-efficient (730-1060 GB/s), so a pointwise BitNode replacing GELU cannot buy
    much time unless it removes the 192/256-channel hidden tensor (fusion), not by being cheaper ALU work.
 3. Therefore the first BitNode target is the depthwise operator (BitSpatial), and the honest control is a
    well-written conventional depthwise kernel, not cuDNN (§2).

## §2 Spatial-operator kernels on decoder shapes (2026-12-08; jobs 2100597 ub02b, 2100651 ub02c, 2100508 ub02 cancelled)
bf16 [B, C, 270, 480] in and out, RTX PRO 6000, best BLOCK of 256/512/1024, us per frame:
                                   C48 bs1  C48 bs8  C64 bs1  C64 bs8
   copy (memory floor)                 8.7     16.4     10.2     22.9    (bs1 fits the 128 MB L2)
   cuDNN dw7x7 (what inductor calls) 170.9    163.4    213.2    216.5
   cuDNN dw3x3                        63.1       -        -        -
   Triton dw7x7, generic             66.9     51.8     80.6     67.7    one channel / program, weights = scalar loads
   Triton dw3x3, generic             24.1     19.2     25.3     24.5
   BitSpatial generic N1             20.3     17.1     19.6     24.0
   BitSpatial generic N2             20.4     17.3     23.6     23.8
   BitSpatial generic N4             27.1     18.0     29.6     23.9
   BitSpatial generic N8 (add/rand)  40/44    27/30    48/52    35/40   rand = all instructions incl. masks/bitwise
   BitSpatial generic N16            78/91    61/74    97/110   81/98
Generic kernel = one Triton kernel per (N, b) serving every program: taps / opcodes / masks / constants / scales are
uniform scalar loads from a per-channel table, opcode dispatch is a uniform branch amortised over BLOCK pixels.
Bit-exact vs the int32 executor and the training forward on the RTX PRO 6000 (test_codegen, job 2100596, 5 shapes).
The fully specialised variant (every literal in the source, all channels in one program) is also bit-exact, but
Triton/LLVM compile time explodes with straight-line size (the 48-ch dw7x7 control = 2352 literal loads did not
finish compiling 3 block sizes in > 13 min; the "all channels per program" structure was also slower: tri_dw7_load
93.8 us at bs1). Per-program specialisation buys nothing measurable over the uniform-table kernel here, so the
generic kernel is the deployment path.
Read:
 1. Leaving cuDNN is worth 3x by itself (dw7x7 163 -> 52 us): a systems win any operator gets. BitNodes must be
    compared against the Triton conventional kernel, not cuDNN.
 2. Versus that kernel: BitSpatial N8 is 1.7-1.9x faster than dw7x7 and ~1.5x slower than dw3x3; N <= 4 sits at
    the memory floor like dw3x3. The instruction mix costs <= 15% (rand vs add) - loads dominate, not ALU.
 3. So BitSpatial can only move the frontier if N8 programs reach dw7x7 quality (a 1.8x faster 7x7-reach operator)
    or N4 programs beat dw3x3 at equal speed. §3 measures exactly that (dw3 is one of its arms).
 4. Per frame, the two dw7x7 sites in R0 cost ~0.38 ms (cuDNN, bs8); with Triton dw7x7 ~0.12; BitSpatial N8 ~0.065.

## §3 plan (2026-12-08): isolated replacement of the 7x7 depthwise convs (src/explore03.py, job 2100643, 18 runs)
Both dw7x7 sites (every segment decoder's ConvNeXt + the shared refiner's) replaced together. Ready + Jockey,
seed 1, 80 epochs (epoch-matched; BitNode training is ~9x slower per epoch in this unfused PyTorch implementation:
smoke 2100560 70 s/epoch vs ~8), logmse, refiner compile off in every arm. Arms:
   c0 control | b8f BitSpatial N8 full menu | b8a N8 arithmetic only (no bitwise) | b8s N8 shift-add only |
   b8t N8 tropical (max/min, id/neg leaves) | b4f N4 full | st8 float sparse taps N8 (same tap selection,
   float weights, no quantisation) | q8 dw7x7 with 8-bit fake-quantised input | dw3 float dw3x3
Pre-registered reading (PSNR, both videos):
  QUALITY-NEUTRAL   b8f - c0 >= -0.10 dB on both videos  -> BitSpatial N8 is a 1.8x-faster dw7x7 replacement
  BEATS-DW3         b4f - dw3 >= +0.05 on both (equal kernel cost)
  BITWISE-HELPS     b8f - b8a >= +0.05 on both            (else the bitwise instructions add nothing)
  OPS-HELP          b8f - st8 >= -0.05                    (integer instructions vs float weighted sparse taps)
Smoke (2100560, 2 epochs): runs, exact equivalence on the trained model's real inputs (5 nodes, max diff 0.0).

## §3 RESULT, interim (2026-12-09; 7 of 9 arms; b8f/b8t re-running as job 2102960)
b8f crashed on both videos at epoch ~17: OOM in the xorc/andc mask gradient, which materialised a
[B,O,N,H,W,b] bit tensor at decoder resolution (fixed: bitwise reduction, same numbers to fp32 rounding).
b8t crashed at construction: the tropical menu has no `add` for the default init (fixed: init from bm[0]).
Crashed runs kept as <arm>_crash1.

PSNR (dB), 80 epochs, delta to c0:
| arm | ready | Δ | jockey | Δ |
|---|---|---|---|---|
| c0  dw7 float           | 27.785 |  0     | 32.758 |  0     |
| dw3 float               | 27.765 | -0.019 | 32.442 | -0.316 |
| q8  dw7, 8-bit input    | 27.567 | -0.217 | 32.398 | -0.359 |
| st8 float sparse taps   | 27.675 | -0.110 | 32.620 | -0.137 |
| b8a BitSpatial arith    | 27.155 | -0.629 | 31.961 | -0.797 |
| b8s BitSpatial shiftadd | 27.188 | -0.596 | 32.105 | -0.652 |
| b4f BitSpatial N4 full  | 27.100 | -0.685 | 31.972 | -0.786 |

Bars:
- BEATS-DW3 FAILS: b4f - dw3 = -0.666 / -0.470.
- QUALITY-NEUTRAL: pending b8f, but it would need about +0.55 / +0.70 over b8a.
- BITWISE-HELPS and OPS-HELP: pending b8f.
  - Proxy: b4f (full menu, N4) is no better than b8a (arith, N8).
  - Proxy: st8 - b8a = +0.52 / +0.66. Float-weighted sparse taps beat every integer program by about 0.5 dB.

What the programs learned (export of the jockey/ready runs):
- Leaves stay at init: `id` covers about 90–95% of slots, then `neg`/`not` 2–5% and shr/shl 1–2%. Constants are nonzero in fewer than 1% of slots.
- Binary ops: `add` covers 75–100%; `a`/`b` pass-through (which shrinks the effective tap count) 10–25%. Bitwise ops (xor/and/andn/or) appear in about 2% of N4-full slots and 0% elsewhere.
- Taps: all 49 offsets used, centre most often. The trained operator is essentially "sum of ≤8 learned taps with ±1 (rarely ±1/8) weights", a learned-support box filter.
- Convergence: the gap to c0 is already about 0.4 dB at epoch 16 and widens to 0.65–0.8 by epoch 80, so it is not slower convergence.
- Reading: the instruction search barely moves off its init, and what it settles on is too weak a weighting scheme. The tap search, shared with st8, works.

Systems reading so far (§2 + st8):
- On this GPU the decoder dw convs are memory/latency bound. Kernel cost is set by the number of taps read (N8 ≈ 27 µs vs dw7 52 µs vs dw3 19 µs per 48-ch frame); the instruction mix is ≤15%.
- So integer / multiplication-free arithmetic buys nothing in time here, and the hardware lottery does not favour it. Learned sparse connectivity (st8) is the part that both trains well and would be fast.
- bench04 now compiles st8 too (generic sparse-tap table kernel) to test exactly that.
- b8t (tropical max/min, re-run 2102960): 26.660 / 31.235 → Δ -1.125 / -1.523. Worst arm.

## §4 Deployed decode: quality and time (2026-12-09; jobs 2103066, 2103796; src/bench04.py; ready b8a / st8 / c0)
Whole segment block compiled with torch.compile(max-autotune, dynamic=False). BitSpatial runs as the generic table
kernel and SparseTap as its table kernel (both opaque custom ops, tables built eagerly so CUDA-graph capture is clean).
Two precisions:
- `train`: no outer autocast, so the decoder is fp32 and the refiner bf16 as trained.
- `bf16`: the whole block under bf16 autocast.

| arm | train-path PSNR | deploy_train PSNR | ms/f bs8 | deploy_bf16 PSNR | ms/f bs8 |
|---|---|---|---|---|---|
| c0  | 27.785 | (≈ train) | 1.251 | 27.027 | 0.749 |
| st8 | 27.675 | 27.665    | 1.277 | 27.128 | 0.788 |
| b8a | 27.155 | 27.131    | 1.286 | 26.545 | 0.802 |

bs1 is about 2.6–3.0 ms/frame in every arm (launch/latency bound) and does not separate the arms.

**Deploy == train.** The compiled BitNode programs reproduce the training forward. The small train-vs-deploy_train differences come from the float parts being compiled.

**bf16 costs 0.55–0.76 dB in every arm, including c0.** This is a NIKA-wide precision issue, not a BitNode one, and is why the camera-ready decode is fp32. A mixed-precision decode that recovers it is a separate lever worth more than any dw replacement here.

**Correction to §2.** The profile shows inductor runs the dw convs as cuDNN channels_last (NHWC) kernels: both dw7 calls cost 51 µs/frame bf16 together. §2 compared BitSpatial against the NCHW cuDNN kernel (163 µs), which the compiled model never uses. The "1.8x faster than a good dw7" reading of §2 is withdrawn.
- The opaque custom op also forces NCHW copies on each side: the `triton_poi_fused_run_*` kernels, 22–35 µs/frame each.
- Together these explain why b8a and st8 are slower end to end than c0.

Where the 0.75 ms/frame (bf16, bs8) goes: 1x1 / MLP matmul templates with fused GELU, the operator dw3x3s (4 calls, 65 µs), LN, adds and GELUs. The two dw7 sites are about 7%.

## §5 Headroom at the dw sites in the real layout (2026-12-09; job 2104218; src/ubench05.py; NHWC bf16 270x480)
µs/frame:

| | C48 bs1 | C48 bs8 | C64 bs1 | C64 bs8 |
|---|---|---|---|---|
| copy (floor)            |   9.3 |  16.3 |  10.6 |  23.0 |
| cuDNN dw7 (channels_last) | 111.5 |  37.8 | 135.1 |  55.6 |
| cuDNN dw3 (channels_last) |  31.4 |  32.0 |  37.9 |  47.6 |
| Triton NHWC dw7 (naive)   | 243.8 | 209.3 | 618.9 | 571.8 |
| Triton NHWC sparse taps N1 |  44.8 |  29.9 |  74.4 |  56.4 |
| Triton NHWC sparse taps N4 |  78.5 |  58.4 | 161.3 | 142.1 |
| Triton NHWC sparse taps N8 | 148.3 | 139.2 | 202.1 | 175.4 |

My NHWC Triton kernels are naive: per-lane gathers, with no SMEM halo tile. They are not competitive even at N1, so they are no evidence against sparse taps.

The ceiling is the copy row. At bs8, cuDNN dw7 is only 2.3x (C48) to 2.4x (C64) the cost of reading x and writing y once, and dw3 costs about the same as dw7. Any replacement operator, bit-level or not, must still read x and write y. So the most it can save is (37.8 - 16.3) + (55.6 - 23.0) ≈ 54 µs/frame, about 7% of the bf16 decode, and only with a kernel at the copy floor.
- st8 costs 0.11–0.14 dB for that at best.
- BitSpatial costs 0.6–0.8 dB.

**Conclusion for the depthwise site on CUDA.** Replacing an isolated operator cannot move the quality / time Pareto frontier. The operator is already within about 2.4x of the memory floor, and the arithmetic, whether float, integer or bitwise, is not the cost. This is the hardware-lottery result, but in the opposite direction from the hypothesis: on this GPU the hardware already favours the dw conv's dense FMA arithmetic, and only memory traffic is left to save.

Where time could actually be saved:
- intermediate-tensor traffic between ops (the 4x-wide MLP hidden, LN, residual)
- fusing whole blocks (dw7 + LN + MLP + residual in one kernel)
- precision (the bf16 vs fp32 gap)

## §3 RESULT, final (2026-12-09)
- jockey/b8f finished at 31.837 dB: Δc0 -0.920, Δb8a -0.124, Δst8 -0.783.
- ready/b8f timed out at epoch 72 of 80 (4 h limit). It slowed to about 4 min/epoch as more xorc/andc slots were selected, because the per-bit mask gradient loop is unfused. Scored at the matched epoch 72:

| epoch 72 PSNR | c0 | st8 | b8s | b8a | b4f | b8f |
|---|---|---|---|---|---|---|
| ready  | 27.671 | 27.566 | 27.107 | 27.023 | 27.008 | 26.919 |
| jockey | 32.607 | 32.394 | 31.902 | 31.909 | 31.773 | 31.670 |

Pre-registered bars, all FAIL on both videos:
- QUALITY-NEUTRAL: b8f - c0 = -0.75 / -0.94 at epoch 72; jockey final -0.92.
- BEATS-DW3: b4f - dw3 = -0.67 / -0.47.
- BITWISE-HELPS: b8f - b8a = -0.10 / -0.24 at epoch 72; jockey final -0.12. The bitwise instructions make it worse.
- OPS-HELP: b8f - st8 = -0.65 / -0.72 at epoch 72; jockey final -0.78.

b8f programs (jockey):
- Leaves: id 89%, neg/not 9%, xorc 1.7%, andc 0.3%.
- Binary ops: add 79%, a/b pass-through 17%, xor/and/or/andn 3%.
- Bitwise instructions get selected but they hurt. The ordering is: shift-add ≥ arith ≥ full ≫ tropical.

Verdict: as a replacement for the depthwise spatial operator, the learned-instruction BitNode is a negative result on both axes.
- Quality: it costs 0.6–0.9 dB; float sparse taps with the same learned support cost only about 0.12 dB.
- Time: §4 and §5 show there is no time to win at this site on CUDA.

## §6 Whole-block fusion of the ConvNeXt block (2026-12-09; jobs 2111496, 2112086/7; src/fused.py, ubench06.py, bench04.py)
§5 showed the time is in the traffic between operators, not in any single operator. So `fused.py` runs the whole
nika.ConvNeXtBlock as one Triton kernel, NHWC:
- one program per TH x TW pixel tile, all C channels
- dw7 as 49 shifted tile loads
- LayerNorm in registers
- MLP with the 4C hidden layer processed 64 channels at a time on tensor cores, never written to memory
- residual from the centre tap, one store

dw, LN, GELU and residual are always fp32 in registers. Knobs: I/O dtype (fp32/bf16) and dot operands (bf16 or tf32).
It is deployed as an opaque custom op `nikafuse::convnext`, with the conv weights made channels_last.

**Microbenchmark** (ubench06, 270x480, µs/frame at bs8, best tile of a 24-config sweep):

| | copy fp32 / bf16 | compiled fp32 (tf32) | compiled bf16 | fused fp32 I/O, tf32 | fused fp32 I/O, bf16 dot | fused bf16 I/O, bf16 dot |
|---|---|---|---|---|---|---|
| C48 | 34 / 17 | 327 | 217 | 134 | 127 | 103 |
| C64 | 45 / 23 | 436 | 205 | 157 | 152 | 120 |

- The fused block is 2.1-2.8x faster than inductor's max-autotune at the same precision.
- With fp32 I/O it has exactly the compiled fp32 block's error and still beats the compiled bf16 block.
- With a bf16 dot it is ~2x that error, still small: rel. err 0.02 vs 0.009, while bf16 I/O is 0.3, dominated by rounding x itself.
- It is still 3-5x above the copy floor, so there is tuning headroom.

**End-to-end decode** (c0, whole segment block compiled max-autotune, ms/frame):

| ready / jockey | PSNR train prec | bs8 | bs1 | PSNR bf16 | bs8 | bs1 |
|---|---|---|---|---|---|---|
| stock (deploy_cl)       | 27.777 / 32.763 | 1.251 | 2.86 | 27.027 / 30.940 | 0.751 | 2.92 |
| fused, bf16 dot         | 27.778 / 32.764 | **1.111** | 2.30 | 27.028 / 30.941 | **0.634** | 2.25 |
| fused, tf32 dot         | 27.779 / 32.761 | 1.293 | 2.49 | 27.031 / 30.940 | 0.837 | 2.47 |

- **Quality unchanged.** The bf16-dot fused block changes PSNR by at most 0.001 dB in both precisions and on both videos.
- **Time:**
  - -11% at bs8 in train precision.
  - -16% at bs8 in bf16.
  - -20 to -23% at bs1 (fewer launches).
  - This is the first change in this project that moves the decode-time axis without costing quality.
- The tf32 dot is slower in place than in the microbenchmark (435 µs/frame for the two calls). Use the bf16 dot: it has the same PSNR here.
- Stock vs deploy_cl (channels_last conv weights) is identical: 1.256 vs 1.251, 0.752 vs 0.751.
- jockey loses 1.82 dB under bf16 (32.763 -> 30.940), much more than ready's 0.75. So fp32-quality decode matters more there.

Remaining time in the fused train-precision profile (µs/frame, bs8):
- the 2 fused blocks: 256
- layout copies feeding the op: an ATen copy (40) and `triton_poi_fused_convnext` (35)
- **the ConvOperator stack**: cuDNN fp32 dw3x3 138 (4 calls), plus its 1x1/GELU/FiLM kernels at ~100+67+66+51+35+28+25. That is about 500 µs, now the largest item.

## §7 Fused ConvOperators + layout fix: train-precision decode at bf16-stock speed (2026-12-09; jobs 2112399/400; fused.py SplitOperator / DwMlp)
**ConvOperator** (xs2: 18 -> 48 -> 9 channels; 1x1, GELU, dw3, GELU, 1x1, FiLM, dw3, GELU, 1x1; 2 per segment) was ~500 µs/frame in train precision.

**Attempt 1: one persistent kernel.** The 2-px halo of the chained dw3s was exchanged through a per-program scratch tile in L1/L2. It was correct (rel. err 0.004) but 10x slower than compiled. The compiler held it to 48-64 registers per thread, with 1-3K spills. Abandoned.

**Attempt 2: SplitOperator.**
- The leading 1x1+GELU is left to inductor.
- Then two `DwMlp` kernels: dw3 -> GELU -> 1x1 [-> FiLM]. Each starts with its depthwise conv reading global memory (the §6 pattern).
- The first version also spilled. Cause: with nothing between the dw accumulator and `tl.dot`, Triton propagates the dot-operand layout back into the 9 tap loads.
- Fix: `acc += 0 * tl.sum(acc, 1)[:, None]` anchors acc in a blocked layout, giving 0 spills. Not needed in the ConvNeXt kernel, whose LayerNorm reduction already anchors it.
- Local GPU1 microbenchmark (bs8, µs/frame per operator):
  - fp32: compiled 545 vs split 236
  - bf16: compiled 349 vs split 152
  - errors 0.004 / 0.011 vs compiled 0.0015 / 0.012

**Layout copies.** A `flexible_layout` tag on the ops removed nothing. `torch.library.custom_op` in torch 2.7 has no tags argument, so the ops are now defined via `torch.library.Library`.

What worked: calling `x.contiguous(channels_last)` inside the graph, before the op. Inductor folds it into the producer, and the ~75 µs/frame of copy kernels disappear (fused_bf16 train: 1.111 -> 1.043).

**End-to-end** (c0, compiled max-autotune, ms/frame):

| | ready PSNR | jockey PSNR | bs8 | bs1 |
|---|---|---|---|---|
| stock, train precision              | 27.7774 | 32.7626 | 1.254 | 2.97 |
| stock, bf16                         | 27.0267 | 30.9401 | 0.750 | 2.97 |
| fused blocks, train prec            | 27.7779 | 32.7644 | 1.043 | 2.37 |
| fused blocks, bf16                  | 27.0275 | 30.9406 | 0.600 | 2.30 |
| **fused blocks + operators, train prec** | **27.7780** | **32.7645** | **0.785** | **2.11** |
| fused blocks + operators, bf16      | 27.0298 | 30.9363 | 0.545 | 2.23 |

- **Train precision with all fusions: -37% at bs8, -29% at bs1, PSNR unchanged (+0.001 / +0.002).**
- It runs within 5% of the stock bf16 decode (0.785 vs 0.750) while keeping the +0.75 dB (ready) and +1.82 dB (jockey) that bf16 loses.
- On the quality-time plane the stock bf16 point is now nearly dominated.
- In bf16 the fusions give -27%. bf16 remains a bad trade on quality.

Remaining profile, fusedall train, bs8 (µs/frame), about 785 total:
- 2 ConvNeXt kernels: 257, of which C48 fp32-I/O ~135 and C64 bf16 ~120. Still 3-5x above the copy floor.
- 4 DwMlp kernels: 129
- 1x1+GELU operator heads: 51
- refiner pixel (un)shuffle / add: 43 + 25 + 19
- group norm 21 + 9, cats 15 + 13, small kernels

Next levers, in order:
1. Tune the ConvNeXt kernel toward its floor: tiles on sm_120, SMEM halo, bf16 intermediate for the C48 decoder block.
2. Fuse project_in/out and the refiner's unshuffle/1x1/shuffle/add into the block kernels' prologue and epilogue.
3. WebGPU port (the same block-fusion structure applies).

Status of the brief: the BitNode replacement at the dw site is a negative result (§3–§5). The decode-time frontier moves through whole-block fusion with an unchanged architecture, which is a systems result and not a new learned primitive.

## §8 plan (2026-12-10): spend the freed decode time on a bigger decoder, and train longer (src/explore08.py)
User (2026-12-10): "add more kernels ... train longer ... make the decoder bigger and more powerful now that we have
the space for it ... 8bit optimized versions ... tune and expand". Fusion (§6-§7) freed ~0.47 ms/frame of the stock
train-precision budget (1.254 ms/f, bs8, RTX PRO 6000).
Arms, every one parameter-matched to R0 (bitrate-neutral; Tucker ranks trimmed, real:complex ratio kept, +-1%):
| arm | change | params | ranks real / complex |
|---|---|---|---|
| c0  | R0 | 5.7747M | 50 / 40 |
| h96 | segment-decoder width 48 -> 96 | 5.8090M (+0.60%) | 49 / 39 |
| o96 | ConvOperator hidden 48 -> 96 | 5.8037M (+0.50%) | 49 / 39 |
| r2  | refiner 2 ConvNeXt64 blocks | 5.8111M (+0.63%) | 50 / 40 |
| big | h96 + o96 + r2 | 5.7770M (+0.04%) | 48 / 37 |
The decoder is cheap in params: doubling its width costs one Tucker rank. 240 epochs (seeds 1, 2; c0 at 80 epochs
= 10.3 min) for every arm, 480 epochs (seed 1) for c0 and big; logmse, lr 0.01, Ready + Jockey. 24 runs.
Reading: PSNR delta vs c0 at equal epochs (paired by seed), then decode time of each trained arm through the §9 fused
deploy; an arm is worth it if it beats c0 at equal epochs and its fused decode is <= the stock c0 decode time.
STATUS: not launched. The cluster python env (/scratch/.../nika_well/env) was emptied on 2026-12-09 19:22 (bin/ and
most of site-packages gone; other venvs on /scratch too); smoke 2122162 failed with exit 127. Needs a new env.

## §9 The upsampler + refiner in 2 kernels (2026-12-10; local GPU1 RTX 5000 Ada; src/fused2.py, diag09.py, ubench09*.py)
Exact rewrite of RefinedUpres(where="out"): y = PS_k(z), src = PU_k(y) = z, out = y + PS_k(R(z)) = PS_k(z + R(z)).
So nothing at full resolution exists until the final store, and the refiner's unshuffle / shuffle / add (~87 us/f
of the §7 profile) disappear. Kernels per segment:
  dec  ConvNeXt_C (dw7, LN, MLP, residual) -> project_out (C -> 48; stores z) -> refiner inp (48 -> 64; stores a, bf16)
  [mid plain fused ConvNeXt64 for refiners with > 1 block]
  fin  ConvNeXt64 -> refiner out (64 -> 48) + z -> stored straight into the pixel-shuffled fp32 frame
project_in stays with inductor (folding it into dec would recompute it for all 49 taps).
Tiles: the §6 ConvNeXt tiles spill 500-1200 registers once the epilogue is added (8x16 x 8 warps: 1563 us/f vs
275 us/f at 4x16 x 4 warps). Spill-free defaults: dec fp32 io 4x16/4w, bf16 io 4x8/4w, fin 4x8/4w; at decoder
width 96 (padded to 128 channels) dec 1x32/8w (fp32) and 2x16/8w (bf16).
Upres + refiner alone, compiled, random weights, B=4, us/frame (Ada; relative numbers only):
| arm | prec | stock | fused | err (max abs / std) |
|---|---|---|---|---|
| R0  | train | 1909 | 653  | 0.023 |
| R0  | bf16  | 1259 | 515  | 0.046 |
| h96 | train | 2727 | 1056 | 0.023 |
| h96 | bf16  | 1763 | 960  | 0.046 |
| r2  | train | 2460 | 947  | 0.025 |
| r2  | bf16  | 1800 | 847  | 0.048 |
The fused width-96 decoder + refiner (1056) is cheaper than the stock width-48 one (1909): the §8 arms fit.

## §10 Where the bf16 loss lives, and 8-bit (2026-12-10; local; src/prec10.py, e2e10.py; trained explore03 c0)
Eager, every 5th frame (120), PSNR delta vs the as-trained precision. bf16 autocast per site:
| site in bf16 | ready | jockey |
|---|---|---|
| whole block | -0.767 | -1.816 |
| heads / GroupNorm / segment decoder | 0.000 | |
| ConvOperators | -0.766 | |
|   their input 1x1 only (18 -> 48 over cat[latent_t, latent_t+-1]) | **-0.760** | |
|   their dw3s / inner 1x1 / output 1x1 / time path | 0.000 | |
| any site's OUTPUT rounded to bf16 (storage) | 0.000 | |
| **whole block bf16 except the operators' input 1x1 (fp32)** | **+0.0004** | **-0.0017** |
The entire bf16 penalty of NIKA comes from one 18->48 1x1 per operator (presumably a near-cancelling difference of
adjacent-time latents). The camera-ready fp32 decode was paying for one tiny layer.
Fake-quantised dots (activations per pixel, weights per output channel; operators' input 1x1 excluded = "xin"):
| dots quantised | int8 ready | int8 jockey | fp8 e4m3 ready | fp8 jockey |
|---|---|---|---|---|
| segment decoder (ConvNeXt MLP + project_in/out) | -0.004 | -0.001 | -0.058 | -0.053 |
| operators (xin) | -0.006 | +0.003 | -0.017 | |
| refiner | -0.060 | -0.086 | -0.596 | |
| operators incl. input 1x1 | -4.10 | | -4.55 | |
int8 beats fp8 everywhere. Decoder + operator dots can be int8 for free; the refiner (a residual correction) cannot.
End to end, compiled max-autotune, ready c0 (local Ada; time is relative, ms/frame):
| deploy | PSNR | bs8 | bs1 |
|---|---|---|---|
| stock train                          | 27.7626 | 3.442 | 5.83 |
| stock bf16                           | 27.0028 | 2.201 | 4.81 |
| §7 fused, train                      | 27.7632 | 2.112 | 3.05 |
| §9 fused upres + operators, train    | 27.7637 | 1.723 | 2.63 |
| §9 fused, bf16                       | 27.0057 | 1.154 | 2.47 |
| **§10 fused, bf16 + fp32 op input**  | **27.7640** | **1.223** | **2.50** |
§10 decodes 2.8x faster than stock at train-precision quality, and 1.8x faster than the stock bf16 decode while
0.76 dB better. Needs confirming on the RTX PRO 6000 (cluster env down, §8).
Next: int8 dot variants of the dec / DwMlp kernels (free in quality; most useful for the wider §8 decoders, where
the MLP dots dominate); the §8 training runs once cluster has a python env.

## §8 results (2026-12-10; cluster array 2123115, RTX PRO 6000; runs/explore08, mirrored to /work/GROUP/nika_bitnodes/results)
Env: the scratch nika_well env was wiped (maintenance); new env /work/GROUP/nika_bitnodes/env (miniforge module,
torch 2.7.1+cu128, triton 3.3.1). All 24 runs completed. PSNR (dB), 240 epochs = mean of seeds 1, 2 (c0 seed spread 0.13 ready):

| arm | train s/epoch | ready e240 | jockey e240 | ready e480 | jockey e480 |
|---|---|---|---|---|---|
| c0 (R0) | 7.26 | 29.26 | 34.62 | 29.86 | 35.42 |
| h96 | 8.62 (+19%) | 29.65 | 34.73 | | |
| o96 | 8.97 (+24%) | 29.45 | 34.77 | | |
| r2 | 8.40 (+16%) | 29.47 | 34.88 | | |
| big | 11.53 (+59%) | 29.84 | 35.02 | 30.53 | 35.76 |

**Epoch-matched is the wrong axis**: the bigger arms train slower. Time-matched against c0 interpolated log-linearly
in training minutes (c0: +0.60 dB/doubling ready, +0.79 jockey; only two c0 points, so rough):

| arm | ready Δ | jockey Δ |
|---|---|---|
| h96 | +0.24 | -0.09 |
| o96 | +0.01 | -0.09 |
| r2 | +0.08 | +0.08 |
| big | +0.17 | -0.13 |
| big e480 (extrapolated c0) | +0.27 | -0.18 |

Most of the epoch-matched gain is training time. Only h96 on ready (and maybe r2) survives -> measured directly in §11.

## §11 plan (2026-12-12): PSNR / training-time frontier (src/explore11.py; cluster array 2150711)
fit.py --time_budget (schedule on elapsed training time, eval excluded), param-matched arms c0/h96/r2/big,
budgets 15/30/60 min x seeds 1,2 (+120 min seed 1 for c0, big), ready + jockey, 52 runs.

## §12 Training kernels: where a training step goes, and fused fwd+bwd (2026-12-12; cluster RTX PRO 6000; src/prof12*.py, fusedbw.py, bench12*.py, test12*.py)
The frontier that matters is PSNR vs *training* time (user, 2026-12-12), so the target is train s/epoch.
**Profile** (prof12, replayed fit.py step: 16 random frames split by segment, eager, logmse, SOAP; parts timed fwd+bwd on
their real inputs; parts sum to the measured step within 1%). c0 step 186 ms = 7.09 s/epoch (measured runs: 7.26):

| part (c0) | ms/step | share |
|---|---|---|
| upres + refiner | 91 | 49% |
| ConvOperators (2) | 47 | 25% |
| SOAP step | 34 | 18% |
| heads + GroupNorm | 14 | 8% |

The bigger arms' extra cost is entirely in upres/refiner/operators (h96 upres 125 ms, big ops 88 ms).
**torch.compile** of the decoder parts (the complex-Tucker view breaks Inductor on the whole block): x1.08-1.13 at the
same math (grads match to 2e-5), x1.25-1.36 with bf16 autocast. Inductor does not fuse convolutions -> hand kernels.

**Fused ConvNeXt fwd+bwd** (fusedbw._CNXFn; fwd saves x, xhat, rstd only; b1 = MLP backward per hidden chunk with
weight grads in registers over a persistent tile loop, b2 = LN backward + dw grad, b3 = dw^T + residual). Grads vs fp64
at tf32 level (1.5e-3; eager tf32 4.5e-4) at C 48/64/96. One block fwd+bwd, 5 x 270 x 480:

| C | eager | compiled | fused |
|---|---|---|---|
| 48 | 14.8 ms | 11.9 | **4.48** (tuned) |
| 64 | 16.7 | 15.5 | 8.7 (v2 untuned) |
| 96 | 23.9 | 23.9 | 28.5 (loses) |

v1 used fp32 atomics for the chunk-summed activation grad: 19 ms in b1 alone. v3 (no partial buffers, recompute in
registers) is correct but slower at C 48 (5.6) and no better at C 96 (30). At C 96 (CP 128) shared memory allows only
tiny tf32 tiles (BM 32, hc 16-32) and the MLP GEMMs dominate -> cuBLAS wins. Needs bf16 MMA operands (precision change).
**Fused ConvOperator** (DwMlp fwd+bwd): correct (tf32 level) but slower than eager (7.6 vs 6.3 ms per op, tuned):
eager is already near bandwidth at 48 channels and the fused forward is poor. Not used yet.

**Full training step** (prof12c; fused ConvNeXt where C <= 64 + RefinedUpres as PS(z + R(z)), refiner fp32/tf32
instead of bf16; every parameter grad vs eager: median 1e-3, worst 6e-3 = the refiner's bf16 in eager):

| arm | eager s/epoch | fused s/epoch | speedup |
|---|---|---|---|
| c0 | 7.05 | **4.99** | x1.41 |
| h96 | 8.39 | 7.93 | x1.06 (C 96 decoder stays eager) |
| r2 | 8.27 | **5.72** | x1.44 |
| big | 11.37 | 10.10 | x1.12 |

**§11 re-plotted on the fused time axis** (same runs, minutes = epochs x fused s/epoch; delta vs c0 interpolated
log-linearly between its 15/30/60-min budgets; 44/52 runs done): stock gets 1.41x faster, so h96 and big *lose*
(ready -0.1..-0.5, jockey -0.4..-0.85 dB) and r2 ~ ties (+-0.1). Bigger decoders only pay off if their wide blocks get
kernels too. Remaining c0 fused step (131 ms): operators 47, SOAP 34, upres ~36, heads 14.

## §13 Stock-size training kernels, round 2 (2026-12-12; cluster RTX PRO 6000; src/fusedop.py, fusedbw.py v4, bench13*.py, test13.py, diag13*.py, explore13.py)

Decision (user): drop the bigger decoders; make c0's forward + backward as fast as possible.

**Whole-ConvOperator training op** (fusedop._OpFn, 24 -> 48 -> 12; replaces §12's DwMlp). Forward 3 kernels
(x -> g1 = gelu(W0 x); g1 -> mod (dw3, GELU, 1x1, FiLM); mod -> out), saves x, g1, mod; backward 3 kernels
(D: tail grads -> gd2; E: gmod = dw2^T gd2 on the fly, recompute head, FiLM grads per sample -> gd1;
F: gg1 = dw1^T gd1 -> gx, W0 / dw1 grads). All persistent, per-program weight-grad partials. Grads vs fp64 at tf32
level (1-3e-3; eager tf32 1e-6, cuDNN does these small convs in fp32), full model c0 vs eager median 1.2e-3.

| one op fwd+bwd, 5 x 270 x 480 | ms |
|---|---|
| eager | 6.31 |
| first design (1x1 recomputed at each of the 9 dw taps; g1 never stored) | 11.9 |
| store g1, persistent, layout fences, runtime tap loops | 3.2 |
| + 8 programs / SM (tuned) | **2.63** (x2.4) |

What mattered (general Triton lessons, also apply to fusedbw):
* **Layout propagation spills.** A `tl.dot` whose operand is computed by an unrolled 9-tap dw loop makes Triton pull
  the mma operand layout back into the loop; ptxas then uses ~40 registers and a 4 KB/thread stack (800-1000
  "spills", no local arrays in the PTX). An opaque, non-pure `inline_asm_elementwise` identity (`_fence`) before /
  after such dots removes it (0 spills); a pure one does not.
* **Unrolled tap loops** hoist all 9 shifted loads (9 live [BM, 64] tiles). A runtime trip count
  (`tl.range(0, NK, loop_unroll_factor=1)`, NK passed from the host) bounds it.
* Persistent > one tile per program by 2-4x for these small kernels; tf32x3 does not fit shared memory in the head
  backward and is slower elsewhere.
* Remaining op cost is the head backward (E 1.26, F 0.62 ms of 2.63): the per-tap cross-warp reductions for the dw
  weight grads (~0.27 ms each; 1-2 warp programs to keep them in-warp were 1.5-5x slower).

**ConvNeXt dw7 weight grad** (the 49 per-tap reductions in b2, 1.1 of 4.35 ms at C 48): (a) separate kernel, dy outer,
7 dx accumulators in registers (49 reductions per program, not per tile): slower, 7 passes over ga and x are
bandwidth bound; (b) 1-2 warp b2: 1.52 -> 1.25 ms only; (c) v4 backward (bP: gxn over all hidden chunks in registers
-> LN backward -> ga, no chunk buffers; b1 weight grads only; b3p: gx and dw grad from the same 49 tap loads):
correct, but slower (C 48 5.1 vs 4.35 ms, C 64 6.3 vs 5.4): the extra dot recompute costs more than the chunk
buffers. v2 stays the default (CNXTiles4 / dwg kept as opt-in, documented slower).

**Full c0 training step** (prof12c / prof12 --fused; cluster job 2153785, 2153806):

| | step | fwd+bwd | optimizer | s/epoch |
|---|---|---|---|---|
| eager | 186.3 ms | 154.9 | 31.4 | 7.08 |
| §12 fused ConvNeXt + upres rewrite | 131.6 | 101.5 | 30.1 | 5.00 |
| §13 + fused ConvOperator | **109.5** | **79.4** | 30.1 | **4.16** (x1.70) |

Fused c0 step by part (110 ms): upres + refiner 43.9 (40%; the two ConvNeXt blocks ~31, the four 1x1 convs + add +
pixel shuffle ~13), SOAP 34.5 (31%), operators 16.8, heads 9.3, GroupNorm 3.2.

**Frontier check** (explore13.py, bitrun --fused): c0 with the fused kernels at §11's budgets / seeds / videos
(15, 30, 60 x seeds 1, 2 + 120 s1; ready, jockey), directly comparable with §11's eager c0.

## §14 (2026-12-12) whole-upres fusion: the 1x1 convs, add and pixel shuffle folded into the ConvNeXt kernels

User: leave SOAP alone; fuse the upres glue. `src/fusedup.py` (`swap_upres`) replaces the §12 RefinedUpres rewrite
PS(z + R(z)) by one autograd op over the whole decoder + refiner:
fwd  `_up_fwd` EPI 1 = decoder ConvNeXt + Po + Ri epilogue (stores y, z, c); EPI 2 = refiner ConvNeXt + Ro + add z +
     pixel-shuffled NCHW store (stores d, out). Only project_in (12 -> 48) stays a cuDNN 1x1.
bwd  `_up_g` (gout read in pixel-unshuffled order, gd = gv Ro^T, gRo); refiner b1/b2 (fusedbw, now split out as
     `_cnx_bw_ga`); `_up_b3r` = refiner b3 + Ri / Po backward (gz = gv + gc Ri^T, gy = gz Po^T, gRi, gPo); decoder
     b1/b2; `_up_b3d` = decoder b3 + project_in backward.

| one c0 RefinedUpres fwd+bwd, B 4 x 270 x 480 (cluster) | ms |
|---|---|
| eager | 24.07 |
| §12 swap (fused ConvNeXt, eager glue) | 11.23 |
| §14 first version | 11.31 |
| + fixes (below) + tile sweep | **8.47** |

First-version bugs: (a) the buffer helper made an empty NCHW tensor and then `.contiguous(channels_last)`, a full
copy per buffer (~1.5 ms); (b) partial edge tiles (H 270 / TH 4) let out-of-frame pixels of gx = gy + dw7^T ga enter
the bias sums (ref.inp.bias grad 2.2e-2 off fp64; §12's b3 only masked its store); (c) `_up_fwd` spilled 418 / 196
regs: runtime dy tap loop + `_fence` on the dw accumulator and MLP output + reloading the residual centre -> 0-20.
Grads vs fp64 (refiner fp32): eager tf32 median 4.8e-4; §12 swap 1.0e-3 (worst 1.9e-3); §14 2.1e-3 (worst 2.8e-3).

Full c0 step (prof12c, cluster): §13 109.8 ms (fwd+bwd 78.4) -> **§14 100.7 ms (fwd+bwd 69.4), 3.82 s/epoch, x1.88 vs
eager** (189.5). bitrun --fused now includes swap_upres; 3-min smoke (ready): 45 epochs, PSNR 26.86 (§13: 41, 26.69).
Remaining fwd+bwd 65.5 ms of kernels: ConvNeXt b1 + b2 18.7, operators ~12.5, _up_fwd 5.8, _up_b3r 3.6, per-program
partial sums + zero fills ~4 (reduce x220, fill x288), GroupNorm ~1.5.

### §14b operator-stage fusion (NikaBlock glue)

Op-level profile of the §14 step (prof14.py): the leftover was mostly the model's own glue around the operators, not
the kernels' partial sums: torch.cat of each operator's 2 x 12 inputs, 5-D select backward (zeros + copy + add on
[B, 3, 12, 270, 480]), zeros_like / += residual, layout copies to channels-last. `fusedop._StageFn` + `swap_blocks`
(NikaBlock.forward for the default call, operator_steps 1; else falls back to the original): both fused operators
read their two input halves straight from the NCHW GroupNorm output (generic `_xoff` addressing in _op_a / _op_f), the
forward op's C kernel adds gn[:, 1], the backward op's adds the first output in place; backward writes one gn-shaped
grad (slot 1 = g_agg, F and B accumulate into it). Grads vs eager unchanged (median 2.26e-3).
Same-process A/B (ab14.py, interleaved 5 rounds x 15 steps): fwd+bwd 68.7 -> **63.2 ms**, full step 107.1 -> **99.2 ms**
on that node (node-to-node spread ~5%; prof12c's across-variant numbers are not reliable at this level). CPU profile
(prof14b.py): the step is GPU-bound (wall 62.1 vs ~61 ms kernel time). bitrun --fused now includes swap_blocks;
3-min smoke (ready): 47 epochs, PSNR 26.94 (§14: 45, 26.86; §13: 41, 26.69).

### §13 frontier result (explore13, array 2153857): fused c0 vs §11 eager c0 at equal wall-clock budgets

Same specs as §11 c0 plus `--fused` (§13 kernels: fused ConvNeXt + upres rewrite + ConvOperators; 1.65x the epochs).
PSNR (dB), seeds 1 / 2:

| budget | ready eager | ready fused13 | gain | jockey eager | jockey fused13 | gain |
|---|---|---|---|---|---|---|
| 15 min | 28.54 / 28.42 | 29.09 / 29.09 | +0.61 | 33.46 / 33.58 | 34.36 / 34.28 | +0.80 |
| 30 min | 29.29 / 29.24 | 29.76 / 29.74 | +0.49 | 34.61 / 34.52 | 35.07 / 35.17 | +0.55 |
| 60 min | 29.96 / 29.88 | — / 30.23 | +0.31 | 35.32 / 35.27 | 35.73 / 35.65 | +0.40 |
| 120 min (s1) | 30.26 | 30.36 | +0.10 | 35.76 | 35.84 | +0.09 |

Fused reaches eager's 2x-budget PSNR at roughly half the time up to 60 min (ready fused 60 min 30.23 vs eager 120
min 30.26). The 120-min gain is small (+0.1 dB): c0 is near its plateau there. ready c0f_t60_s1 died at start with
an uncorrectable ECC error on node node10 (hardware; exclude node07 and node10). Not rerun: --fused now includes §14.

## §15 (2026-12-13) old vs new: training curves against the camera-ready 30-minute runs (cluster arrays 2167906, 2168072, 2168572; src/explore15.py, cmp15.py, plot15.py)

User: compare against the paper's 30-min runs on the training curves; nothing past 30 min.
Old = camera-ready Nika UVG size 6 (t4_main; 4 segments, 5.73M, no refiner, 32 frames/step, own fitted LR schedule,
353 epochs = 5.04 s/epoch; one seed; curve = snapshots during one 30-min run; results/paper_uvg6_curves.json).
New = c0 (R0 + refiner, 5.77M; 16 frames/step, lr 0.01, logmse) under fit.py --time_budget 30, seed 1, all 7 UVG videos,
fused (c0f, bitrun --fused) and eager (c0e, same recipe). Curve evals every 1.5 training min (mid-schedule, like the
paper's snapshots). Metric on both sides = the paper's per-frame PSNR (bitrun now logs psnr_frame; fit's own psnr is a
global per-channel definition ~0.2 dB lower). Check: paper mean at 30 min reproduces its reported 34.45.

PSNR (dB) mean over 7 videos at training minutes:

| | 5 | 10 | 15 | 20 | 25 | 30 | s/epoch |
|---|---|---|---|---|---|---|---|
| paper Nika | 31.09 | 32.32 | 33.14 | 33.87 | 34.27 | 34.45 | 5.04 |
| c0 eager | 32.00 | 33.11 | 33.79 | 34.24 | 34.54 | 34.67 | 7.26 |
| c0 fused | **32.98** | **33.77** | **34.27** | **34.66** | **34.93** | **35.05** | 3.81 |

* c0 fused beats the paper on every video at every mark; +0.60 dB at 30 min (per video +0.20 beauty .. +0.95 jockey),
  +1.9 at 5 min. It reaches the paper's 30-min PSNR in 15.3-18.4 min (mean ~17): **~1.7x faster to paper quality.**
* Split: model/recipe (c0 eager vs paper) +0.22 at 30 min despite 1.44x slower epochs; kernels (fused vs eager) +0.38.
  Eager c0 needs 22-25 min to reach the paper's 30-min PSNR.
* Per-epoch vs the paper's code the fused kernels are 1.32x faster (3.81 vs 5.04 s/epoch; vs our eager 1.9x).
* Shake has 300 frames (1.92 s/epoch fused).
Ops: the scratch purge had emptied nerv_bench/data/uvg/{beauty,honey,shake}; restaged from local HiNeRV/datasets
(sha256 == camera-ready manifest, 1500/1500) to /work/GROUP/nika_bitnodes/data/uvg. Nodes node01 and node02
stalled >20 min in frame loading (busy nodes): excluded. Figure results/fig15_curves.png, table results/cmp15.json.

## §16 plan (2026-12-24, PRE-REGISTERED; array 2361336): refiner depth on the fused kernels (src/explore16.py, fusedup.py)

Why: the two lines have not been combined. nika-well §56 (eager, 120 min): refiner depth is the only refiner change that
passes (b2 +0.127, p2 +0.131 dB; width and temporal latents fail). Here, fused c0 plateaus: +0.6-0.8 dB at 15 min but only
+0.1 at 120 min. Deeper refiners are a candidate for turning the extra epochs into quality. Until now swap_upres only took a
1-block refiner.

**Kernel** (no new Triton code): Ri stays fused with the first refiner block's b3 and Ro with the last block's forward; the
blocks between are chained through _cnx_fwd / _cnx_b3. passes > 1 (p2) is still unsupported; b2 ties it in §56.
Checks (local RTX 5000 Ada, shared with another job):
* test16.py, one RefinedUpres vs fp64, refiner fp32, B 3 x 134 x 250 (partial edge tiles): n = 1..4 fused grads median
  2.2-2.4e-3, worst 3.2e-3 (eager tf32 5-6e-4, worst 7.7e-4). n = 1 is bit-identical to the committed version.
* test16m.py, whole segment, all --fused swaps vs eager (bf16 refiner): b2 / b4 grads median 2.2e-3 / 2.7e-3, worst
  1.1e-2 / 1.4e-2; output 3.2e-3 / 4.4e-3 (weights perturbed by 0.02).
* Upres fwd+bwd, B 2, interleaved: n = 1 / 2 / 3 / 4 fused 29.7 / 39.8 / 60.7 / 71.1 ms vs eager (uncompiled) 111.5 / 142.8 /
  178.1 / 207.6. The GPU was contended: indicative only, s/epoch must be measured on cluster.

**A. depth** (24 runs): b1 (= c0) / b2 / b4 blocks, params 5.775 / 5.811 / 5.766M (b2 is +0.63%, a small bias in its favour),
all --fused, logmse, equal wall-clock 30 and 120 min, seeds 1, 2, ready + jockey.
  Per arm vs b1 at 120 min, 4 pairs: PASS mean D_psnr >= +0.30 dB AND 4/4 > 0. The bar is high on purpose: the user wants
  large effects (2026-12-16). b4 < +0.15 closes refiner depth. Report MS-SSIM, s/epoch and the 30-min deltas too.
**B. TF32 control** (4 runs): eager c0, 240 epochs, --no_tf32, seeds 1, 2, vs §8's c0_e240 (29.26 ready, 34.62 jockey).
  velvet-viola measured -1.1 dB from TF32 on Nika3D on this hardware; every fused kernel here uses tf32 dots, so this decides
  whether the kernels' precision is costing quality. Mean gain >= +0.2 dB -> rework precision before any more kernel work.
Launch: ./sync.sh; copy runs/specs16.jsonl to $B/specs; sbatch --array=0-27 --exclude=node01,node02,node07,node10
cluster/array.sbatch specs16.jsonl

**Launched 2026-12-24**: smokes 2361334 (ready b4 --fused, 3 min) and 2361335 (ready c0 --no_tf32, 4 epochs), then array 2361336
(0-27, at most 8 at once), which starts only if both smokes exit 0. Outputs $B/runs/{smoke16,explore16}.
**Smokes passed** (both exit 0, array released): b4 --fused reached 30 epochs in 3.0 min, 5.7 s/epoch (epochs 5-27, train_min) on RTX PRO
6000, vs 3.81 for fused c0 (§13): x1.5 per epoch, so b4 gets about 2/3 of b1's epochs at equal time. Eager c0 --no_tf32: about
9.4 s/epoch (3 epochs only) vs 7.26 with TF32.

## §16 RESULT (2026-12-24; array 2361336, 28/28 finished with bitnodes.json; scored by src/cmp16.py)
D_psnr (dB) vs b1 at equal training time, --fused, 5.77-5.81M params:

| arm | s/epoch | ready s1 / s2, 120 min | jockey s1 / s2, 120 min | mean 120 | D MS-SSIM 120 | mean 30 | verdict |
|---|---|---|---|---|---|---|---|
| b2 | 4.43 | +0.27 / +0.33 | +0.26 / +0.26 | **+0.28** (4/4) | +0.0026 | +0.09 (4/4) | FAIL (bar +0.30), narrowly |
| b4 | 5.73 | +0.58 / +0.76 | +0.54 / +0.56 | **+0.61** (4/4) | +0.0058 | +0.13 (4/4) | **PASS** |

Absolute at 120 min (seed mean): ready b1 30.47, b2 30.77, b4 31.14; jockey b1 35.92, b2 36.17, b4 36.46. b1 is 3.81 s/epoch.
* b4 wins with 2/3 of b1's epochs (~1255 vs ~1885). For scale, b1 itself gains only +0.53 (ready) / +0.66 (jockey) from 30 -> 120
  min, so b4's gain is about what 4x the training time buys b1.
* The gain grows with depth (b2 +0.28, b4 +0.61) and with time (b4 +0.13 at 30 min, +0.61 at 120). No sign of saturation at 4
  blocks; deeper is untested.
* Not measured: decode time of b4 (more full-resolution-side blocks, so slower), and any video other than ready / jockey.

**TF32 control**: --no_tf32 minus TF32, eager c0 e240: ready +0.09 / -0.05, jockey +0.07 / +0.04, mean **+0.04** (3/4), under the
+0.2 bar and about seed noise. 9.35 vs 7.26 s/epoch (+29%). TF32 is not costing quality here; velvet-viola's -1.1 dB on Nika3D
does not carry over. Keep TF32 dots. (Tested on the eager model at 240 epochs, not on the fused kernels or longer runs.)

## §17 plan (2026-12-24, PRE-REGISTERED): 8 blocks, the other UVG videos, and decode time (src/depth17.py, bench17d.py)
User (2026-12-24) approved: 14 runs + a decode job. All --fused, logmse, 120 min of training, parameter-matched, recipe as §16.
**Kernel check, n = 8** (no code change to fusedup.py): test16 grads vs fp64 median 2.4e-3, worst 3.3e-3; test16m whole segment vs
eager: b8 out 5.9e-3, grads median 6.7e-3, worst 1.9e-2 (b4: 4.4e-3 / 2.7e-3 / 1.4e-2), so the error grows with depth.
**A. b8** (5.732M, -0.74%: slightly against it), seeds 1, 2, ready + jockey, vs §16's b4 (4 pairs): PASS mean D_psnr >= +0.30 dB and
4/4 > 0 -> go deeper; mean < +0.15 -> depth is saturated, keep b4. Also report vs b1.
**B. b4 vs b1 on beauty, bosphorus, honey, shake, yacht**, seed 1: the gain generalises if mean D_psnr >= +0.30 and 5/5 > 0.
**C. decode** (bench17d.py): ms/frame at bs1 / bs8 and PSNR for b1 / b2 / b4 (trained) and b8 (random weights, time only), compiled
eager and §10 fused deploy, interleaved in one process. §8's rule: fused decode <= the stock b1 decode time.
Gate: 3-minute ready b8 smoke must exit 0 before the array starts.
**Launched 2026-12-24**: smoke 2367469, array 2367470 (0-13, at most 8 at once, afterok smoke), decode 2367471. Outputs
$B/runs/{smoke17,explore17}, $B/runs/bench17d.json.
**First launch failed, nothing trained**: smoke 2367469 hit an uncorrectable ECC error on node09 while loading frames (bad GPU; the gate
cancelled the array); decode 2367471 crashed on argv parsing (explore08 reads sys.argv at import; fixed). bench17d.py --check
(local): fused10_mixed vs eager, one frame, rel diff 5.6e-3 / 5.5e-3 / 6.3e-3 / 7.1e-3 for b1 / b2 / b4 / b8.
**Relaunched** without node09: smoke 2368387, array 2368388, decode 2368389. Bars unchanged.
Smoke 2368387 passed: b8 --fused 8.27 s/epoch, 41.7 GiB peak. Array 2368388 released.
**Decode job 2368389: timings INVALID**, PSNRs fine. With all 8 models in one process torch.compile hit recompile_limit (8) and ran the
later ones eagerly. bench17d.py now times one model at a time, resets dynamo in between and fails if the limit is hit. Rerun: 2368474.

## §17C RESULT: decode time vs depth (2026-12-24; job 2368474, RTX PRO 6000 node15; bench17d.py; $B/runs/bench17d_v2.json)
ms per 1080p frame, one segment block, median of 3 rounds (range <= 3%); PSNR on every 5th ready frame, §16 120-min s1 runs:

| blocks | compiled eager bs1 / bs8 | §10 fused bs1 / bs8 | PSNR eager -> fused |
|---|---|---|---|
| 1 | 0.956 / 1.253 | 0.589 / 0.477 | 30.449 -> 30.444 |
| 2 | 1.173 / 1.432 | 0.731 / 0.600 | 30.704 -> 30.701 |
| 4 | 1.603 / 1.784 | 1.006 / 0.836 | 30.997 -> 30.997 |
| 8 | 2.472 / 2.494 | 1.493 / 1.306 | (random weights) |

* §8's rule (fused <= eager b1): b2 passes. **b4 passes at bs8 (-33%) and misses at bs1 (+5%)**. b8 misses both (+56% bs1, +4% bs8).
* Fused vs fused, b4 costs x1.71 (bs1) / x1.75 (bs8) of b1. Each refiner block adds about 0.12-0.14 ms.
* Fusion is worth x1.6-1.7 at bs1 and x1.9-2.6 at bs8, and is lossless here (<= 0.005 dB). This also confirms §10's precision
  recipe on the RTX PRO 6000 (its open item).

## §17A/B RESULT (2026-12-24; array 2368388, 14/14 finished; src/cmp17.py)
**A. b8 vs b4 at equal 120 min: PASS.** D_psnr ready +0.53 / +0.29, jockey +0.38 / +0.22, mean **+0.35** (4/4 > 0), MS-SSIM +0.0030.
8.25 s/epoch, ~873 epochs vs b4's ~1256 and b1's ~1885. Against b1: **+0.96 dB** (ready +1.11 / +1.04, jockey +0.91 / +0.78),
MS-SSIM +0.0088. Seed means at 120 min:

| blocks | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| ready | 30.47 | 30.77 | 31.14 | 31.55 |
| jockey | 35.92 | 36.17 | 36.46 | 36.76 |

Each doubling of depth has added about +0.3 dB (+0.28, +0.33, +0.35) and it has not flattened by 8.

**B. b4 vs b1 on the other five videos (seed 1): FAIL**, mean +0.25 (bar +0.30), though 5/5 > 0:

| video | b1 | b4 | D_psnr | D MS-SSIM |
|---|---|---|---|---|
| yacht | 31.21 | 31.66 | +0.44 | +0.0039 |
| bosphorus | 37.04 | 37.44 | +0.39 | +0.0020 |
| shake | 36.95 | 37.22 | +0.27 | +0.0014 |
| beauty | 34.14 | 34.22 | +0.08 | +0.0021 |
| honey | 39.49 | 39.56 | +0.07 | +0.0002 |

All 7 videos, seed 1: +0.34. The gain is real but depends on content: beauty and honey barely move, and one seed cannot separate
+0.07 from noise (seed spread up to 0.17 on ready / jockey). Ready + jockey overstate the 7-video average, so depth claims should
quote all 7. Untested: b8 on these five, b8 at 30 / 60 min, deeper than 8.

## §18 plan (2026-12-25, PRE-REGISTERED): where depth pays, 8-bit weights, bf16 refiner kernels (src/depth18.py, quant18.py)
User approved 2026-12-25: 21 training runs, two checkpoint checks, and a bf16 version of the refiner training kernels.
**A. b8 on the other five videos**, 120 min, seed 1, vs §17's b1 / b4: the gain generalises if b8 vs b1 has mean D_psnr >= +0.30 dB and
5/5 > 0 (same bar as §17B). Quote the 7-video seed-1 mean for b4 and b8.
**B. Budget**: ready + jockey, seeds 1, 2: b1 / b4 / b8 at 60 min, b8 at 30 min (b1 / b4 at 30 min from §16). Depth pays at a budget if
mean D_psnr vs b1 >= +0.30 and 4/4 > 0. Training ~24 GPU-h for A + B.
**C. Checkpoints** (quant18.py; §16-17 120-min runs, 4 depths x 2 videos x 2 seeds, every 5th frame):
  1. weights-only 8-bit (and 6-bit), whole model / refiner only / rest only. Depth survives if b8 - b1 at Q8 is within 0.10 dB of the
     unquantized gap. Bytes count the shared refiner once: state_dict repeats it for each of the 4 segments.
  2. trained b8 through the §10 fused deploy: pass if |D| <= 0.01 dB on all 4.
**D. bf16 refiner training kernels**: bf16 dot operands and bf16 chunk buffers in the refiner only (the eager recipe already trained the
refiner in bf16). Adopt only if >= 1.3x faster per refiner block AND PSNR matches in paired runs. A-C use the current kernels.
The array reads ~/Projects/nika_bitnodes/src live: do NOT sync kernel changes there until it ends; D goes to a separate directory.

**Launched 2026-12-25**: quant18 2380216, array 2380217 (0-20, at most 8 at once), tile sweep 2380261 (bench18.py) and quant18b 2380356 from
~/Projects/nika_bitnodes_dev (separate copy, so the array's code does not change under it).
**D, gradient check** (test18.py, local, one RefinedUpres vs fp64; median / worst over parameters):
| blocks | eager bf16 recipe | fused tf32 (current) | fused bf16 (new, opt-in UPTilesBF) |
|---|---|---|---|
| 1 | 1.8e-3 / 7.4e-3 | 2.2e-3 / 2.8e-3 | 2.4e-3 / 4.4e-3 |
| 4 | 6.9e-3 / 9.7e-3 | 2.3e-3 / 3.2e-3 | 4.0e-3 / 5.7e-3 |
| 8 | 8.5e-3 / 1.1e-2 | 2.4e-3 / 3.3e-3 | 5.2e-3 / 7.5e-3 |
The script's bar (<= 1.25x the eager recipe) FAILS at n = 1 on the median only: tf32 fused is already at 1.2x there. n = 2, 4, 8 pass.
**C, follow-up quant18b.py is EXPLORATORY** (designed after seeing the first Q8 numbers): 8-bit per weight group, and mixed recipes.

**§18C RESULT** (quant18 2380216, quant18b 2380356; 16 runs, every 5th frame; mean over ready + jockey, seeds 1, 2; loss vs fp32, then gain over
b1 at the same recipe):
| recipe | b1 | b2 | b4 | b8 | MB b1 -> b8 |
|---|---|---|---|---|---|
| fp32 | 0 | 0 / +0.26 | 0 / +0.57 | 0 / +0.92 | 23.1 -> 22.9 |
| Q8 everything | -1.00 | -0.79 / +0.47 | -1.33 / +0.24 | -1.41 / +0.51 | 5.46 -> 5.51 |
| Q8 only the operators' input 1x1 | -0.78 | -0.53 | -0.52 | -0.78 | |
| Q8 only the refiner | -0.09 | -0.14 | -0.84 | -0.68 | |
| **Q8 basis + decoder, fp16 operators + refiner** | **-0.07** | **-0.07 / +0.26** | **-0.06 / +0.58** | **-0.04 / +0.95** | **5.54 -> 5.80** |
* Pre-registered bar (Q8-all gap within 0.10 dB of the unquantized gap): **FAIL** (+0.51 vs +0.92). Naive Q8 is broken at every depth, b1 included.
* EXPLORATORY fix (recipe chosen on the same runs): the operators' input 1x1 (§10's bf16-sensitive layer; ~1.2k weights each) and the deep
  refiner need > 8 bits. fp16 there keeps the whole depth gain; b8 is +5% bytes vs b1. 10-bit nets lose 0.11-0.18, 12-bit 0.04-0.06.
* Fused deploy of trained b8: +0.010 / +0.010 / +0.010 / +0.012 dB vs eager. Nominally misses |D| <= 0.01 on 3 of 4, always upward: no loss.
**§18D sweep 1** (2380261, ms, 5 x 270 x 480, C 64): current 4.80 (fwd 1.12, b1 1.53, b2 1.73, b3 0.42); tf32 re-tuned ~4.44 (x1.08); bf16 b1
1.05. bf16 forward dots are slower than tf32 (0.91 vs 0.81), so the forward stays tf32. Round 2: x and ga in bf16 for the dw7 weight grad
(bench18b, 2380922); full step: bench18c, 2380987.

**§18E plan (2026-12-25, PRE-REGISTERED before any b8 run on these videos finished)**: confirm §18C's mixed recipe on videos it was not chosen on
(quant18c.py; b1 / b4 / b8, 120 min, seed 1, beauty / bosphorus / honey / shake / yacht, every 5th frame). Recipe fixed: 8-bit basis + decoder,
fp16 operators + refiner. PASS if the mean loss vs fp32 is <= 0.10 dB for each of b1, b4, b8 AND the mean b8 - b1 gap is within 0.10 dB of
the fp32 gap. fp16-only and Q8-everything are reported for reference. Job 2381338, runs after array tasks 0-4.

**§18D sweep 2 + full step** (2380922, 2380987; RTX PRO 6000, interleaved in one process, median of 5):
| blocks | current step ms | tf32 re-tuned | bf16 | speedup | GiB cur -> bf16 | s/epoch cur -> bf16 |
|---|---|---|---|---|---|---|
| 1 | 99.2 | 100.4 | 95.8 | x1.04 | 6.5 -> 5.9 | 3.77 -> 3.64 |
| 4 | 149.3 | 145.6 | 129.3 | x1.16 | 8.7 -> 7.1 | 5.67 -> 4.91 |
| 8 | 216.3 | 209.5 | 176.3 | x1.23 | 11.1 -> 8.3 | 8.22 -> 6.70 |
Per refiner block: sum of isolated stages 4.80 -> 3.38 ms (x1.42); marginal cost in the real step, (b8 - b1) / 7, 16.7 -> 11.5 ms (x1.46).
**Speed half of the adoption bar (>= 1.3x per block): PASS.** Tiles now in fusedbw.CNXTilesBF; test18 with them: n = 1 still misses the
1.25x-eager median bar (2.4e-3 vs 1.8e-3), n = 2, 4, 8 pass. tf32 re-tuning alone is only x1.03, not adopted.
**Paired PSNR runs, PRE-REGISTERED** (depth18d.py, bitrun --fused_bf16; b8, ready + jockey, seeds 1, 2, vs §18B's 60-min tf32 b8):
  * t49 (48.9 min = equal epochs): precision costs nothing if mean D_psnr >= -0.05 dB and no run is below -0.20 (seed spread is up to 0.17).
  * t60 (equal time): mean D_psnr > 0. Expected size: a few hundredths to 0.15 dB, so 4 pairs may not resolve it.
  Adopt if t49 passes and t60 mean is not negative. Check epochs_done within 3% for t49.

**§18A RESULT: PASS** (b8 on the other five videos, 120 min, seed 1): mean +0.40 dB vs b1 (bar +0.30), 5/5 > 0.
| video | b1 | b4 | b8 | b8 - b1 | b8 - b4 |
|---|---|---|---|---|---|
| bosphorus | 37.04 | 37.44 | 37.99 | +0.95 | +0.55 |
| yacht | 31.21 | 31.66 | 31.77 | +0.56 | +0.12 |
| shake | 36.95 | 37.22 | 37.23 | +0.28 | +0.01 |
| beauty | 34.14 | 34.22 | 34.29 | +0.14 | +0.06 |
| honey | 39.49 | 39.56 | 39.57 | +0.08 | +0.01 |
All 7 videos, seed 1: b4 +0.34, b8 +0.58 vs b1; b8 - b4 +0.24, but on these five only +0.15 and nearly all of it is bosphorus.
One seed: the gains on honey (+0.08) and beauty (+0.14) are inside seed spread (up to 0.17).
§18E first attempt 2381338 crashed on shake: bench17d.build hardcoded T = 600 (shake has 300 frames). Fixed (T argument) and rerun with an
all-frames check, because every-5th-frame PSNR on bosphorus read 37.86 where training logged 37.04.

**§18E RESULT: PASS** (2382363; five videos the recipe was not chosen on, seed 1). Mixed recipe (8-bit basis + decoder, fp16 operators + refiner):
| | b1 | b4 | b8 | b8 - b1 gap |
|---|---|---|---|---|
| mean loss vs fp32 (bar 0.10) | 0.069 | 0.066 | 0.045 | fp32 +0.386, mixed +0.410 |
Sizes 5.46-5.55 MB (b1), 5.74-5.80 MB (b8). Q8-everything gap +0.211. Per-video the bar is on the mean: shake alone loses 0.15 (b1), 0.14 (b4),
0.09 (b8), and yacht b4 0.11.
**PSNR definitions (checked, not a bug)**: fit.py's logged psnr averages per-channel PSNRs, each with that channel's own GT range as the peak
(bosphorus 0.99 / 0.84 / 0.82, yacht 1.00 / 0.85 / 0.84); prec10.score pools the MSE over channels with one global range; psnr_frame is the
camera-ready metric (peak 1, per frame). Logged psnr is therefore 0.9-1.0 dB below psnr_frame on bosphorus and yacht, ~0.0-0.2 on the other three.
Rebuilding the pooled number from the logged per-channel errors matches the scorer to <= 0.06 dB (after bosphorus's 0.988 range); the rest is
unexplained but small (the scorer runs the eager bf16 refiner, training evaluated through the fused kernels).
Depth gains do not depend on the metric: five-video mean b8 - b1 = +0.40 logged / +0.39 pooled / +0.39 psnr_frame; b4 - b1 = +0.25 / +0.23 / +0.24.
Quote psnr_frame when comparing with the paper's benchmark.

**§18B RESULT** (array 2380217, 21/21 finished, no tracebacks; ready + jockey, seeds 1, 2; tf32 kernels; cmp18.py). Mean D_psnr at equal training time:
| budget | b4 - b1 | b8 - b1 | b8 - b4 |
|---|---|---|---|
| 30 min | +0.13 (4/4) | +0.21 (4/4) | +0.08 (3/4) |
| 60 min | **+0.40 (4/4)** | **+0.64 (4/4)** | +0.24 (4/4) |
| 120 min | +0.61 (4/4) | +0.96 (4/4) | +0.35 (4/4) |
Bar (>= +0.30 vs b1 and 4/4): PASS at 60 min for b4 and b8, FAIL at 30 min for both. b8 is on top at every budget tested, though at 30 min it
only ties b4 on jockey. b8 at 60 min beats b1 at 120 min by +0.45 (4/4, min +0.28).
Caveat: ready + jockey are the videos where depth helps most (§18A), so on average content the short-budget gains should be smaller.
**§18D pairs, INTERIM (seed 1 only, 2 of 4 pairs)**: t49 -0.09 ready, -0.01 jockey; t60 +0.14 ready, +0.29 jockey. jockey t49 reached 419 epochs
vs 436 (-3.9%, outside the 3% check, so it slightly understates bf16). No verdict until seed 2.

**§18D RESULT: pre-registered adoption rule FAILS, narrowly, on the equal-epoch arm; equal time is a clear win** (array 2382001, 8/8 finished;
b8, D_psnr vs the 60-min tf32 b8):
| | ready s1 | ready s2 | jockey s1 | jockey s2 | mean | bar |
|---|---|---|---|---|---|---|
| t49, ~equal epochs | -0.090 | -0.123 | -0.006 | -0.025 | **-0.061** | >= -0.05, none < -0.20: FAIL |
| t60, equal time | +0.138 | +0.103 | +0.292 | +0.163 | **+0.174 (4/4)** | > 0: PASS |
* bf16 trains at 6.78-7.00 s/epoch vs 8.22-8.28 (x1.21 in real runs; bench x1.23).
* t49 got 1.8% fewer epochs than its pairs on average (jockey s1 -3.9%, outside the 3% check). t60 vs t49 is +0.235 dB for +23% epochs, so
  that shortfall is worth ~0.02 dB: post hoc, precision cost ~0.04 dB. This does NOT change the verdict. All 4 are negative, so bf16
  probably has a small real cost.
* On the project's criterion (PSNR at equal training time) bf16 wins by +0.17. Kept opt-in (--fused_bf16) until the user decides.

## §19 plan (2026-12-25, PRE-REGISTERED): deeper refiners with the bf16 kernels at the paper's 30 minutes (src/depth19.py, cmp19.py)

User: "I would rather go for paper-comparable 30min runs instead of 120 minute runs". This replaces the proposed 120-min b8 runs.
Protocol = §15's: UVG size 6, all 7 videos, RTX PRO 6000, 30 training minutes (eval time excluded), 1 seed (as the paper), curve evals
every 1.5 min, paper metric psnr_frame. Baselines already run: paper Nika 34.45, c0f (= b1, tf32 fused kernels) 35.05.
**Runs** (14, 7 GPU-h train): b4bf and b8bf = b4 / b8 with --fused_bf16, seed 1. b4 is included because at 30 min tf32 b8 only tied it on
jockey, so the best depth at this budget is open.
**Verdicts** (final psnr_frame, 7-video mean, per arm):
  * vs c0f: PASS iff mean >= +0.30 dB and >= 6/7 videos > 0 (the project's large-effect bar). Below that but > 0 on >= 6/7 = small gain.
  * b8bf vs b4bf: pick the higher mean; a gap under 0.05 dB is a tie, and then b4 wins (cheaper decode, 1.01 vs 1.49 ms/frame at bs 1).
  * vs paper: reported, with the minutes needed to reach the paper's 30-min PSNR. Not a pass/fail.
Expectation, stated before launch: FAIL of the +0.30 bar is likely. In psnr_frame, seed-1 tf32 b8 - c0f at 30 min is +0.32 ready, +0.05
jockey, and those are the videos where depth helps most; bf16 adds about 20% more epochs.
Caveats: one seed (spread up to 0.17 per video), and c0f uses tf32 kernels (bf16 would speed it up by only x1.04).

## §19 RESULT (array 2384473, 14/14 finished, no tracebacks): +0.30 bar FAILS narrowly; b8bf is the best 30-min model, +0.87 dB over the paper

psnr_frame, mean over 7 videos (cmp19.py; seed 1):
| | 5 | 10 | 15 | 20 | 25 | 30 min | min to paper's 30-min PSNR (mean) |
|---|---|---|---|---|---|---|---|
| paper Nika | 31.09 | 32.32 | 33.14 | 33.87 | 34.27 | 34.45 | 30 |
| c0f (1 block) | 32.98 | 33.77 | 34.27 | 34.66 | 34.93 | 35.05 | 17.2 |
| b4bf | 32.92 | 33.86 | 34.39 | 34.82 | 35.12 | 35.25 | 15.3 |
| b8bf | 32.51 | 33.69 | 34.33 | 34.85 | 35.18 | 35.32 | 15.8 |

| final dB | ready | jockey | yacht | shake | bosphorus | honey | beauty | mean |
|---|---|---|---|---|---|---|---|---|
| b8bf - c0f | +0.49 | +0.28 | +0.17 | +0.07 | +0.72 | +0.03 | +0.14 | **+0.269** (7/7) |
| b4bf - c0f | +0.30 | +0.15 | +0.20 | +0.15 | +0.48 | +0.03 | +0.08 | **+0.198** (7/7) |
| b8bf - b4bf | +0.19 | +0.13 | -0.03 | -0.08 | +0.24 | -0.01 | +0.06 | +0.071 (4/7) |
| b8bf - paper | +1.36 | +1.23 | +0.97 | +0.54 | +1.38 | +0.28 | +0.33 | **+0.871** (7/7) |
* vs c0f: both arms miss the +0.30 bar (0.27, 0.20) with 7/7 > 0 = "small gain" by the pre-registered wording.
* b8bf vs b4bf: +0.071 is above the 0.05 tie margin, so the rule picks b8. Not robust: 4/7 videos, one seed, and
  bosphorus alone is about half of the summed gain.
* The curves are mid-schedule points of 30-min runs, not separate short-budget runs.

## §20 plan (2026-12-25): residual anatomy + runtime hotspots of the 30-minute models (src/resid20.py, prof20.py, cluster/resid20.sbatch)

User: "can we pair that with another cycle of residual analysis? And ideally some runtime diagnostics? ... if we've got any hotspots".
No training. Diagnostic: the readings are fixed here, before any number exists.
**Residuals**, 7 videos, seed 1: c0f / b4bf / b8bf at 30 min, b1 / b8 at 120 min (+ b8 120 min seed 2 on ready, jockey). Decode gate: psnr_frame
within 0.05 of the log. Definitions as nika-well §28 / §35 / §37 / §48b: space x time spectra, cell shares, structure x motion strata, 4x4 phase,
time and segment seams, borders, block concentration, correlation between arms. Then the §36 CNN probe (3 frames, RF 21, 15 min,
held out) on c0f and b8bf: how much a local filter on the output could still recover (earlier: ready 0.71 stock, 0.605 with a 1-block refiner).
Readings:
 * undertrained vs structural: error share that b8 at 120 min removes from b8bf at 30 min, by band and stratum.
 * depth absorbs the local residual if the b8bf probe gain is <= half of c0f's on the same video; >= 70% = the pattern remains (§44's rule).
 * a localised hotspot = seam or border MSE ratio >= 1.5, phase edge / interior >= 1.10, or >= 30% of the error in the worst 1% of blocks.
 * noise-like video: probe gain < 0.1 dB, residual lag-1 correlation near 0 and b8-c0f residual correlation > 0.95.
**Runtime** (one GPU, one process): b1 tf32 / b4, b8 bf16 training step: kernel table, SOAP share and spikes, GPU idle time (wall - summed kernel
time), launches; fused10_mixed decode at bs 1 and 8: kernel table. A hotspot = one kernel or stage >= 15% of the step with a plausible cut.

## §20 RESULT, runtime (job 2385248; prof20.py, results/s20/prof20.json)
| ms/step | b1 tf32 | b4 bf16 | b8 bf16 |
|---|---|---|---|
| full step, wall | 102.0 | 145.3 | 190.7 |
| fwd + bwd | 63.3 | 94.6 | 137.8 |
| SOAP (difference) | 38.7 | 50.7 | 52.9 (28%) |
| GPU idle = wall - summed kernel time | 9.5 | 20.9 | 20.3, only ~3 of it in fwd + bwd |
| launches | 14.9k | 16.1k | 17.7k |
* b8 fwd + bwd: ConvNeXt / upres kernels 100 ms (_cnx_b1 30, _cnx_b2 30, _cnx_fwd 20, _cnx_b3 7), operators 12, partial sums + fills 6.6.
* SOAP: hundreds of tiny per-tensor launches, QR every 10th step (isolated step median 50 ms, max 128). The table profiles only 4 steps, so the
  QR share, and with it SOAP kernel time vs idle time, is approximate. SOAP is off limits by the user's decision; not touched.
* Decode b8 bs 1: 1.47 ms, of which the 7 middle refiner blocks 0.89 (64% of kernel time, 0.13 ms each); nothing else above 9%.

## §20 RESULT, residuals (array 2385249, 7/7; cmp20.py, results/s20)
Gate: 34 of 37 decodes within 0.05 dB; ready b8 120-min s1 / s2 and yacht b8 120-min read 0.06-0.09 low, and every decode is slightly low.
Cause confirmed (probe20.py gate): it is the eager refiner's bf16. With the refiner in tf32 the ready decodes match the log: b8 120 min 31.720 vs 31.724
(bf16 31.666), b8bf 30 min 30.497 vs 30.499 (bf16 30.480). So bf16 refiner DECODING costs 0.02-0.09 dB here, most on the long-trained b8.
| global MSE, dB | ready | jockey | yacht | bosphorus | shake | honey | beauty |
|---|---|---|---|---|---|---|---|
| depth at 30 min (c0f -> b8bf) | 0.50 | 0.35 | 0.17 | 0.73 | 0.09 | 0.03 | 0.14 |
| depth at 120 min (b1 -> b8) | 1.07 | 0.88 | 0.50 | 0.95 | 0.27 | 0.07 | 0.12 |
| 4x training, 1 block | 0.62 | 0.56 | 0.41 | 0.55 | 0.11 | 0.10 | 0.12 |
| 4x training, 8 blocks | 1.19 | 1.09 | 0.74 | 0.77 | 0.29 | 0.15 | 0.10 |
| residual correlation c0f vs b8bf | 0.69 | 0.75 | 0.75 | 0.75 | 0.82 | 0.94 | 0.94 |
* **No localised hotspot** by the fixed thresholds: segment-seam ratio <= 1.13, border <= 1.24, 4x4 phase <= 1.03, worst 1% of blocks <= 11% of the error.
* **Fast and fine**: 61-72% of the b8bf error has a period under 8 frames; 41-76% is above 1/8 cyc/px. Bands below 1/32 cyc/px are reproduced to
  within 1%; above 1/4 cyc/px 48-89% of GT's energy is missing.
* **b8 at 30 min is undertrained on the four videos where depth pays**: 4x time gives 0.74-1.19 dB, most of it at 1/64-1/8 cyc/px (ready, jockey 1.3-2.4 dB
  there) and in the most textured quintile. b1 gets only 0.41-0.62 from the same time.
* **honey, beauty look noise-like**: error flat over structure and motion quintiles, lag-1 correlation 0.05-0.07, two different models agree at 0.94,
  4x training buys 0.10-0.15. Formally they miss the > 0.95 correlation reading (0.94 / 0.935). Shake is in between.
* Seeds of b8 at 120 min correlate 0.70 (ready) / 0.80 (jockey); 0.8-0.9 above 1/8 cyc/px, 0.2-0.5 below 1/32: fine error is systematic.
* **CNN probe: first run INVALID.** 7 of 14 fits had ~0 gain (<= 0.004 dB) on their own TRAINING frames (e.g. ready b8bf -0.0003): the probe collapsed, as twice in
  nika-well §44. No reading from it. Rerun with probe20.py (unit-RMS target, warmup + cosine, clipping, 2 inits), array 2387056.

## §20 RESULT, CNN probe rerun (array 2387056, 7/7 jobs; probe20.py, results/s20/<video>/p20_*.json)
Held-out gain of the probe, dB; a fit counts only if its own train gain is > 0.01 dB. **10 of 28 fits collapsed again** (train gain <= 0.005):
jockey b8bf x2 and c0f x1, beauty all 4, bosphorus c0f x1, yacht c0f x2. The stabilisation did not cure it; cause unknown.
| | ready | bosphorus | honey | shake | jockey | yacht | beauty |
|---|---|---|---|---|---|---|---|
| c0f | 0.650 | 0.498 (1 init) | 0.151 | 0.146 | 0.456 (1 init) | - | - |
| b8bf | 0.481 | 0.391 | 0.124 | 0.093 | - | 0.322 | - |
| b8bf / c0f | 74% | 78% | 82% | 64% | - | - | - |
* Where both inits trained they agree within 0.01 dB.
* By the fixed rule the local pattern REMAINS on ready, bosphorus, honey (>= 70%); shake is between; no video reaches "absorbed" (<= 50%).
  Jockey, yacht, beauty: no reading.
* Not evidence of a structural limit: each probe had ~15 min of its own training on GT, and b8bf is undertrained on ready / bosphorus, where
  4x training gives more (1.19 / 0.77) than the probe (0.48 / 0.39). Whether the b8 120-min residual still holds it was not tested.

## §21 plan (2026-12-26, PRE-REGISTERED): b8bf under the paper's 23 GiB cap, and why Bosphorus loses to HiNeRV
30-min comparison with the camera-ready runs (size 6, psnr_frame, mean of 7): b8bf 35.32, HiNeRV 35.10, paper NIKA 34.45. b8bf wins 4/7;
bosphorus -0.95, ready -0.69, honey -0.10. The paper runs were capped at 23 GiB (NB_MEM_GIB); ours were not and logged 41.7 GiB.
**The 41.7 GiB was data loading, not training**: fit.main holds v, v - mean and vz (3 x 13.9 GiB float32) while z-scoring. Every max_mem_gib
from fit.py on 600-frame UVG is that number.
**A. Cap.** bitrun.py --mem_gib 23 caps the whole process like nb_hook. With the float video, a 2-min smoke hit OOM after epoch 1 (21.2 GiB
allocated in training); step memory follows the largest per-segment group among the 16 random frames. Fix: the video is kept as uint8 and
z-scored per batch, checked bit-identical to fit.py's tensor at load (U8Video). Smoke 2402520 (3 min, bosphorus): 17.9 GiB peak reserved incl.
loading, same speed (26 epochs at 3.00 min; uncapped 26 at 3.02). No change to model, batch or loss. Array 2402620: 7 videos, 30 min, seed 1.
  Reading: the cap costs nothing if |mean delta| vs explore19 b8bf <= 0.05 dB.
**B. Bosphorus.** Hypothesis: 4 hard segments store a nearly static scene 4 times (time-rank fraction 0.18 vs 0.73 on ready, nika-well §27).
nika-well §43 had lpyr [1,2] at +0.57 over seg4 there (6M, 3 seeds), +0.43 with the 1-block refiner; never carried into the deep / fused model.
test21.py: fused == stock on seg4, seg1, lpyr with 8 blocks (output 5e-3, gradients 3-5e-3 relative). Array 2402657, bosphorus, 30 min, cap 23:
lpyr s1, lpyr s2 (5.691M), seg1 s1 (one unsegmented model, 5.754M), seg4 = b8bf s2 (5.732M).
  Reading: segmentation is the problem if mean lpyr - mean seg4 >= +0.30 dB; seg1 near lpyr = sharing alone, seg1 near seg4 = the pyramid matters.
  Gap to close: HiNeRV - b8bf = 0.95 dB.
HiNeRV's own bosphorus error cannot be decoded: the t4_main snapshots and its env were purged from /scratch.

## §21 RESULT (2026-12-26): the cap costs nothing; Bosphorus was losing to its own time segments
Arrays 2402620 and 2402657, all 11 runs reached FINAL at 30.00 min, 0 alloc retries. psnr_frame.
**A. Cap: PASS.** Capped / uncapped (explore19): ready 30.665/30.499, jockey 35.827/35.817, beauty 34.139/34.197, bosphorus 38.222/38.191,
honey 39.583/39.571, shake 37.095/37.093, yacht 31.864/31.858. Mean 35.342 vs 35.318 (+0.024, inside +-0.05). HiNeRV 35.10.
Whole-process peak: 17.9 GiB allocated (loading; 13.1 in training), 19.7 reserved (21.4 on shake). The 17.9 reserved from the 3-min smoke was too low.
**B. Bosphorus, all capped, 1 GPU, 30 min:** seg4 38.222 / 38.296 (mean 38.259); lpyr 38.570 / 38.743 (mean 38.657, +0.40: meets the >= +0.30
reading); seg1 39.021 (1 seed, +0.76 over seg4, +0.36 over lpyr). HiNeRV 39.14. So sharing over time is what matters and the pyramid is not needed:
one unsegmented model closes about 0.76 of the ~0.9 dB gap. Caveat: seg1 also ran more epochs (343 vs ~265 for seg4), so the gain mixes
sharing with speed; parameters differ by 0.4%.

## §21c plan (PRE-REGISTERED): seg1 on all 7 videos
specs21c.jsonl: seg1 b8bf, cap 23, 30 min: bosphorus s2, and yacht, ready, jockey, beauty, honey, shake s1. Compared with the capped seg4 runs above.
  Bosphorus confirmed if the 2-seed seg1 mean - seg4 mean >= +0.50. seg1 becomes the default for all videos if its 7-video mean (s1) beats seg4's
  by >= 0.10 dB; otherwise segmentation is a per-video choice. A video counts as a win or loss only beyond +-0.17 dB (our repeat-run spread).
  Expected from nika-well sec 43 (lpyr): static videos gain, jockey and ready lose.

### §21c interim (2026-12-26): 4 of 7 videos in; beauty, honey, shake crashed at load (wrong data path in specs21c) and are rerunning as array 2404634 (specs21d.jsonl)
seg1 / seg4, capped, s1, 30 min: ready 30.828/30.665 (+0.16), jockey 35.978/35.827 (+0.15), yacht 32.231/31.864 (+0.37), bosphorus 39.021/38.222 (+0.80).
Bosphorus s2: seg1 38.991 vs seg4 38.296. Two-seed means 39.006 vs 38.259 = +0.75: CONFIRMED (bar +0.50). HiNeRV 39.14.
Ready and jockey did NOT lose as expected; both are inside the +-0.17 noise band. seg1 runs ~343 epochs vs 264.

### §21c RESULT (2026-12-26): seg1 beats seg4 on the 7-video mean by +0.25 dB (bar +0.10): PASS, unsegmented is the new default at size 6 / 30 min
psnr_frame, cap 23, 30 min, s1, seg1 / seg4 / (seg1 - HiNeRV): ready 30.828 / 30.665 (-0.362); jockey 35.978 / 35.827 (1.589); yacht 32.231 / 31.864 (1.279); bosphorus 39.021 / 38.222 (-0.116); shake 37.342 / 37.095 (0.975); honey 39.58 / 39.583 (-0.088); beauty 34.186 / 34.139 (0.221).
Mean 35.595 vs 35.342; HiNeRV 35.095 (+0.50), paper NIKA 34.446 (+1.15). Wins beyond +-0.17: bosphorus, yacht, shake. Ties: ready, jockey, beauty, honey. No losses.
Mean curve seg1/seg4/HiNeRV: 5 33.254 32.535 29.513; 10 34.203 33.730 31.362; 15 34.805 34.368 32.786; 20 35.182 34.886 34.150; 25 35.475 35.205 34.957; 30 35.595 35.342 35.095. Reaches HiNeRV's 30-min mean at 18.8 min (seg4 22.9).
Epochs ~343 vs ~264 (shake 689 vs 524), so part of the gain is speed; not separated. Peak 16.3 GiB allocated / 17.0 reserved (seg4 19.7-21.4 reserved).
Decode speed of the seg1 model (ranks 91/73 instead of 48/39) is NOT measured; the 1.49 ms/frame figure is for one seg4 segment.

## §22 plan (2026-12-26, PRE-REGISTERED; user: "adding a sparse head ... additional sparse mixing core or just making the core sparse to size it up"): sparse cores (src/sparsecore.py, explore22.py)
At seg1's size the two Tucker cores are ~80% of all parameters (3 x 91^3 + 2 x 3 x 73^3 = 4.6M of 5.75M), and cost grows as rank^3.
**Step 0, trained cores (CPU, §21c seg1 checkpoints, 7 videos).** Fraction of core energy lost when 10% / 20% of entries are kept:
- In the trained basis: real 0.54-0.56 / 0.34-0.35, spectral 0.65-0.68 / 0.45-0.48 (honey, shake lower). iid Gaussian entries give 0.56 / 0.35 (real)
  and 0.67 / 0.48 (complex). So the trained cores have no sparsity of their own; pruning them has nothing to exploit.
- Rotated to the HOSVD basis (ready, jockey, yacht): 0.40-0.57 / 0.23-0.39; the best dense sub-block of the same size loses 0.70-0.78 / 0.56-0.65.
  Part of that gap is just picking the largest of many entries, so it is not evidence for sparsity by itself.
- Ready / jockey / yacht use most of their rank (effective rank 58-81 of 91 real, 58-70 of 73 spectral). Honey's and shake's spectral cores do not (2-3 in time).
Hence the test is more rank at the same parameter count through a support fixed before training, not magnitude pruning.
**Arms** (30 min, cap 23, b8bf refiner, logmse, everything else = §21c seg1; per-head budgets = the stock heads'):
- ref    dense 91 / 73 (§21c, s1; s2 added on ready and jockey)
- big    dense 150 / 120, NOT matched: the ceiling on what rank can buy at this time budget
- rand   150 / 120 with a random fixed support ("just make the core sparse")
- shell  150 / 120, half of the kept entries a dense leading block, half random outside it (small dense core + sparse core on shared factors)
- blk4   4 smaller dense Tuckers summed, own factors ("additional mixing core"; = one block-diagonal core)
Dropped entries are masked, so SOAP sees the same tensor shape; real parameter counts are in sparse.json. ready, jockey, bosphorus, s1 = 14 runs.
**Readings** (3-video mean of psnr_frame vs ref s1; repeat spread +-0.17 per video):
- big < +0.30: rank is not the bottleneck at 30 min and sparse cores are closed at this size, whatever the other arms do.
- A matched arm PASSES at >= +0.30 with no video below -0.17; then 7 videos and a second seed.
- big passes but no matched arm does: rank helps, these supports do not deliver it; try learned support next.
- rand vs shell vs blk4 differences below 0.17 are ties; prefer blk4, which needs no masking and decodes with plain dense contractions.


## §22 RESULT (2026-12-26; smoke 2411299, array 2411805, 14/14 reached FINAL, no tracebacks; src/cmp22.py): all matched arms FAIL; capacity is worth +2.6 dB
psnr_frame at 30 min, s1. Deltas vs ref s1 (the pre-registered reading):
| arm | params | ready | jockey | bosphorus | mean | epochs |
|---|---|---|---|---|---|---|
| ref s1 / s2 | 5.754M | 30.828 / 30.997 | 35.978 / 36.100 | 39.021 / 38.991 | | ~343 |
| big   | 21.84M | +3.32 | +2.21 | +2.39 | **+2.64** | 330 |
| rand  | 5.754M | -0.04 | -0.02 | -0.20 | -0.09 | 330 |
| shell | 5.754M | -0.12 | -0.10 | -0.18 | -0.13 | 330 |
| blk4  | 5.604M | +0.15 | +0.21 | -0.15 | +0.07 | 309 |
Against the 2-seed ref means: big +2.60, rand -0.13, shell -0.18, blk4 +0.03. No matched arm is near the +0.30 bar.
- The "big" ceiling was badly worded in the plan: it raises rank AND parameters (3.8x). With the count held fixed, the same rank gives nothing, so
  the gain comes from the number of core coefficients, not from rank. Where a fixed budget of coefficients sits barely matters.
- Learned support (the pre-registered next step), checked on big's checkpoints (CPU): keeping the best 21.5% of entries loses 0.32-0.33 (real) /
  0.44-0.47 (spectral) of the core energy, against 0.326 / 0.454 for iid Gaussian. HOSVD basis: 0.21-0.25 / 0.29-0.38. The trained cores show no
  sparsity to learn. Not a proof: they were trained without sparsity pressure. A learned support also costs index bits (~3.5 bits per kept entry
  at this density), which the fixed supports do not.
- Extra capacity is nearly free in training time (330 vs 343 epochs) and memory (~17 GiB).
- Suggested next (NOT run): dense, Gaussian-like cores suit fewer bits per entry, not fewer entries. big's cores at about 2 bits cost about what ref's cost at 8.


## §23 plan (2026-12-27, PRE-REGISTERED; user: "effectively parameter/bit balanced by using bigger dense parts with lower precision? I'm into that"): bigger dense cores at lower precision
**A. Post-hoc (src/quant23.py; no training).** §22's `big` (150 / 120, 21.84M) and the seg1 reference (91 / 73, 5.754M), s1, ready / jockey / bosphorus.
Only the cores change precision. Everything else is fixed in both arms: factors, grids, decoder 8-bit; operators, refiner, 1-D tensors fp16 (§18C recipe).
Core quantizers: fix2..fix8 (fixed length, MSE-optimal step per time slice); ec (uniform step, entropy coded, 16 classes from a separable
magnitude model); ecr (ec after an exact rotation to orthonormal factors + HOSVD core). Real : spectral steps from measured output sensitivity.
Score: psnr_frame on every 5th frame. Bytes: whole model, tables and scales included.
S8 = the reference's total bytes with fix8 cores. For each video, D = big at S8 - reference at S8, each with its best quantizer (interpolated in bytes).
  Readings:
  - mean D >= +0.50 with no video below -0.17: PASS, bigger + coarser wins without any training; go to 7 videos.
  - otherwise post-hoc FAILS, which does not close the idea: noise the network never saw is a lower bound. Then train with the quantizer in the loop (B).
  - The whole curve is reported, because the crossover size (above which big wins) matters as much as D at S8.
  Expectation, written before running: fix2 loses ~12% of core energy, far above the fitted error (~1% of variance at 20 dB zpsnr), so big at 2 bits should
  collapse post-hoc, and the crossover should sit near 4-5 bits per entry.
**B. Quantization-aware training** is planned only after A.

**A RESULT (job 2431270, 3/3 DONE): post-hoc FAILS, as expected.** D at S8 (6.05 MB): ready -2.63, jockey -2.56, bosphorus -2.33. fp32 scores reproduce the
logged ones to 0.03 dB. Post-hoc big overtakes the reference only above ~7.9 MB (D +1.4 / +0.8 / +0.9 at 9 MB). fix2 costs big 5.6 / 4.4 / 4.9 dB.
- The reference does not need 8-bit cores: ec at ~5 bits is 4.2-4.5 MB for ~0.1 dB. S8 is therefore a generous size for it.
- HOSVD rotation (ecr) saves bits only below ~2 bits per entry; at useful quality it is a tie with ec. Closed.

**B plan (PRE-REGISTERED before any run): the quantizer in the training loop, at equal file size.** Every arm is ~6.05 MB as stored (= S8), 30 min, s1, cap 23,
ready / jockey / bosphorus, otherwise identical to §22 (explore23.py; quantizer in sparsecore.py: 2^n uniform levels, step tied to the rms of the time slice,
straight-through gradient):
| arm | ranks real / spec | core entries | bits | quantizer on |
|---|---|---|---|---|
| ref (done) | 91 / 73 | 4.6M | 8 | after training |
| f5 | 105 / 85 | 7.2M | ~5 | after training |
| q4 | 114 / 91 | 9.0M | 4 | from step 1 |
| q2 | 143 / 114 | 17.7M | 2 | from step 1 |
| q2h | 143 / 114 | 17.7M | 2 | second half |
| q1 | 180 / 143 | 35.0M | 1 | from step 1 |
Score (score23.py): cores on their stored grid, everything else quantized too, real bytes, every 5th frame; D vs ref fix8 on the same frames.
  Readings (3-video mean; repeat spread +-0.17 per video):
  - An arm PASSES at mean D >= +0.50 with no video below -0.17; the best passing arm then gets 7 videos.
  - "Bigger and coarser" is supported only if q2 / q2h / q1 beats BOTH q4 and f5 by >= 0.17; if q4 or f5 is best, the gain is from not wasting bits at 8,
    and the optimum is moderate precision.
  - q2 vs q2h beyond 0.17 decides the schedule.
  - Arm bytes must be within 3% of S8, otherwise D is read off the size it really has.

**B RESULT (array 2431650, 15/15 at 30.00 min, no tracebacks; scorer 2431652): f5 PASSES, "bigger and coarser" FAILS.**
D = psnr_frame vs ref fix8 (30.777 / 35.935 / 38.965 at 6.05 MB), fully quantized, real bytes (6.00-6.10 MB, all within 3% of S8):
| arm | core entries, bits | ready | jockey | bosphorus | mean | epochs |
|---|---|---|---|---|---|---|
| **f5** (float training, ec6 afterwards) | 7.2M, ~5 | +0.80 | +0.65 | +0.58 | **+0.68** | 340 |
| q4 | 9.0M, 4 | +0.51 | +0.24 | +0.29 | +0.35 | 340 |
| q1 | 35.0M, 1 | +0.51 | +0.06 | -0.08 | +0.16 | 316 |
| q2 | 17.7M, 2 | +0.30 | +0.13 | +0.02 | +0.15 | 331 |
| q2h | 17.7M, 2 | +0.23 | -0.00 | -0.16 | +0.02 | 331 |
- Bar (+0.50 mean, none below -0.17): only f5 passes. No low-bit arm beats f5 or q4: moderate precision wins, and the gain is from not spending 8 bits.
- The 3-min smoke had the opposite order (q1 / q2 +0.5 over f5): it did not predict 30 min.
- q2 vs q2h: mean difference 0.13, a tie by the rule; no sign that a float start helps.
- fp32 f5 is +0.8 over the fp32 ref with 45% more parameters (8.36M vs 5.754M; an earlier version of this line said 26%, wrong), so f5 is a larger float model stored smartly, not an equal-parameter gain.
- Only this quantizer was tested (rms-tied uniform levels, straight-through, SOAP at the stock lr, on from step 1 or half way). q4 landing below f5 may be
  the training recipe rather than 4 bits as such. A short quantized fine-tune of a float model at 3-4 bits was NOT tested.
- Single seed. Decode speed not measured.
- Lead over ref in training (logged, 3-video mean) at 3 / 9 / 15 / 21 / 30 min: f5 +0.51 / +0.81 / +0.72 / +0.79 / +0.80; q4 +0.75 / +0.73 / +0.51 / +0.43 / +0.33;
  q2 +0.93 / +0.77 / +0.43 / +0.22 / +0.13; q1 +0.64 / +0.63 / +0.34 / +0.28 / +0.14. The quantized arms start ahead and lose their lead as the fit gets finer:
  consistent with a quantization-noise floor in training. q2h, still float, is at +2.4 at 9-12 min and drops to -0.4 when the quantizer turns on.

**§23 effects separated (2026-12-27, from the same scores; no new runs).** 3-video means.
- Storage only, matched parameters (ref, 5.754M, float-trained), loss vs its own fp32: 8-bit -0.03 dB @ 6.05 MB; 6-bit -0.11 @ 4.91; 5-bit -0.29 @ 4.33;
  4-bit -0.83 @ 3.75; 3-bit -2.18 @ 3.18; 2-bit -4.87 @ 2.60; ~5 bits entropy coded (ec_12) -0.12 @ 4.37; ~4.3 bits (ec_10) -0.28 @ 3.98.
- Size only (f5 vs ref, both fp32): +0.79 dB for +45% parameters.
- f5 vs ref, both with their best coder, at equal bytes: +0.68 at 6.0 MB, +0.31 at 5.0, -0.21 at 4.5. The +0.68 is therefore bigger model + efficient
  storage at the 6 MB point, not a general rate gain; below ~4.7 MB the reference is better.
- NOT measured: quantized training at the reference size (any bit width), 8-bit in the loop at any size, a float twin of q4 / q2 / q1.
  So q4 / q2 / q1 mix parameter count, storage precision and the training recipe, and no matched-parameter claim can be made about in-loop training.

**§23C plan (2026-12-27, PRE-REGISTERED before any run; user: "make sure we're not losing psnr at matched params", "a few different effects are getting mixed together"): in-loop quantization at matched parameters.**
Every arm is the reference model (91 / 73, 5.754M); only the cores' precision in training changes (explore23c.py). 30 min, s1, ready / jockey / bosphorus = 12 runs:
c8 / c4 / c3 = 8 / 4 / 3 bits from step 1; c4l = float, then 4 bits for the last 15% of the schedule. Float control = the §21c ref (done).
Trained ref cores are Gaussian (kurtosis 3.00-3.03), so the rms-tied Gaussian-optimal step fits them; 8-bit step 0.0308 rms (computed).
Score: score23.py --arms c8,c4,c3,c4l,ref; everything quantized, real bytes and bpp, dB vs the ref's own fp32. The ref is also put on the identical grid after
training (grid8 / 4 / 3), so in-loop minus grid at the same bits is the training effect alone: same parameters, same quantizer, same bytes.
  Readings (3-video mean; repeat spread +-0.17 per video):
  - c8 vs ref grid8 within 0.17: quantized training is free at 8 bits. Worse than that: the training recipe itself costs PSNR.
  - c4, c3, c4l vs ref grid4 / grid3: >= +0.17 means training at that precision helps at matched parameters.
  - The practical bar is harder: vs the float ref with its best coder (ec) at the SAME bytes, mean >= +0.17 and no video below -0.17. Beating plain 4-bit
    rounding (-0.83 dB) but not this means entropy-coded storage of a float model remains the better recipe.
  - c4 vs c4l beyond 0.17 decides the schedule.


## §24 plan (2026-12-27, PRE-REGISTERED; user: "a full apples-to-apples comparison ... just the same as the paper"): the paper's whole grid, one recipe (src/grid24.py)
Scope: this is the update to Nika. Same cells, seeds, videos, 30-min training clock, memory caps, GPU type and per-frame PSNR as the camera-ready t4 grid.
Bunny 0.75 / 1.5 / 3M x seeds 1, 2, 3 (cap 6.2 GiB) and UVG 3 / 6 / 12M x 7 videos, seed 1 (cap 23 GiB). 30 runs: UVG 6M is §21c's 7, the other 23 are new.
Recipe: §21c everywhere (8-block w64 bf16 refiner, fused kernels, unsegmented, grid ranks 2, logmse, lr 0.01, 5% warmup). Only Tucker ranks change with
size, matched to the paper NIKA's own parameter count in each cell (real / spectral rank, ours vs paper):
| cell | ranks | ours | paper NIKA |
|---|---|---|---|
| Bunny 0.75M | 31 / 25 | 811,607 | 808,412 |
| Bunny 1.5M | 54 / 43 | 1,609,600 | 1,603,624 |
| Bunny 3M | 74 / 60 | 3,200,668 | 3,194,048 |
| UVG 3M | 66 / 54 | 2,890,148 | 2,904,992 |
| UVG 6M | 91 / 73 | 5,753,785 | 5,731,984 |
| UVG 12M | 119 / 95 | 11,445,525 | 11,385,968 |
Frames per step: UVG 16; Bunny 12 (16 runs out of memory under 6.2 GiB; 12 beat 8 by 0.09 / 0.22 dB at 0.75 / 3M in 3-min smokes, seed 1). No per-cell lr search,
whereas the paper reported each cell at the better of two learning rates.
Smoke 2433032: fused == stock at 720p at all three Bunny sizes; peak reserved 4.9 GiB (Bunny, 12 frames), 17.0 GiB (UVG 12M).
Readings: per cell, mean final psnr_frame vs paper NIKA and vs HiNeRV (HiNeRV's own counts are 0.77 / 1.59 / 3.25 and 3.17 / 6.46 / 12.76M, i.e. 10-12% larger than ours
on UVG). A cell is a win or loss beyond +-0.10 dB on the mean, otherwise a tie. All six cells are reported whatever they show.

**§23C RESULT (array 2433046, 12/12 at 30.00 min; scorer 2433047, 3/3): quantized training is free at 8 bits, buys nothing at 4, helps at 3.**
Reference size throughout (5.754M). ready / jockey / bosphorus; float + ec is interpolated linearly in bytes between coder settings:
- c8 fixed8: MB 6.055 bpp 0.0389 | vs float fp32 -0.02 / 0.07 / -0.14  mean -0.030 | vs same grid after training 0.02 / 0.09 / -0.12  mean -0.002 | vs float+ec same bytes NaN / NaN / NaN  mean NaN | bytes saved at same psnr % NaN / NaN / -39.21  mean NaN
- c8 fixed8+ec: MB 5.818 bpp 0.0374 | vs float fp32 -0.02 / 0.07 / -0.14  mean -0.030 | vs same grid after training 0.02 / 0.09 / -0.12  mean -0.002 | vs float+ec same bytes NaN / NaN / NaN  mean NaN | bytes saved at same psnr % NaN / NaN / -33.76  mean NaN
- c4 fixed4: MB 3.759 bpp 0.0242 | vs float fp32 -0.93 / -0.61 / -0.84  mean -0.793 | vs same grid after training 0.03 / -0.02 / 0.09  mean 0.036 | vs float+ec same bytes -0.38 / -0.29 / -0.33  mean -0.335 | bytes saved at same psnr % -7.62 / -8.53 / -6.43  mean -7.526
- c4 fixed4+ec: MB 3.534 bpp 0.0227 | vs float fp32 -0.93 / -0.61 / -0.84  mean -0.793 | vs same grid after training 0.03 / -0.02 / 0.09  mean 0.036 | vs float+ec same bytes -0.06 / -0.08 / 0.01  mean -0.047 | bytes saved at same psnr % -1.22 / -2.18 / 0.10  mean -1.098
- c4l fixed4: MB 3.758 bpp 0.0242 | vs float fp32 -0.88 / -0.73 / -0.91  mean -0.842 | vs same grid after training 0.08 / -0.14 / 0.02  mean -0.012 | vs float+ec same bytes -0.34 / -0.41 / -0.41  mean -0.384 | bytes saved at same psnr % -6.62 / -10.54 / -8.05  mean -8.403
- c4l fixed4+ec: MB 3.542 bpp 0.0228 | vs float fp32 -0.88 / -0.73 / -0.91  mean -0.842 | vs same grid after training 0.08 / -0.14 / 0.02  mean -0.012 | vs float+ec same bytes -0.03 / -0.20 / -0.09  mean -0.106 | bytes saved at same psnr % -0.49 / -4.21 / -1.75  mean -2.152
- c3 fixed3: MB 3.186 bpp 0.0205 | vs float fp32 -1.39 / -1.06 / -1.39  mean -1.283 | vs same grid after training 0.98 / 0.62 / 1.06  mean 0.889 | vs float+ec same bytes 0.27 / 0.04 / 0.28  mean 0.195 | bytes saved at same psnr % 3.39 / 0.64 / 3.25  mean 2.428
- c3 fixed3+ec: MB 3.034 bpp 0.0195 | vs float fp32 -1.39 / -1.06 / -1.39  mean -1.283 | vs same grid after training 0.98 / 0.62 / 1.06  mean 0.889 | vs float+ec same bytes 0.83 / 0.49 / 0.93  mean 0.750 | bytes saved at same psnr % 8.01 / 5.25 / 8.05  mean 7.105
- Pre-registered readings: c8 ties grid8 (recipe costs nothing). c4 and c4l tie grid4 and tie or trail float + ec: no gain. c4 vs c4l is a tie. c3 beats grid3 and
  passes the practical bar (float + ec at the same bytes), but at a quality ~1.3 dB below the float model, and the file saving at equal PSNR is only a few percent.
- Hence q4's +0.35 in §23B came from its extra parameters, not from 4-bit training.
- Not tested: a smaller float model + ec at ~3 MB, the natural competitor of c3 (§23 found smaller models win at smaller files). One seed.

**§23D plan (2026-12-27, PRE-REGISTERED before launch; user: "yeah, go for it"): float size sweep, PSNR vs bpp at one storage recipe.**
Sizes: 2.89M and 11.45M (§24's cells, reused, not rerun), 4.04M (ranks 78 / 63, NEW, 3 runs: sweep23d.py, specs23d.jsonl), 5.75M (§21c ref), 8.36M (§23B f5).
All float-trained, 30 min, s1, ready / jockey / bosphorus. The offer was nine runs; §24 already covers six.
Score: score23.py --arms s3,s4,s12,ref (f5 already scored in §23B); fix3-8, grid8/4/3 and entropy-coded points, whole-model real bytes.
  Readings (3-video mean; repeat spread +-0.17 per video):
  - matched parameters: fp32 PSNR vs parameter count, reported next to the coded PSNR at each size.
  - envelope: best size at each file size, float + ec only, interpolated in bytes inside each curve's measured range, never extrapolated.
  - c3 (5.75M, 3-bit in-loop, 3.03 MB, §23C) vs the best float size at the same bytes: c3 keeps its place only if it leads by >= 0.17;
    behind or tied means low-bit training is dominated by simply training a smaller float model.
Status: launched 2026-12-27: array 2441197 (4.04M x 3), scorer 2441198 (s3, s12), scorer 2441199 (s4, after 2441197). All six §24 runs reused here reached FINAL.


**§24 RESULT (array 2433332, 23/23 COMPLETED at 30.00 min; UVG 6M = §21c's 7): wins all three UVG sizes and Bunny 0.75M vs HiNeRV; loses Bunny 1.5M and 3M.**
Mean final psnr_frame (7 videos / 3 seeds); paper numbers from runs_by_cell_t4_final.json:
| cell | new | paper NIKA | HiNeRV | vs NIKA | vs HiNeRV |
|---|---|---|---|---|---|
| Bunny 0.75M | 38.182 | 37.006 | 37.077 | +1.18 win | +1.11 win |
| Bunny 1.5M | 39.184 | 38.995 | 39.408 | +0.19 win | -0.22 loss |
| Bunny 3M | 40.127 | 40.192 | 41.206 | -0.07 tie | -1.08 loss |
| UVG 3M | 34.612 | 33.464 | 34.204 | +1.15 win | +0.41 win |
| UVG 6M | 35.595 | 34.447 | 35.095 | +1.15 win | +0.50 win |
| UVG 12M | 36.623 | 35.335 | 35.235 | +1.29 win | +1.39 win |
- Ahead of paper NIKA on all 21 UVG runs. Behind HiNeRV by more than 0.10 only on ready (-0.29 / -0.36) and bosphorus (-0.12 / -0.12) at 3M / 6M; none at 12M.
- Mean curve passes HiNeRV's 30-min PSNR at 19.9 / 18.8 / 10.9 min on UVG 3 / 6 / 12M and 14.4 min on Bunny 0.75M.
- Peak reserved 4.9 GiB (Bunny) and 15.2-17.0 GiB (UVG), under both caps. Epochs ~2850 (Bunny), ~340 (UVG; ~690 on shake).
- Bunny gain over paper NIKA shrinks with size: +1.18, +0.19, -0.07. Cause not tested. The paper's NIKA picked lr_mult 0.25 at Bunny 3M (0.866 at the
  smaller sizes) and 16 frames; we ran one lr everywhere and 12 frames.
- Page: results/artifact24/index.html; run data: results/artifact24/runs24.json.

**§23D RESULT (2026-12-27; array 2441197 3/3, scorers 2441198 / 2441199 6/6, no tracebacks): float + ~5-bit entropy coding at the right size is the best recipe at every file size; c3 is dominated.**
3-video means, whole-model bytes; ec6 = the ~5-bit entropy-coded point, bpp over 600 frames:
| params | fp32 | ec6 PSNR | loss | MB | bpp | 8-bit fix8 MB |
|---|---|---|---|---|---|---|
| 2.89M | 33.83 | 33.72 | -0.12 | 2.54 | 0.0164 | 3.20 |
| 4.04M | 34.61 | 34.48 | -0.13 | 3.28 | 0.0211 | 4.35 |
| 5.75M | 35.25 | 35.13 | -0.13 | 4.37 | 0.0281 | 6.05 |
| 8.36M | 36.05 | 35.90 | -0.15 | 6.02 | 0.0387 | not scored |
| 11.45M | 36.60 | 36.46 | -0.13 | 7.97 | 0.0512 | 11.74 |
- c3 + ec (3.03 MB) vs 4.04M float + ec at equal bytes: -0.29 / -0.32 / -0.39, mean -0.33. Pre-registered reading: 3-bit training is dominated by a smaller float model.
- Envelope: 2.5 MB 2.89M (33.68 vs 32.96 for 4.04M); 3.0 MB 4.04M (34.27 vs ref 33.10); 4.5 MB 5.75M (35.15 vs 34.93 for f5); 5.5 MB f5 (35.76 vs 35.23 for 11.45M);
  6.0 MB f5 (35.90 vs 35.76 for 11.45M). Growing the model and storing it coarsely loses: pick the size, then ~5 bits.
- One seed; decode speed not measured.


## §25 plan (2026-12-28, PRE-REGISTERED before launch; user: "go ahead and tune ... the scaling relative to hinerv seems different between bunny and uvg ... Maybe bc bunny has a super static background?")
Known before launch: per size doubling ours gains +1.00 / +0.94 dB on Bunny and +0.98 / +1.03 on UVG (same everywhere); HiNeRV gains +2.33 / +1.80 on Bunny and +0.89 / +0.14 on UVG.
So the difference sits in HiNeRV. In 30 min HiNeRV makes 764 / 541 / 344 passes on Bunny, 52 / 38 on UVG 3M / 6M (600 frames); its published schedule is 300.
Static (static25.py, luma, 8x8 blocks, 132 frames, share of blocks with temporal std < 2/255): bunny 0.04 (slow pan), ready 0.00, jockey 0.00, yacht 0.03, bosphorus 0.13,
honey 0.30, beauty 0.35, shake 0.44. Within UVG the change of our lead 3M -> 12M is smaller on stiller videos (rank corr -0.79, n = 7).
Paper NIKA at Bunny 3M: lr_mult 0.25 -> 40.192, 1.0 -> 40.187, i.e. no lr sensitivity there.
Arms (30 min, probe25.py / hin25.py):
- A lr: Bunny 3M, lr 0.005 / 0.0025 / 0.00125 x seeds 1-3 (ref 0.01: 40.127). Matters if mean gain >= 0.10.
- B capacity, matched ~3.19M, seed 1: lat8 (8 latent channels per head, channel rank 6), deep16 (16 refiner blocks), seg4 (4 segments, shared refiner). Matters if >= 0.20 over ref seed 1.
- C clip shape: jockey / bosphorus / shake cut to Bunny's shape (720 x 1280 centre crop, first 132 frames), 0.75M and 3M, ours and HiNeRV, seed 1.
  D = lead(3M) - lead(0.75M); Bunny: -2.19. If D is clearly negative (<= -1) on all three, clip shape (passes, parameters per pixel) explains the flip, not Bunny's content.
  If D ~ 0 or positive on jockey and negative on shake / bosphorus, content (stillness) explains it. HiNeRV Bunny 0.75M / 3M seed 1 rerun = anchor (paper 37.06 / 41.2).
- D regions: per-block error of ours and HiNeRV on Bunny split by temporal activity: is HiNeRV's 3M lead in the still blocks?
HiNeRV runs in the nika_bitnodes env (same torch 2.7.1; the paper's env was purged) with deepspeed / torchac stubbed, both unused in training.

**§25 RESULT part 1 (2026-12-28; arrays 2455138, 2455238, 2455493: 26/26 with FINAL lines, ours at 30.00 min; regions job 2456737).**
Anchors: HiNeRV rerun Bunny 0.75M 37.066 (paper seed 1 37.06), 3M 41.217 (~41.2).
- A lr (Bunny 3M, 3 seeds, ref 0.01 = 40.127): 0.005 39.972, 0.0025 39.837, 0.00125 39.632. Lower is worse, monotonically; keep 0.01. Higher lr not tried.
- B capacity (seed 1, ref 40.077): lat8 40.248 (+0.17, below the 0.20 bar), deep16 40.524 (+0.45), seg4 40.516 (+0.44). deep16 ran 8 frames/step, not 12 (12 OOMs under 6.2 GiB).
- C clip shape (seed 1), ours / HiNeRV:
| clip | 0.75M | 3M | lead 0.75M | lead 3M | D | D full-size 3M -> 12M (other shape, same 4x) |
|---|---|---|---|---|---|---|
| jockey | 37.195 / 36.889 | 39.073 / 39.429 | +0.31 | -0.36 | -0.66 | +2.55 |
| bosphorus | 38.181 / 38.016 | 40.839 / 41.237 | +0.16 | -0.40 | -0.56 | +0.67 |
| shake | 32.869 / 31.756 | 36.466 / 35.124 | +1.11 | +1.34 | +0.23 | +0.08 |
| bunny (s1) | 38.181 / 37.066 | 40.077 / 41.217 | +1.12 | -1.14 | -2.26 | n/a |
  Neither pre-registered outcome is met (D <= -1 on none; the stillest clip, shake, is the one that does not reverse). Post hoc: shape alone reverses the sign on jockey and
  bosphorus but gives about a quarter of Bunny's swing; the rest is specific to Bunny and unexplained. The crop changes resolution, length and passes together, so these are not separated.
- D regions (Bunny, fifths of blocks by frame-to-frame change, stillest -> most active): lead at 0.75M +0.14 / +0.80 / +1.04 / +1.19 / +1.65; at 3M -2.11 / -1.42 / -1.14 / -0.96 / -0.81;
  swing -2.25 / -2.22 / -2.18 / -2.15 / -2.46. HiNeRV is relatively better in still blocks at BOTH sizes, but the swing with size is the same everywhere: stillness sets an offset, not the scaling.
  (This decode reads 0.03-0.15 dB below eval.json for ours.)

**§25E plan (PRE-REGISTERED before launch):** Bunny 3M, 30 min: deep16 s2-3 (8 frames), seg4 s2-3 (12), both = deep16 + seg4 s1-3 (8 frames, ranks 38, 3,216,920 params), base8 s1 (base model at 8 frames, control for deep16).
Smoke 2456771: fused == stock pass, peak reserved 6.18 GiB (cap 6.2), decode ms/frame base 2.34, deep16 3.09, seg4 2.35, both 3.07.
Readings: an arm is real if its 3-seed mean beats 40.127 by >= 0.20. both is worth its complexity only if it beats the better single arm by >= 0.15. deep16's gain is depth, not batch size, only if base8 s1 < 40.277. HiNeRV 41.206 is the target.
Selection caveat: the arms were picked on Bunny 3M seed 1; nothing here says they help on UVG or at other sizes.

**§25E RESULT (2026-12-28; array 2456907, 8/8 FINAL at 30.00 min, no tracebacks, all under the 6.2 GiB cap):** both changes hold on 3 seeds and mostly add up; Bunny 3M still trails HiNeRV.
| arm (Bunny 3M) | s1 | s2 | s3 | mean | vs base 40.127 | vs HiNeRV 41.206 |
|---|---|---|---|---|---|---|
| deep16 (8 frames) | 40.524 | 40.500 | 40.526 | 40.517 | +0.39 | -0.69 |
| seg4 | 40.516 | 40.491 | 40.513 | 40.507 | +0.38 | -0.70 |
| both (8 frames) | 40.810 | 40.683 | 40.827 | 40.773 | +0.65 | -0.43 |
| base8 (control) | 40.049 | | | | -0.03 vs base s1 | |
- Pre-registered: both arms real (>= 0.20); both beats the better single arm by +0.26 (bar 0.15), so it earns its complexity; base8 < 40.277, so deep16's gain is depth, not batch size.
- both vs paper NIKA (40.192): +0.58. Peak reserved up to 6.195 of 6.2 GiB: no headroom. Decode 3.07 vs 2.34 ms/frame. 3,216,920 params (base 3,200,668, HiNeRV 3,249,819).
- Tested only on Bunny 3M, where it was also selected. UVG and Bunny 0.75M / 1.5M not run.

**§25F plan (2026-12-28, PRE-REGISTERED before launch; user: "sure?" to 13 runs = deep16 on UVG 6M x 7 + both on Bunny 0.75 / 1.5M x 3).**
Changed before launch: both and seg4 do NOT fit the smaller Bunny sizes at matched parameters. With the core at rank 8 the counts are seg4 1,494,064, both 1,785,392, deep16 890,012, against targets
808,412 (0.75M) and 1,603,624 (1.5M). seg4 at 1.5M would leave rank 15. So the 6 "both" runs are dropped and deep16 at 1.5M (ranks 47/38, 1,583,007) x 3 seeds is run instead; 0.75M keeps the 8-block model.
Runs (30 min): UVG 6M deep16, unsegmented, ranks 89/71, 5,705,515 params (ref 5,753,785), 16 frames/step as in the ref, cap 23, s1, 7 videos; Bunny 1.5M deep16, 8 frames/step, cap 6.2, s1-3.
Smoke 2465562 (jockey, 3 min): peak reserved 22.08 GiB at 16 frames.
Readings: UVG: deep16 replaces the 8-block refiner if the 7-video mean beats 35.595 by >= 0.10 (HiNeRV 35.095); a video wins or loses only beyond +-0.17. Bunny 1.5M: wins if the mean beats 39.184 by >= 0.10; HiNeRV 39.408.

**§25F RESULT (2026-12-28; array 2465923, 10/10 FINAL at 30.00 min, no errors, under both caps):** deep16 wins on Bunny 1.5M and MISSES its bar on UVG 6M.
- UVG 6M, deep16 / 8-block ref / diff: ready 31.241 / 30.828 (+0.41), jockey 36.052 / 35.978 (+0.07), yacht 32.133 / 32.231 (-0.10), bosphorus 39.081 / 39.021 (+0.06), beauty 34.152 / 34.186 (-0.03),
  honey 39.595 / 39.580 (+0.02), shake 37.277 / 37.342 (-0.07). Mean 35.647 vs 35.595 = +0.05 (bar +0.10): the 8-block refiner stays. Only ready moves beyond +-0.17. HiNeRV 35.095.
  210 epochs vs ~343 for the ref; deep16 trails for most of the run on most videos and only catches up late. Peak reserved 22.08 GiB of 23.
- Bunny 1.5M, deep16: 39.606 / 39.580 / 39.488, mean 39.558 vs base 39.184 (+0.37) and HiNeRV 39.408 (+0.15): the cell goes from loss to win.
- Settings now differ by cell: 8 blocks (Bunny 0.75M, UVG), 16 blocks (Bunny 1.5M), 16 blocks + 4 segments (Bunny 3M). These were chosen on the reported clips themselves, no held-out video: disclose.
- Not run: deep16 at UVG 3M / 12M.

**Decision (2026-12-31): no per-size or per-video tuning; the reference stays the single §21c / §24 recipe** (8-block w64 bf16 refiner, one segment, lr 0.01; only Tucker ranks change with size).
The §25 arms (deep16, seg4, both, lat8) are kept as findings, not adopted: settings picked per cell on the reported clips are not general. The reported grid is §24's: ahead of HiNeRV on
UVG 3 / 6 / 12M and Bunny 0.75M, behind on Bunny 1.5M (-0.22) and 3M (-1.08).
