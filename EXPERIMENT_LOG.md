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
