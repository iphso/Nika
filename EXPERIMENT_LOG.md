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
