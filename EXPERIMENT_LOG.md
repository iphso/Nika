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
