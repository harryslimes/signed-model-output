# qwen-toy: a tiny trained Qwen3.5 and its integer model, in FlashProve's conventions

A fast test bed for one question: can Qwen3.5's layer types, above all Gated DeltaNet, be written
as an integer model in FlashProve's style (`FlashProve/docs/model.md`) with good fidelity? No proof
is made here. The integer model's spec is [INTEGER_MODEL.md](INTEGER_MODEL.md).

## Results in short

- Toy: 4.44 M parameters, Qwen3.5 text architecture (3 Gated DeltaNet + 1 gated attention layers),
  trained 10 minutes on TinyStories with Transformers' own Qwen3.5 code (val loss 1.76). It writes
  coherent stories (`ckpt/samples.txt`).
- Float reference (`float_ref.py`, float64, recurrent delta rule) against Transformers (chunked delta
  rule): largest logit difference 1.7e-5 against float32, 6.6e-6 against float64, on 16 held-out
  windows (logits up to 23.6), same argmax everywhere.
- Integer model against float reference, 256 held-out windows of 64 tokens (n = 16,384 positions):

  | variant | top-1 agreement | at float margin >= 0.5 | mean KL(float, int) |
  |---|---|---|---|
  | FlashProve's own tables everywhere (Ts: key 2^-8, output 2^-6) | 97.10% | 99.93% | 4.7e-3 |
  | fitted SiLU tables after the conv only | 99.63% | 100% | 7.6e-5 |
  | fitted SiLU tables at every SiLU site ("fine_all") | **99.77%** | 100% | 2.2e-5 |

  With fitted tables the 37 disagreements all sit at float near-ties (margin <= 0.033 between the best
  two float logits). No range condition failed in any window. Over 32 windows of 512 tokens (8 times
  the calibrated window): 99.68%, no failed condition, no drift by position.
- Worst site: the SiLU after the causal conv, read through FlashProve's Ts. The post-conv activations
  are small (median |SiLU| 0.02 to 0.06; v's largest 0.56 to 0.75), so Ts's output step of 1/64 and
  key step of 1/256 lose most of their bits: relative error 12% at the first layer's v, 19% at the recurrence output. Fitting the
  table's key and output exponents to the site (a new table, same lookup) removes it. This matches
  wakesync's finding that FlashProve's SiLU table is what costs its integer Qwen MLP fidelity.
- The DeltaNet state needs about 16 bits of magnitude: 2^16 or more gives 99.8%, 2^12 99.5%, 2^10
  98.3%, 2^8 92.4%; the loss grows with position (at 2^8: 99.3% at positions 0-7, 88.6% at 56-63).
- The decay: a per-head committed table and a factored public-table form (softplus table, integer
  multiply, fine exp table) both give 99.8% here. The toy's decays stay below 0.998, so it does not
  stress the long-memory heads where wakesync found only per-head tables meet their bar.

## The toy and its deviations from Qwen3.5-0.8B

`toy_config.py`. Every operation of the 0.8B's text model is kept: zero-centred RMSNorms (gain
1 + w), Gated DeltaNet (fused qkv projection, causal depthwise conv1d of kernel 4 with SiLU, L2-normed
q and k, the 1/sqrt(dk) query scale, beta = sigmoid, decay exp(-A softplus(a + dt_bias)), the gated
delta rule, gated RMSNorm with silu(z), out_proj), gated attention (q and output gate from one
projection, per-head q/k RMSNorm with gains, partial rotary 0.25 with theta 10^7 and rotate-half,
GQA, sigmoid output gate), SwiGLU MLP, tied embeddings, eps 1e-6. No vision, no MTP.

| item | toy | 0.8B | why |
|---|---|---|---|
| width | 256 | 1,024 | minutes of training |
| layers | 4 = 3 GDN + 1 ATT | 24 = 6 x (3 GDN + 1 ATT) | one group of the 3:1 pattern |
| FFN | 896 (3.5 x d) | 3,584 (3.5 x d) | same ratio |
| GDN heads | 2 QK, 4 V, dims 32 | 16 QK, 16 V, dims 128 | 2 V heads per QK head exercises the grouped-value path of the 4B and larger (the 0.8B has 1:1); key_dim/d = 0.25 and value_dim/d = 0.5 against 2 and 2 |
| attention | 4 q, 1 KV, dim 64; q dim = d | 8 q, 2 KV, dim 256; q dim = 2d | same GQA ratio 4; dh = 64 sidesteps the dh = 256 score-bound problem, which the toy therefore does not test |
| rotary | 16 of 64 dims, theta 10^7, mrope_section [3, 3, 2] | 64 of 256, theta 10^7, [11, 11, 10] | same factor 0.25; with text-only positions the mrope sections are inert in both |
| vocabulary | 4,096, byte-level BPE trained on TinyStories, id 0 = `<|endoftext|>` | 248,320 | small tokenizer |
| training context | 128 tokens; windows of 64 for the integer model | 262,144 | short stories |
| precision | trained with bf16 autocast, saved in float32 | bf16 | |

## What is here

| path | what |
|---|---|
| `toy_config.py` | the configuration |
| `prep_data.py` | tokenizer training (`tokenizer/`), `data/train.bin` (230 M tokens of 1 M stories), `data/calib.npy` (64 x 64), `data/heldout.npy` (256 x 64), `data/val.bin` |
| `train.py` | training with `Qwen3_5ForCausalLM`; writes `ckpt/` (weights, config, tokenizer, `train_log.txt`, `train_info.json`, `samples.txt`) |
| `float_ref.py` | the float64 reference; as a script, the comparison with Transformers |
| `integer_model.py` | the integer model (tables, weight conversion, forward pass, range bookkeeping) |
| `INTEGER_MODEL.md` | its spec, in the style of FlashProve's docs/model.md |
| `fit_scales.py` | calibration maxima and the fit of the exponents |
| `measure.py` | integer against float: agreement, per position, margins, KL, range statistics, per-site relative errors, state growth; named variants |
| `test_exact.py` | recomputes the recurrence, a norm and the conv keys with unbounded Python integers |
| `report.py` | prints a summary of a `measure.py` result |
| `run_all.sh` | the one-command loop |
| `results/` | `float_vs_hf.json`, `measure.json` (last run_all), `measure_all.json` (all 18 variants), `measure_long512.json` (32 x 512 tokens) |

## The fast loop

    ./run_all.sh                      # about 20 s: float vs HF, exactness test, fit, default + fine_all on 256 windows
    ./run_all.sh --variants all       # about 90 s: all 18 variants
    .venv/bin/python measure.py --long 512 --n 32 --chunk 8 --variants fine_all,default --out results/measure_long512.json

It retrains nothing. The venv is `.venv` (torch 2.14.1+cu130, transformers 5.24.1, Python 3.12);
the integer and float passes run on the CPU. Retraining: `.venv/bin/python train.py --steps 10000`
(10 minutes on the GB10, under 6 GB of GPU memory; `prep_data.py` first if `data/` is missing).

## Judgment

Integer Gated DeltaNet looks viable at this fidelity. Built from FlashProve's kinds of operations
(12-bit cells, 13-bit weights, rounding shifts, the isqrt norm, table lookups) plus a per-step
rounded state of about 17 to 22 bits, the toy's integer model agrees with the float model on 99.77%
of tokens, every miss is a near-tie, the state stays bounded over 512 tokens, and nothing comes close
to a limb limit except the recurrence output o (0.7 bits of headroom, a wide site fitted with one bit
of headroom). The two things that matter are numerical, not structural: SiLU tables fitted to the
site, and enough state bits. The DeltaNet pieces themselves (L2 norms, gates, decay, recurrence,
gated norm) add errors of 0.1 to 0.8% each.

What this does not show: a 4-layer, 4.4 M toy trained for 10 minutes is not a 24-layer 0.8B. Real
Qwen has heavier activation tails (wakesync saw 17-18% of pre-norm entries beyond the 12-bit class on
Qwen3.8-27B), long-memory decay heads (gamma near 1) where decay precision accumulates, dh = 256
attention, and 18 DeltaNet layers of accumulated rounding. The decisive next measurement is this
same integer model on Qwen3.5-0.8B's real weights.

## Next steps toward a proof (CPU first)

1. Run this integer model on Qwen3.5-0.8B's weights (CPU, float64 reference, the same code with the
   real config) and measure agreement per site; add the per-head decay bar of wakesync's study.
2. Fix the recurrence statement. The per-step rounded form here is the SA-1 design (state entries
   are committed witness, nv dk dv per token and layer). Option P of the proposal (parallel form:
   commit only delta and the causal T x T products) can be added here as a variant to measure its
   fidelity before anyone builds it.
3. Write the recurrence of one head as constraints on the CPU in FlashProve's style: exact
   remainders for the four rq of 6.6, L3 range checks for S and delta, then the conv's shifted-read
   relation and the fitted SiLU tables (a parameterised table family with digests).
4. An a-priori bound for the state for a `cp_commit`-style worst-case check: the plain bound is about
   10.5 bits above the measured maximum (INTEGER_MODEL.md 6.6), so either a sharper argument, wider
   limbs, or a clamp of S (which changes the function and must then be measured here).
5. Then the prover's side: per-layer kinds, conv history and state handoff at window boundaries
   (windows here always start a sequence), dh = 256 attention.

## Not run or not checked

- No proof of anything; no relation, prover or verifier code; no Lean.
- No real Qwen3.5 weights: every number is for the toy, one training run, one seed.
- The integer model runs only on the CPU in Python; no GPU integer path.
- Table digests are not computed; the tables use Python's math library on aarch64, whose correct
  rounding of exp, log1p, cos, sin and pow was not checked.
- No worst-case (`cp_commit`-style) bounds were computed; ranges are measured on 256 + 32 windows only.
- Option P and a clamped state were not implemented.
- The float-vs-Transformers check covers 16 windows; agreement differences between the fitted-table
  variants (99.69% to 99.80%) are within sampling noise (about +-0.1 point; positions in a window are
  correlated).
- Transformers ran its reference PyTorch kernels (`flash-linear-attention` and `causal_conv1d` are not
  installed), in training and in the comparison.
- The weight conversion uses float64 folds, not FlashProve's float32 products, and splits fused
  tensors; it is not FlashProve's converter.
