# Proposal: proving Qwen3.5-4B and Qwen3.6-35B-A3B inference with FlashProve

Date: 2026-11-26. Desk study only: nothing was built, run, or proved for this document. No GPU was used.

**Goal it serves.** Use FlashProve-style proofs so one agent can check that a message came from a
specific committed model. Development happens on an NVIDIA GB10 (aarch64, 121 GB unified memory).
The target is one RTX 5090 (32 GB VRAM).

**How numbers are marked**

| tag | meaning |
|---|---|
| **[src]** | read from a cited source (config, model card, repository doc, prior-art result) |
| **[calc]** | my exact arithmetic from published config values (script logic given inline) |
| **[scaled]** | scaled from a FlashProve measurement under a stated assumption |
| **[est]** | my judgement or estimate. Low confidence unless stated otherwise |

Effort is in **person-weeks (pw)** for one experienced engineer who already knows sumcheck/lookup
proof systems and CUDA, and who has read FlashProve.

---

## 0. Summary and recommendation

- **Neither model is a loader change.** Both use the same Qwen3.5 hybrid architecture: 3 Gated
  DeltaNet (linear attention) layers to each gated full-attention layer. FlashProve has no relation for
  a recurrent state, a causal convolution, per-head norms, head dimension 256, partial rotary or
  output gates. Qwen3.6-35B-A3B also needs top-8 softmax routing over 256 experts and a gated
  shared expert. FlashProve proves exactly one routed expert with a sigmoid-scaled input.
- **Effort [est]:** Qwen3.5-4B is about **51–111 pw**. Qwen3.6-35B-A3B is about **61–133 pw**. Of
  that, 12–30 pw is a recurrence proof design with no working precedent at real shape inside a GPU
  prover. Confidence is low: treat the upper end as likely. Extending the Lean soundness theorem
  is not included and is not realistic on this timescale.
- **Proof cost is set by the DeltaNet state, not the weights.** If the state is committed per token
  (the prior-art design), the trace of either model is about 1.2–6x Maverick's per 1,024-token
  window, even though the weights are 1–9 % of Maverick's. A parallel, attention-like integer form of
  the recurrence (section 5.2, my proposal and unvalidated) would cut this to about 0.5–0.9x.
- **Better first candidate: Qwen3.5-4B.** It has the same hard core as Qwen3.6, with no top-k
  routing and a 7x smaller commitment, and it fits a 5090 host easily. Nearly all of its work
  transfers to Qwen3.6, which then costs about +10–22 pw.
- **Blunt verdict: both are poor fits for the stated goal compared with a plain dense model.** The
  proof binds a reply to a *commitment ID*, not to "Qwen". A dense Llama 3.2 3B (about 4–10 pw
  [est]) or TinyLlama (already ported publicly) gives exactly the same identity guarantee. It keeps
  every relation inside code paths FlashProve already tests, and proves several times faster.
  Choose Qwen only if the agent's *capability* matters more than a year of proof engineering. If
  a Qwen-family model is required, Qwen3-4B (a plain transformer, about 9–17 pw) is the sensible
  middle ground.

---

## 1. What FlashProve proves, and what that means for this goal

Read from `FlashProve/docs/model.md`, `docs/protocol.md`, `guide/how-it-works.md`,
`guide/what-is-proved.md`, `guide/performance.md` and `docs/format/11-*.md` **[src]**:

- **The proved function.** Model is Llama 4 Maverick's text transformer in integers:
  - 13-bit weights, with norm gains folded into the matrices
  - 12-bit clamped activations
  - RMSNorm without gains
  - GQA softmax attention through the table `EX`, with full-head adjacent-pair rope
  - SwiGLU through the SiLU table `Ts`
  - on MoE layers, one argmax-routed expert with a `Sig`-scaled input, plus a shared expert
  - a window of exactly T = 1,024 tokens
- **Segments.**
  - The proof is cut into feed-forward segments, one per group of `Lam = 2^ll` layers
    (`ll 2`, so 4 layers, at full size). A feed-forward segment covers norms, projections, rope,
    router, FFN and residual.
  - Attention segments cover softmax attention for every layer of the group
    (`docs/format/11-2-feed-forward-segment.md`, `11-3-attention-segment.md`).
  - There is no segment type for anything else.
- **The verifier's standard form** requires routed experts (`verifier/src/vf_common.h:709`,
  clause `routed-experts`). It also requires `H*dh = d`, `dh <= 128` and theta in {1e4, 5e5}
  (wakesync `research/operators/qwen_ops/DH256-ROTARY.md`, rows 2 and 36, citing
  `cp_verify.cpp:520-527` and `vf_common.h:705-706`).
- **Lean soundness** holds for the Lean verifier only, at exact match, at the full-size
  Maverick layout. The model fixes Maverick's dense/MoE alternation and the rotary pattern
  (`rp = 0` where l mod 4 = 3). Outside that, "nothing is claimed and the Lean verifier refuses"
  (`guide/what-is-proved.md`). **Any port, dense ports included, loses the Lean theorem**: the
  TinyLlama port says so explicitly (FlashProve-TinyLlama1.1B `README.md`). What a dense port keeps
  is that its relations are the same tested code paths at other sizes. A Qwen port adds new
  relations whose soundness rests only on new hand-written verifier code.
- **Cost at full size.**
  - One H100 proves a 1,024-token request in 58.8 s at batch 1, and 111 tok/s at batch 24.
  - Serving uses 270 GB of host memory and committing 300 GB.
  - Committing takes about 39 min. A proof is 18.8 MB, and `cp_verify` takes about 21 s on one
    CPU thread.

  (All from `guide/performance.md` **[src]**.)
- **What a proof does not say.** Whose weights they are, or how close the integer model is to the
  float model (`docs/protocol.md` §3). Sampling is not proved: exact match is greedy.
  Clipped-gap acceptance says much less (`guide/how-it-works.md`).

**Consequence for agent identity.**
- The guarantee is "this reply is the greedy output, or within clipped-gap limits, of the integer
  model with commitment ID X".
- Mapping X to "agent A running Qwen-something" needs a trusted registry, whatever the model.
- The model's architecture changes the cost of the guarantee, not its strength.

---

## 2. The two models (re-checked)

Sources **[src]**:
- Qwen3.5-4B:
  [config](https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/config.json) and
  [card](https://huggingface.co/Qwen/Qwen3.5-4B)
- Qwen3.6-35B-A3B. The name exists (HTTP 200, Apache-2.0):
  [config](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/config.json) and
  [card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
- Reference code: `transformers` main `models/qwen3_5/modeling_qwen3_5.py` and
  `models/qwen3_5_moe/modeling_qwen3_5_moe.py` (raw.githubusercontent.com, fetched 2026-11-26)

Local copies are in `third-party/hf-qwen/` and `third-party/transformers-qwen/`.

| | Qwen3.5-4B | Qwen3.6-35B-A3B | FlashProve (Maverick) |
|---|---|---|---|
| class (`model_type`) | `qwen3_5` | `qwen3_5_moe` | `llama4` |
| layers | 32 = 8 x (3 GDN + 1 attn) | 40 = 10 x (3 GDN + 1 attn) | 48 |
| hidden d | 2,560 | 2,048 | 5,120 |
| full attention | 16 q heads, **4** KV heads, **dh 256**, dq = 4,096 != d | 16 q, **2** KV, dh 256, dq = 4,096 != d | 40 q, 8 KV, dh 128, dq = d |
| attention extras | q/k per-head RMSNorm with gain `1+w`; output gate `o * sigmoid(gate)`, gate from a doubled `q_proj` | same | none |
| rope | partial: 64 of 256 dims, rotate-half, theta 10,000,000, interleaved M-RoPE [11,11,10]. For text, equal position streams reduce to 1-D rope | same | full-head, adjacent pairs, theta 500,000, off at l mod 4 = 3 |
| Gated DeltaNet | 16 QK heads, 32 V heads, dk = dv = 128; conv1d kernel 4 + SiLU; q/k L2-norm; beta = sigmoid; decay `exp(-exp(A_log) softplus(a + dt_bias))`; state 128x128 per V head; gated RMSNorm `norm(o)*w*SiLU(z)` | identical head config | none |
| FFN | dense SwiGLU, f = 9,216 | MoE in **every** layer: **256 experts, top-8**, expert f = 512, + 1 shared expert (f = 512) with gate `sigmoid(x W_sg)` | alternating dense f = 16,384 / MoE 128 experts top-1 + shared |
| router | none | softmax over 256 logits, top-8, renormalized over the 8, weights scale expert *outputs* (`Qwen3_5MoeTopKRouter`) | argmax, `Sig(logit)` scales the expert *input* |
| norm | RMSNorm, zero-centred gain `1+w`, eps 1e-6 | same | RMSNorm, gains folded |
| vocab, embeddings | 248,320, **tied** | 248,320, untied | 202,048, untied |
| extras | ViT (24 layers), 1 MTP layer | ViT (27 layers), 1 MTP layer | none in model |
| context | 262,144 native | 262,144 native | window T = 1,024 |

**Parameter counts [calc]** (text decoder plus embedding and head, from the config shapes):

| | Qwen3.5-4B | Qwen3.6-35B-A3B | Llama 3.2 3B (for comparison) |
|---|---|---|---|
| decoder matrices | 3.57 B (GDN layer 42.1 M, attn layer 36.7 M, MLP 70.8 M) | 33.64 B (GDN 33.7 M, attn 27.3 M, MoE block 809 M per layer) | 2.82 B |
| embedding / head | 0.636 B tied | 0.509 B + 0.509 B | 0.394 B tied |
| **committed entries** (FlashProve commits Emb and Wh separately) | **4.84 B** (0.012x Maverick's 400.7 B) | **34.66 B** (0.087x) | 3.61 B |
| matrix MACs per token | 4.21 B (0.26x Maverick's 16.1 B) | 2.95 B at top-8 (0.18x); 2.07 B if top-1 | 3.21 B |

Maverick's 400.7 B committed set and 16.1 B MACs/token come from wakesync's count
(`research/ports/qwen3.8-27b/FEASIBILITY.md` §3) **[src]**.

---

## 3. Architecture diff: Qwen3.5-4B against `docs/model.md`

Columns:
- **IM**: integer model definition (`docs/model.md`, `integer_model/model.py`)
- **GPU**: CUDA prover (`prover/`)
- **VF**: C++ verifier (`verifier/src/`)
- **PF**: parameter, scale, layout and table files (`policy.txt`, `KL.bin`, `layout.txt`, digests)
- **Lean**: is the operation still covered? (Section 1 says the theorem is lost for any new
  configuration. This column says what kind of statement would be missing.)

| # | Qwen operation | FlashProve today | IM | GPU | VF | PF | Lean |
|---|---|---|---|---|---|---|---|
| 1 | Tensor loading; gains `1+w`; q/gate interleave in `q_proj`; tied embedding | GGUF reader; gains folded by constants valid **only** for d = 5,120, dh = 128 (§11.3) | §11 conversion rule for Qwen tensor names; gain = `1+w` folds like a gain | generalise `c_0` constants and tensor map in `cp_prove`/`cp_commit` | none (the conversion is not proved) | `wsums.txt`, `fold.txt` | conversion was never covered |
| 2 | Dense FFN in every layer (NE = 0) | `model.md` allows NE = 0. The standard form and `routed-experts` demand NE > 0. The prover's parameter reader refuses dense digest lines (wakesync `docs/qwen-port.md`) | either admit NE = 0, or pad: real FFN as the shared expert plus zero routed experts (FlashProve-L4's trick, `docs/RESOURCE-ASSESSMENT.md`) | padding: none; NE = 0: reader and kernels | padding: none; NE = 0: standard-form clause | padded GGUF or new lines | operations unchanged |
| 3 | 3:1 hybrid schedule, two mixer types per group | every layer has the same attention; one attention segment per group of `2^ll` layers | per-layer `kind` (GDN or attn) | segment dispatch per layer type | planner, segment sequence, layout tests (`vf_segments.inc`, `vf_layers_plan.inc`) | new KL.bin word or policy line; new layout | new model shape |
| 4 | dh = 256 attention | `Smax = dh*2047^2` breaks N4 (`< 2^32`); softmax table needs kFD = 17; the shared lookup forest caps k at 16 (`vf_lookup_argument.h:94-104`, `prover/common/parameter_file.h:339`). Source: wakesync `DH256-ROTARY.md` §2 | none (same function) | wider key radix, kFD 17 in the forest | new score layout (radix 33/34) with its own no-wrap argument, or a q/k clamp of 1,665 (changes the function) | `af_profile` line, larger KFD table | **new** packed-digit argument with no proof |
| 5 | dq = 4,096 != d = 2,560 | `H*dh = d` required | none | lift the prover gate | wakesync PR #199 already lifts it on the verifier side (planning only) | none | shape outside scope |
| 6 | Partial rope: 64 of 256, rotate-half, theta 1e7 | `rp` in {0, 1}; adjacent pairs; tables and tie analysis only for theta in {1e4, 5e5}, dh <= 128 | new `rp = 2`: pairs (j, j+32), identity on the other 192 dims | rotary in the q/k projection claim | `vf_layers_check.inc:894-920`, `rotaryServed` | new `trope` preimage and pinned table (wakesync proposes a libm-free Q256 generator) | new table, no tie proof |
| 7 | q/k per-head RMSNorm with gain | only the d-wide gainless norm | new norm site per head (256 wide); per-channel gain cannot be folded into Wq because the norm divides first, and the rope after it mixes channel pairs with different gains | new kernel and cells (isqrt, quotient, digits) | new norm claims at a new placement | KL.bin exponents per site | **new operation** |
| 8 | Attention output gate `o * sigmoid(g)` | `Sig` table exists (router only); `o` not clamped | `gw = rq(a W_gate)`, `sg = Sig[...]`, `o' = rq(o * sg)` | new cells and a product relation | new lookup and product claims | shifts | **new operation** |
| 9 | GDN input projections (`qkv` 8,192, `z` 4,096, `a`, `b` 32 each) | matrix products with rounding | same pattern, new matrices | reuse matmul machinery | new weight-claim shapes | new tensors in the table layout (§11.5) | new shape |
| 10 | Causal depthwise conv1d, kernel 4, then SiLU | **no cross-position op** except attention | 4-tap per-channel filter over t-3..t, zero left padding, then `Ts` | shifted reads of a committed tensor | shift-polynomial sumcheck relation | taps are committed weights (8,192 x 4) | **new operation** |
| 11 | q/k L2 norm per head; scale 1/sqrt(128) | none | isqrt-based norm over 128 (same machinery as #7) | as #7 | as #7 | as #7 | **new** |
| 12 | beta = sigmoid(b); decay `exp(-exp(A_log) softplus(a+dt_bias))` | `Sig` only | new tables. Wakesync found that only a **per-head direct table** meets its decay-error bar (U4 PASS; U1–U3 FAIL), and that table is weight-dependent | table build and lookups | new table identities; a committed (not public) table if per-head | table digests | **new** |
| 13 | **Recurrence** `S <- g S; delta = beta (v - S^T k); S <- S + k delta^T; o = S^T q`, 32 heads x 128 x 128, over T steps | nothing: the relation has no state between positions except attention's causal sums | integer semantics: per-step rounding, state format, range conditions (section 5) | sequential scan, state commitment, new layouts | **new sub-proof type** | new layout groups | **new, needs new proof design** |
| 14 | Gated RMSNorm `norm(o)*w*SiLU(z)`, then `out_proj` | norm, SiLU and products exist at other sites | per-head norm, `Ts[z]`, product; gain `w` folds into `out_proj` | new cells | new claims | shifts | **new placement** |
| 15 | Range / worst-case bounds | `cp_commit` bounds every range condition from weights and scales (`scales/worst-case-bounds.md`, argued, not proved) | new conditions per new op; the state has no a-priori bound beyond linear growth (`||S_t|| <= t max||v||` per FlashProve-Next `specs/04-completeness.md`), so it exceeds the 2^18 smallness bound and needs multi-limb cells or clamps | multi-limb cells | no-overflow tests per relation | | **new** bound arguments |
| 16 | Vision encoder, MTP head | absent | drop (text-only) | none | none | none | not applicable |
| 17 | Vocab 248,320 | V = 202,048 | none | head size | passes `prover-only-V` (wakesync FEASIBILITY §2) | V line | shape only |

## 4. Additional diff for Qwen3.6-35B-A3B

Everything in section 3 applies except row 2. On top of that:

| # | Qwen3.6 operation | FlashProve today | Change (IM / GPU / VF / PF) | Lean |
|---|---|---|---|---|
| 18 | **Top-8 of 256** expert choice | argmax: one expert, ties to the lowest index | **IM:** a defined integer top-k with a tie rule. **VF:** prove the selection, for example by committing a threshold `tau` per token-layer and proving `lr[e] >= tau` for the 8 chosen, `lr[e] < tau` (or `= tau` with a larger index) for the other 248, and a count of exactly 8, all by lookups. **GPU:** generalise the routed-expert machinery (`prover/weights_blocks/experts.cuh`, weight claims, layout) from 1 to 8 experts per token | new |
| 19 | Softmax over the chosen 8, renormalized | `Sig(lr)` | softmax restricted to the 8 = `EX[(m - l_e) >> sh] / sum`. Reuse the attention segment's EX table and rounded division (`model.md` §6 step 4) in a new place | new |
| 20 | Weights scale expert **outputs** | `sc` scales the routed expert's **input** | scale the up projection instead: `u' = rq(w_e * u)`. Exact in reals, because the down projection is linear in `s*u`. Adds fe = 512 cells per expert per token | new |
| 21 | Shared expert gate `sigmoid(x W_sg)` | shared expert ungated | 1-column matrix, `Sig` lookup, scale the shared `u` as in #20 | new |
| 22 | MoE in every layer | MoE on odd layers only | schedule change (part of row 3) | new shape |
| 23 | 34.7 B committed entries; 10,240 expert tensors of 512 x 2,048 | Q4_K/Q5_K expert blocks; rows a multiple of 256 and 4 | fits the block rules (2,048 and 512 are multiples of 256). Memory planning (section 7) | none |

**Why not prove top-1 instead of top-8?** It is a different model. Keeping only the top expert
with weight 1 drops most of the routed output in every layer, and the reply would diverge from the
released model almost at once [est]. It would only make sense with a retrained or distilled top-1
model, which is no longer "Qwen3.6". Top-8 is not the expensive part anyway: routing is a few
thousand cells per token, while the DeltaNet state is millions (section 7).

---

## 5. The hard part: the DeltaNet recurrence

### 5.1 Prior art (wakesync/flashprove, read at `cdf78449`, 2026-11-21) [src]

Wakesync studied **Qwen3.8-27B**, which uses the same `qwen3_5` code path and the same DeltaNet head
type: 48 V heads there, against 32 here. Their ledger is `CLAIMS.md` and
`research/results.yaml`, and their status page is `docs/qwen-port.md`. **No end-to-end proof
of any real Qwen model exists there.** All results are measured and unreplicated:

- **One head at real shape (128 x 128), synthetic, CPU, toy security.**
  - M1 (PR #47): 10/10 honest proofs accepted. Under heavy-tailed values, delta reached
    422,167 > 2^18, so it failed its range test.
  - M1b (PR #63): adding a range/lookup check made it pass: prove 39 s, verify 7 s, 25 MB, at
    T = 4.
  - A two-lookup build (PR #73): 13.7 s prove; the 16-token head took 88 s to prove.
  - Research security only (10-bit target, toy coins).
- **State commitment** (`research/operators/qwen_state_commit/README.md`):
  - Recommends strategy SA: the state committed at chunk boundaries (C = 64), intra-chunk
    states as committed witness.
  - The low-rank chunked form (SB) failed its drift and range tests, and no sound lowering was
    found.
  - The handoff was tested with public boundary states at D = 32. An in-proof hidden-root handoff
    exists as a separate prototype (PR #123), where hashing takes 88.7 % of the columns.
- **M3 design** (`research/operators/qwen_m3/README.md`): committed-weight proofs of one head are
  designed and counted, not built. One head reads 3.3 M committed weights; a 16-token head counts
  1.78 M product columns.
- **Integer arithmetic against real weights** (Qwen3.8-27B):
  - DeltaNet heads alone in integers (XS18/XS20): **99.9 % top-1** agreement with float64
    (PASS).
  - FlashProve's integer MLP rules in every layer: **97.4 % top-1, KL max 1.92 nats (FAIL)**.
    The SiLU table's domain is the cause: with exact SiLU it is 99.93 %
    (`qwen-mlp-stage-attribution-201`).
  - Pre-norm outputs exceed the 12-bit activation class on about 17–18 % of entries
    (`qwen-norm-class-148`).
  - Upstream integer attention meets the per-head bar on 13 of 16 full-attention layers.
  - Decay tables: only a per-head direct table passes.
- **Cost:** wakesync's own model gives a "conditional" 42.5 GPU-s per 1,000 window tokens for
  27 B, extrapolated with no Qwen proof (`plain-inference-baseline-7`). Full-model fit on one GPU is
  "unknown".

FlashProve-Next (`s-JoL/FlashProve-Next`, v1.0.0) is a different design. It spot-checks
float operators against tolerances; it does not prove an exact integer model. It reports Qwen3-0.6B
and Qwen3-4B reply proofs: 4B in 160 s of GPU prove time on an RTX 6000D, 58 GiB RAM. Its own spec
marks the chunked linear-attention scan **[Open]** (`specs/06-tolerance-and-cheats.md`, row Scan).
It is not a drop-in for FlashProve, but it is an alternative route (section 8).

### 5.2 Design options

| option | committed witness per GDN layer per 1,024-token window (Qwen3.5-4B, 32 V heads) [calc] | status |
|---|---|---|
| **SA-1**: every per-token state committed, per-step rounding | 32 x 16,384 x 1,024 = **537 M state cells**, times 1–6 cells each for remainders and digits (wakesync counts 6.1 product columns per state cell after lookups, PR #66) | prototyped on CPU at T <= 16 (wakesync) |
| **SA-C**: state committed at chunk boundaries (C = 64), intra-chunk states still witnessed inside chunk proofs | the boundary saving is small if intra-chunk states are still committed cells; the gain is in handoff structure, not volume | prototyped with public boundaries at D = 32 |
| **P (my proposal, unvalidated)**: define the integer GDN by its *parallel form*. Commit only the per-token deltas `delta_t` (128 per head) and causal T x T matrices `A_tj = rq(gamma_tj (k_t . k_j))` and `B_tj = rq(gamma_tj (q_t . k_j))`, where `gamma_tj = EX'[G_t - G_j]` with `G` the cumulative log-decay. Then `delta_t = rq(beta_t (v_t - sum_{j<t} A_tj delta_j))` and `o_t = rq(sum_{j<=t} B_tj delta_j)` | per head 2 x T^2/2 = 1.05 M; per layer **34 M** entries, times about 3 cells each. That is **about 16x less than SA-1** (the ratio is dk*dv/T = 16 at T = 1,024) and the same order as one Maverick attention segment (40 heads x T^2/2) | not built anywhere |

Option P reuses the attention segment's pattern almost one to one:
- inner products of committed rows
- an exponential table read at a difference (`EX[m - s]` becomes `EX'[G_t - G_j]`)
- a causal mask
- weighted sums with rounded results

What is new:
- `delta` appears on both sides (a triangular system). A relation can check this even though the
  prover computes it sequentially.
- A defined integer rounding pattern. The state is never rounded, only `delta`, `A` and `B`.

Its risks:
- Its rounding errors differ from the recurrent float kernel, so fidelity must be measured. In
  exact arithmetic it is the same function.
- The terms of `sum A delta` need range bounds over up to 1,024 terms in a 64-bit field.

It is the most promising simplification I found, and it is a research item, not a plan.

---

## 6. Effort estimate

"Known engineering" means the pattern exists in FlashProve and needs new placement, shapes and
tests. "New proof design" means a relation, soundness argument or bound with no precedent in the
prover.

### 6.1 Items shared by both models

| id | item | kind | pw [est] | confidence |
|---|---|---|---|---|
| S1 | Text-only conversion: Qwen tensor map, `1+w` gains, q/gate split, generalised `c_0`, tied Emb/Wh; drop ViT and MTP; client rejects image/video tokens | known | 1–3 | medium |
| S2 | Hybrid schedule: per-layer mixer kind, 3+1 groups (`Lam = 4` fits the pattern exactly), planner, segment sequence, layout, KL.bin | known | 3–6 | medium |
| S3a | dh = 256 score layout: radix 33/34, kFD 17, lookup forest cap, in prover **and** verifier, with its own no-wrap argument | known, delicate | 3–6 | low–medium |
| S3b | dq != d on the prover side (the verifier side exists as wakesync PR #199) | known | 1–2 | medium |
| S3c | Partial rotary `rp = 2` (rotate-half, R = 64, theta 1e7), pinned table, digest, tie analysis | known | 2–4 | medium |
| S3d | Per-head RMSNorm (q/k) with unfoldable gains; shares machinery with S4b | known pattern, new site | 3–5 | medium |
| S3e | Attention output gate (`Sig` and product) | known | 1–3 | medium |
| S4a | Causal conv1d (kernel 4) + SiLU: first cross-position op in a feed-forward segment | new relation, standard technique | 3–5 | medium |
| S4b | q/k L2 norm per head | known pattern | 1–2 | medium |
| S4c | beta and decay tables. The per-head direct decay table is weight-dependent, so it must be committed or tied to committed `A_log`/`dt_bias` | partly new | 3–6 | low |
| S4d | Gated RMSNorm with SiLU(z), `out_proj` | known pattern | 2–3 | medium |
| **S5** | **Recurrence:** pick SA-1 or P, integer semantics, relation, soundness argument, verifier sub-proof, CUDA scan and commitment, layouts, hostile tests | **new proof design** | **12–30** | **low** |
| S6 | Range and worst-case bounds for every new op (`cp_commit` check, no-overflow tests); state or `delta` bounds | partly new | 3–6 | low |
| S7 | Scale fitting (`scales/` refuses anything but `llama4`) and fidelity tuning: norm outliers past 2,047, SiLU table domain (wakesync's two measured failures) | research-ish | 3–8 | low |
| S8 | Integer reference (`model.py`) and test vectors; integer serving path (the vLLM plugin that runs the integer model exactly), needed for exact-match agent replies | known | 4–8 | medium |
| S9 | 5090 (sm_120) and GB10 (sm_121) integration: engine reservation, shared-memory limits, integer GEMM fallbacks. Patches exist in `third-party/whyagents`/consumer-gpu, FlashProve-L4 and `gb10-port.patch` | known | 1–3 | medium |
| S10 | Tamper and hostile suites; an independent review of every new relation (there is no Lean backstop) | known | 4–8 | medium |
| | **Shared subtotal** | | **50–108** | |

### 6.2 Model-specific items

| id | item | model | kind | pw [est] |
|---|---|---|---|---|
| A1 | Dense FFN: zero-expert padding (L4 trick) or NE = 0 admission | 3.5-4B | known | 1–3 |
| B1 | Top-8 selection proof, tie rule, softmax over 8 via EX and division, output-side weights, routed machinery generalised from 1 to 8 experts | 3.6 | partly new | 6–12 |
| B2 | Shared-expert sigmoid gate | 3.6 | known | 1–2 |
| B3 | MoE in every layer | 3.6 | known | 1–2 |
| B4 | Scale to 34.7 B committed entries: commit memory, 10,240 expert tensors, source quantisation choice | 3.6 | known | 1–3 |
| B5 | Routing fidelity: expert-set flips compound over 40 layers. Wakesync measured 3.75 % of tokens with a different top-8 set in **one** layer for another top-8 model (`inkling-layer0-mlp-fidelity-228`) | 3.6 | research | 2–6 |

### 6.3 Totals [est]

| | known engineering | new proof design / research | **total** | calendar, 1 engineer | calendar, 3 engineers |
|---|---|---|---|---|---|
| **Qwen3.5-4B** | ~30–60 pw | ~21–51 pw (S4c, S5, S6, S7) | **51–111 pw** | 1.0–2.2 years | 5–10 months |
| **Qwen3.6-35B-A3B** | ~33–67 pw | ~28–66 pw (+B1, B5) | **61–133 pw** | 1.2–2.6 years | 6–12 months |
| Qwen3.6 after Qwen3.5-4B is done | | | +10–22 pw | | |
| Lean soundness for either | | | not estimated: many person-months by Lean specialists; the Lean tree is about 6 M lines (`find lean -name '*.lean' \| xargs cat \| wc -l`) | | |

For calibration: wakesync ran many parallel agent lanes for about three weeks (PRs #11 to #233,
2026-11-03 to 2026-11-21) on the same architecture. They have component proofs on CPU, no GPU
integration, and no full-layer proof. That is consistent with the upper half of these ranges.

### 6.4 Riskiest unknowns

1. **Recurrence soundness and range (S5, S6).**
   - There is no a-priori bound on the state: the worst case grows linearly with t.
   - Wakesync's first head failed on range, and its low-rank form failed on drift.
   - A sound, complete relation at 128 x 128, T = 1,024 inside the GPU prover has never been built.
2. **Fidelity of a fully integer Qwen.** Integer DeltaNet heads are fine. FlashProve's MLP and norm
   rules are not, as measured on Qwen3.8-27B. Fixing them means new table parameters and wider
   activation classes, which feed back into every range argument.
3. **New verifier code with no proof.** Every new relation is a place where a forged proof could
   pass. Upstream's own C++ verifier is "tested against" Lean, not proved. A new segment type has
   neither.
4. **Memory of the state witness on a 32 GB card** (section 7) if SA-1 is used.
5. **Routing (Qwen3.6 only):** discontinuous top-8 choices amplify small integer errors.

---

## 7. Resource fit

### 7.1 Trace volume per 1,024-token window (drives proof time and GPU memory)

Maverick's feed-forward-segment cells come from the column formula in
`docs/format/11-2-feed-forward-segment.md`, with `prover/examples/target_full_f2/policy.txt`
(Lam = 4, hq 2, hv/ho/hgD/huD/hdD 1, `xl 5`, `gcl 1`). They come to about 1.40 M cells per token
per group, or **about 17.2 B per window** [calc], before the attention segments.

| model | trace per window [est] | relative to Maverick |
|---|---|---|
| Maverick (measured baseline) | about 17 B (feed-forward segments only) | 1x |
| Llama 3.2 3B | about 5–6 B (28 layers x about 190 K cells per token) | about 0.3x |
| **Qwen3.5-4B, SA-1** | 20–85 B (24 GDN layers x (0.25 M + 0.5–3.2 M state cells) + 8 attn layers x about 0.2 M, per token) | **about 1.2–5x** |
| **Qwen3.5-4B, option P** | 8–15 B | about 0.5–0.9x |
| **Qwen3.6, SA-1** | 21–103 B (30 GDN layers; state 15.7 M cells per token before multipliers) | **about 1.3–6x** |
| **Qwen3.6, option P** | 9–16 B | about 0.5–0.9x |

The point: **the 35B MoE does not cost much more to prove per token than the 4B**, because both
are dominated by the same 32-head DeltaNet state. The 35 B weights matter for committing and host
memory, not for proof time.

### 7.2 Memory and time

Assumptions for **[scaled]**:
- Host memory scales with the size of the weight source plus fixed overhead. Maverick serves from
  public 4-bit GGUF files (about 225 GB) at 270 GB.
- Commit time scales with committed entries: 39 min for 400.7 B.
- Proof time scales with trace volume from Maverick's 58.8 s per request at batch 1 on an H100.
  This ignores fixed costs, which favour small models less than linear scaling suggests.
- 5090 throughput is assumed at 0.5–1.2x an H100 for this integer and hash workload, and GB10 at
  0.1–0.25x. Both are unmeasured guesses: the 5090 has more SMs and half the memory bandwidth; the
  GB10 has 48 SMs and about 273 GB/s.

| | Qwen3.5-4B | Qwen3.6-35B-A3B | Llama 3.2 3B |
|---|---|---|---|
| committed entries [calc] | 4.84 B | 34.66 B | 3.61 B |
| integer weights in 16/32-bit form [calc] | about 11 GB | about 71 GB | about 8 GB |
| weight source for commit/prove | BF16 8.4 GB | BF16 69 GB, Q8_0 about 37 GB, Q4_K about 20 GB | BF16 6.4 GB |
| host RAM to commit/prove [scaled/est] | 10–25 GB | 30–60 GB (Q4/Q8 source); 80–110 GB (BF16) | 8–20 GB |
| commit time, H100 [scaled] | about 1–5 min | about 4–15 min | about 1–4 min |
| GPU memory per request (state-dominated segment) [est] | SA-1: a GDN layer's state trace is 4–26 GB of field elements per request before Reed-Solomon blowup, so it must be split per layer or head group; option P: about 1–3 GB, like an attention segment | same as 3.5-4B | Maverick-width layers proved in 9.3 GiB at batch 64, T = 256 on a 16 GB 5070 Ti (consumer-gpu README) [src] |
| **fits RTX 5090 (32 GB) + host?** | weights: yes. Proving: **probably at batch 1 with T <= 512 under SA-1; likely at T = 1,024 under P**. The host needs about 32–64 GB | GPU: same as 4B. **The host needs 64–128 GB RAM** for committing | yes, comfortably |
| **fits GB10 (121 GB unified)?** | yes | yes with a Q4_K/Q8_0 source; tight with a BF16 source, because the GPU working set shares the same 121 GB | yes |
| proof time per 1,024-token window, H100, batch 1 [scaled] | SA-1: 70–300 s; P: 30–50 s | SA-1: 80–350 s; P: 30–55 s | about 15–25 s |
| same on a 5090 [est] | SA-1: 1–10 min; P: 0.5–2 min | about the same as 4B | about 15–50 s |
| same on GB10 [est] | SA-1: 5–50 min; P: 2–8 min | about the same as 4B | about 1–4 min |
| verify (CPU) [est] | likely 20–60 s; extra segment types add sub-proofs | similar | about 10–25 s (TinyLlama T = 64: 4–8 s [src]) |

One proof covers a whole window: prompt plus reply are teacher-forced in one prefill pass. So
"time per token" for a reply equals the window time divided by the reply length. Batching helps
throughput (Maverick goes from 17 to 111 tok/s between batch 1 and batch 24), not latency.

---

## 8. Simplifications that cut the work

| simplification | saves | cost / caveat |
|---|---|---|
| **Text-only:** drop ViT and MTP | all vision work; MTP is a draft head, not needed for correctness | must refuse image/video tokens. No loss for text agents. **Do this** |
| **Shorter window** (T = 256 or 512) | SA-1 witness scales linearly with T, and option P quadratically. It is what makes SA-1 fit a 5090 | conversation plus reply must fit. With Qwen's chat template, thinking mode will not fit: use non-thinking mode. The rotary table and commitment depend on T |
| **Option P** (section 5.2) for the recurrence | about 16x less state witness; reuses attention machinery | unvalidated; fidelity and range must be measured first |
| **Zero-expert padding** (FlashProve-L4) for Qwen3.5-4B's dense FFN | avoids NE = 0 admission work | wasted trace on zero experts (a small fraction) |
| **Clamp q/k to 1,665** instead of a new dh = 256 score radix | avoids S3a's new layout (wakesync `DH256-ROTARY.md` §2a) | changes the function; fidelity unknown |
| **Top-1 routing** for Qwen3.6 | B1 shrinks to almost nothing | **a different model**, with large fidelity loss [est]. Not recommended. Top-8 is a moderate cost (6–12 pw) and a negligible share of the trace |
| **Integer-served exact match** instead of float-served clipped gap | removes all fidelity-dependent policy tuning; the guarantee becomes exact | needs a fast integer inference path for the new ops (part of S8); upstream's plug-in ran 0.6–1.5 s per token |
| **Different proof system for the recurrence** (FlashProve-Next spot-checks, or TEE attestation) | avoids exact-integer DeltaNet entirely | different guarantees; FlashProve-Next also marks the linear-attention scan open |

---

## 9. Faithfulness, and what it means for "you are talking to this model"

- **The integer model is not the released model.**
  - Upstream's integer Maverick picks a different top token at **6.81 %** of positions
    (`guide/performance.md`; Python implementation, not the released programs).
  - Of 96 stock-vLLM replies, none passed exact match.
  - For the Qwen family, the measured weak points are FlashProve's own SiLU table domain and the
    12-bit activation class after Qwen's zero-centred norms (97.4 % top-1 for integer MLPs on
    Qwen3.8-27B).
  - Smaller models are usually more sensitive to quantisation than large ones [est], so expect
    Qwen3.5-4B to be at least as affected.
  - Qwen3.6 adds discrete top-8 routing over 40 layers. A small error that flips one expert in one
    layer changes that layer's output by a whole expert's contribution.
- **Two ways to use it**, the two endpoints of wakesync's M3 design (`docs/qwen-port.md`,
  "The endpoint remains a choice"):
  1. **Integer-served, exact match.**
     - The agent *runs the committed integer model* and proves each greedy token.
     - The guarantee is exact and independent of fidelity: "this reply is the greedy output of
       commitment X".
     - Fidelity only affects reply quality, and whether calling X "Qwen" is honest.
     - **This is the right mode for agent identity.**
     - Costs: greedy decoding only (no temperature sampling is proved), and serving at
       integer-model speed.
  2. **Float-served, clipped gap.**
     - The agent runs vLLM in BF16 and proves the tokens score "within limits".
     - With loose limits almost anything passes (`guide/how-it-works.md`).
     - Wakesync's U1-margin study on Qwen3.8-27B (`qwen-u1-margin-full`, FAIL) found that the
       distance between the stock and abliterated checkpoints is often *not* large compared with
       the integer lowering error: D > 10E at only 67.6 % of positions.
     - So clipped gap **cannot reliably tell a model from a close fine-tune**. For identity, that is
       the threat that matters.
- **Whatever the model**, the verifier must get the commitment ID from a trusted registry: the
  proof never shows whose weights they are (`docs/protocol.md` §3). The model's size or
  architecture adds nothing to *that* part of the guarantee.

---

## 10. Recommendation

1. **Between the two: Qwen3.5-4B first.**
   - It shares the full hard core with Qwen3.6: the same DeltaNet head shape, the same gated
     attention, the same rope and norms.
   - It avoids top-8 routing and its fidelity hazard.
   - It commits 4.8 B entries instead of 34.7 B, and fits a 5090 host without a large-RAM machine.
   - Qwen3.6 then costs about +10–22 pw and has about the same per-token proof cost (section 7.1).
2. **But for the stated goal, neither beats a plain dense model.**
   - Llama 3.2 3B fits FlashProve's existing relation types:
     - GQA 24/8 heads, dh 128, `H*dh = d` = 3,072
     - SwiGLU 8,192, tied embeddings
     - Its only non-standard item is llama3 rope frequency scaling, which needs a new rotary
       table generator and digest
     - About 4–10 pw [est] for conversion, rope table, zero-expert padding, scales, 5090 tuning
     - About 4–10x cheaper per proof than Qwen under SA-1 (1.5–2x under option P)
   - TinyLlama 1.1B is already proven publicly: T = 64, H100, `-public-weights`, 8–12 s prove
     (`marcellobardus/FlashProve-TinyLlama1.1B`).
   - Both give **exactly the same identity guarantee**, and they keep you on code paths that
     upstream has tested at full size.
3. **If a Qwen-family model is required, consider Qwen3-4B instead.**
   - [Config](https://huggingface.co/Qwen/Qwen3-4B/raw/main/config.json): dense transformer,
     36 layers, d 2,560, 32/8 heads, dh 128, SwiGLU 9,728, tied embeddings, theta 1e6, q/k
     RMSNorm.
   - New work: per-head q/k norm (S3d), dq != d (4,096 vs 2,560), a theta-1e6 rotary table, plus
     the dense-port items. About **9–17 pw** [est], with no recurrence and no dh = 256.
   - FlashProve-Next already handles Qwen3-4B in its own system.
4. **Choose Qwen3.5/3.6 only if capability is the point** (Qwen3.6-35B-A3B is a far stronger
   agent model). In that case:
   - Treat it as a research programme of about 1–2.5 engineer-years.
   - Gate the investment on two cheap CPU milestones first:
     - **(M0)** A full integer Qwen3.5-4B in Python, with option P and SA-1 lowerings, and token
       agreement measured against BF16 over real prompts (about 3–5 pw). If top-1 agreement is
       poor, stop.
     - **(M1)** One DeltaNet layer's relation proved at real shape and T = 1,024, using wakesync's
       harness or the FlashProve block library (about 6–10 pw).
   - Only then touch the CUDA prover and verifier.

---

## 11. What I could not verify

- **No measurement of any kind.** No proof, timing or memory figure for Qwen was run here. Every
  proof time and memory figure above is scaled or estimated.
- **5090 and GB10 throughput** relative to an H100 for FlashProve's kernels is unknown; I used wide
  guesses.
- **The trace multiplier per state cell** (1–6 under SA-1) comes from wakesync's CPU harness, not
  from FlashProve's GPU layout.
- **Option P (section 5.2)** is my own design idea. I found no implementation, and I have not
  checked its fidelity or its range bounds.
- **The Qwen3.6 model card's "Thinking Preservation" feature** and its chat template were not
  examined for the 1,024-token window budget.
- **Wakesync's results are all "unreplicated"** by their own ledger, and their model (Qwen3.8-27B)
  is a sibling of these two, not either of them.
- **Llama 3.2 3B's config** was read from the `unsloth/Llama-3.2-3B` mirror, because Meta's
  repository is gated. The port status of `wt-llama32-3b` and `wt-tinyllama` on this machine was
  not inspected (other agents are working there).
- **The `routed-experts` refusal of NE = 0** is from source reading (`vf_common.h:709`) and
  wakesync's notes; I did not run `cp_verify`.

## Sources

- FlashProve (read-only checkout): `docs/model.md`, `docs/protocol.md`, `guide/how-it-works.md`,
  `guide/what-is-proved.md`, `guide/performance.md`, `docs/format/11-2-feed-forward-segment.md`,
  `docs/format/11-3-attention-segment.md`, `prover/docs/layout.md`,
  `prover/examples/target_full_f2/policy.txt`, `verifier/src/vf_common.h`.
- Qwen configs and cards: huggingface.co/Qwen/Qwen3.5-4B, huggingface.co/Qwen/Qwen3.6-35B-A3B,
  huggingface.co/Qwen/Qwen3-4B. Transformers `qwen3_5` and `qwen3_5_moe` modeling files (main,
  fetched 2026-11-26). Local copies are in `third-party/hf-qwen/` and `third-party/transformers-qwen/`.
- github.com/wakesync/flashprove (`third-party/flashprove-qwen`, commit `cdf78449`): `CLAIMS.md`,
  `docs/qwen-port.md`, `research/ports/qwen3.8-27b/FEASIBILITY.md`,
  `research/operators/qwen_state_commit/README.md`, `research/operators/qwen_m3/README.md`,
  `research/operators/qwen_ops/DH256-ROTARY.md`.
- github.com/s-JoL/FlashProve-Next (`third-party/FlashProve-Next-qwen`, `3f2bc4c`): `README.md`,
  `specs/04-completeness.md`, `specs/06-tolerance-and-cheats.md`, `lean/THEOREM.md`.
- github.com/zkwasm/FlashProve-L4 (`eac4154`): `README.md`, `docs/RESOURCE-ASSESSMENT.md`.
- github.com/marcellobardus/FlashProve-TinyLlama1.1B (`1a94f018`): `README.md`.
- github.com/whyagents/flashprove-consumer-gpu (`c0ac1f7`): `README.md`.
