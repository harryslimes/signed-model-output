# The integer model of the toy Qwen3.5 (a test bed, not a proved function)

This document defines an integer forward pass of a Qwen3.5 text model (Gated DeltaNet and gated
attention in a 3:1 pattern), in FlashProve's conventions (`FlashProve/docs/model.md`, "FlashProve's
model.md" below). It is written for the toy of `README.md`, but no step depends on the toy's sizes.
`integer_model.py` implements it; its variable names are the symbols used here. `test_exact.py`
recomputes the recurrence, the first norm and the conv keys from these formulas with unbounded
Python integers and finds every value equal (57,344 values per run). Nothing here is proved, and no
prover computes it.

Where an operation is FlashProve's, this document cites the section of FlashProve's model.md and
does not repeat it. New operations are given in full, with their roundings, tables and range
conditions. Section 13 classifies every operation by what a proof would need.

## 1 Notation

As FlashProve's model.md, section 1: unbounded integers; `rq(a, k) = floor((a + 2^(k-1)) / 2^k)`,
k >= 1; `clamp(a; b) = min(max(a, -b), b)`; `isqrt`; `low8`; argmax with ties to the lowest index.
Weight matrices have the input index first: (x W)[j] = sum over k of x[k] W[k][j]. Cells are
clamped to 12 bits with sign, clamp(x; 2,047).

Every activation site s has an exponent Es: the integer n stands for the real value n 2^-Es. A
shift k after a product is (sum of the factors' exponents) minus (the result's exponent), as in
FlashProve's `scales/README.md`, "The shifts". Section 12 says how each Es is fitted.

Limb limits, as FlashProve's provers write values in balanced signed bytes:
two limbs -32,768 .. 32,639 ("L2"); three limbs |v| <= 8,355,711 ("L3"); five limbs
|v| <= 547,599,908,735 ("L5").

## 2 Shape parameters

| symbol | meaning | toy | Qwen3.5-0.8B |
|---|---|---|---|
| T | window | 64 | (1,024 in FlashProve) |
| L | layers; kinds | 4: GDN, GDN, GDN, ATT | 24: (3 GDN, 1 ATT) x 6 |
| d | width | 256 | 1,024 |
| nk, nv | GDN key heads, value heads | 2, 4 | 16, 16 |
| dk, dv | GDN key and value head dims | 32, 32 | 128, 128 |
| nh, ng, dh | attention query heads, KV heads, head dim | 4, 1, 64 | 8, 2, 256 |
| r | rotary dims = dh / 4; theta0 | 16; 10^7 | 64; 10^7 |
| f | feed-forward hidden units | 896 | 3,584 |
| V | vocabulary (tied embedding) | 4,096 | 248,320 |
| eps_m | the model's norm epsilon | 1e-6 | 1e-6 |

A GDN value head h reads key head g(h) = floor(h / (nv / nk)).

## 3 Weights

All integers |w| <= 4,095 except Emb. Per float tensor pi (after the folds below), the exponent e is
the largest integer with RNE(2^e max|pi|) <= 4,095, and w = RNE(2^e pi) (FlashProve's model.md
11.4, computed here in float64 rather than with float32 products). The folds are float64 products.

| matrix | shape | from | fold into input row k |
|---|---|---|---|
| Wcq, Wck, Wcv | d x nk dk, d x nk dk, d x nv dv | `in_proj_qkv`, split in its three parts | g1_k = (1 + w_k) sqrt(d), w = `input_layernorm` |
| Wz; Wb; Wa | d x nv dv; d x nv; d x nv | `in_proj_z`, `in_proj_b`, `in_proj_a` | g1_k |
| Cq, Ck, Cv | channels x 4 | `conv1d.weight`, split like `in_proj_qkv` | none |
| Wout | nv dv x d | `out_proj` | row h dv + j: w_j sqrt(dv), w = the gated norm's `norm.weight` (no 1 +) |
| Wq; Wgt | d x nh dh | `q_proj`, each head's first dh rows (query) and last dh rows (gate) | g1_k |
| Wk; Wv | d x ng dh | `k_proj`, `v_proj` | g1_k |
| Gq; Gk | dh | `q_norm`, `k_norm` | Gq = 1 + w; Gk = (1 + w) sqrt(dh) |
| Wo | nh dh x d | `o_proj` | none |
| Wg, Wu; Wd | d x f; f x d | MLP | g2_k = (1 + w_k) sqrt(d), w = `post_attention_layernorm` |
| Emb | V x d | `embed_tokens` | none; Emb = RNE(2^e_res E), below 2^30 |
| Wh | d x V | `embed_tokens` transposed (tied) | gF_k = (1 + w_k) sqrt(d), w = final `norm` |

Per GDN layer also the stored float32 numbers A_log[h] and dt_bias[h], which only enter tables
(section 4.3).

Why these folds: the integer norm (section 5) outputs x / sqrt(sum x^2), not x / rms(x), so the
factor sqrt(width) and the gain go into whatever reads the norm. FlashProve's conversion folds the
constant sqrt(d)/64 with d = 5,120 only (its model.md 11.3); here sqrt(width) is folded directly, so
any width works. Gq has no sqrt(dh): the score scale 1/sqrt(dh) cancels it. Tying: Emb and Wh are
two committed integer matrices made from one float tensor; nothing in the integer model ties them.

## 4 Tables

Each entry is a fixed sequence of float64 operations with correctly rounded exp, log1p, cos, sin and
pow, as in FlashProve's model.md, section 4; rha rounds half away from zero.

### 4.1 SiLU tables Ts(eg, eo, smax)

For keys c = -32,768 .. 32,767: c' = min(max(c, -64 2^eg), 64 2^eg - 1); z = c' / 2^eg;
g = 1 + exp(-z); s = z / g; Ts[c] = clamp(rha(2^eo s); smax).

FlashProve's Ts is Ts(8, 6, 4,095). The "fitted" tables use smax = 4,095 and a key exponent eg and
output exponent eo fitted at each site (section 12); for eg >= 9 the clamp of c' does nothing and the
table's domain is |z| < 2^15 / 2^eg. All tables have the same key layout and the same lookup as
FlashProve's (the gate path below), so a fitted table differs from Ts only in its entries.

**The gate path** (FlashProve's model.md section 7 with `gcl 1`): for a wide key w,
g0 = low8(w), gh = (w - g0) / 256 (range condition: -16,384 .. 16,383), key = 256 clamp(gh; 127)
+ g0, and the result is T[key].

### 4.2 Sigmoid table Sig and softmax table EX

FlashProve's Sig (keys -16,384 .. 16,383, Sig[c] = 16 rha(4096 / (1 + exp(-c/256))), exponent 16)
and EX (expS 12, rx 8), unchanged.

### 4.3 Decay tables (new)

Per-head variant (the default). For GDN value head h of a layer, with A = exp(A_log[h]) (float64
exp of the stored float32 number) and db = dt_bias[h]: for keys c = -32,768 .. 32,767,
x = c / 2^8 + db; sp = x if x > 30 else log1p(exp(x)); D_h[c] = rha(2^ed exp(-(A sp))). ed = 15.
Each table depends on two weights, so it is part of the commitment, not public.

Public variant. SP[c] = rha(2^8 sp(c / 2^8)) for keys -32,768 .. 32,767 (sp as above) and
EXd[u] = rha(2^ed exp(-u / 2^12)) for u = 0 .. 65,536. Per head two committed integers:
db_h = RNE(2^8 dt_bias[h]) and Aq_h = RNE(2^eA A) with eA the largest integer such that
2^eA A <= 4,095; kA_h = eA + 8 - 12.

### 4.4 Rotary tables (partial, rotate-half)

For t < T and i < r / 2: b = (-2 i) / r; w = pow(theta0, b); x = t w; C(t, i) = rha(2^cs cos x);
S(t, i) = rha(2^cs sin x); cs = 12. This is FlashProve's table with r in place of dh and theta0 =
10^7, which its tie analysis does not cover (FlashProve's model.md, section 4).

## 5 The norm

N(x; M, K, eps) is FlashProve's norm (its model.md section 5) applied to a row of n entries, n being
d (stream norms), dk (the L2 norms of GDN queries and keys), dv (the gated norm) or dh (the
attention q/k norms). Always K = 32 and M = 32 + Es, where Es is the output cell's exponent, so the
output is about 2^Es x / sqrt(sum x^2 + eps). Range condition 2 (L2) on the quotient w; the output is
clamped to 12 bits. The regularizer eps is an integer >= 1: max(1, RNE(n eps_m 4^Ein)) for an input
of exponent Ein (the stream: Ein = e_res), with the two exceptions of 6.4 and 6.7.

## 6 Gated DeltaNet layer

x_t is the stream row entering the layer at position t, exponent e_res. Output x'_t = x_t + ad_t.

### 6.1 Norm and projections

a = N(x; M1, 32, eps_d). For P in {q, k, v}: cwP = rq(a WcP, kcP) (range condition L2),
cP = clamp(cwP; 2,047), exponent EcP. bw = rq(a Wb, kb), aw = rq(a Wa, ka) and zw = rq(a Wz, kz)
have the exponents of their tables' keys (8, 8, and eg of the z table).

### 6.2 Causal depthwise convolution (new)

For each channel j of part P and position t:

    accP[t][j] = sum over tau = 0..3 of CP[j][tau] cP[t - 3 + tau][j],   cP[t'] = 0 for t' < 0
    keyP[t][j] = rq(accP[t][j], kconvP),   kconvP = EcP + e(CP) - eg_P

This is Transformers' `causal_conv1d_fn` (zero left padding) on the clamped cells. The first three
positions read zero history, so a window must start at a sequence start, or the three previous rows
of cP must be carried in (section 13). |acc| < 4 2^11 2^12 = 2^25; no range condition is needed
before the SiLU key's own (4.1).

### 6.3 SiLU of the convolution

sP = TsP[gate path(keyP)], exponent EsP = eo of the table. Default: FlashProve's Ts (eg 8, eo 6).
Fitted: eg and eo of this site (sections 4.1, 12).

### 6.4 L2 norms of queries and keys

For each key head g: qn[g] = N(sq[g]; Mq, 32, eps_q) and kn[g] = N(sk[g]; Mk, 32, eps_k), over dk
entries, with eps = max(1, RNE(1e-6 4^EsP)) (Transformers' `l2norm` adds 1e-6 to the sum of squares,
not the mean). Exponents Eq, Ek (fitted: 11 in the toy, so a unit vector's largest entry is just
under 2,048 and one entry in 10^6 clamps by one unit).

The factor 1/sqrt(dk) that Transformers applies to the query is left out. The recurrence is linear in
q, so o is sqrt(dk) times Transformers' o, and the gated norm (6.7) divides it out. Only that norm's
epsilon sees the factor; it is multiplied by dk there. In real arithmetic this is exact. It avoids
the constant 2^-3.5 for dk = 128, which is no power of two.

### 6.5 Gates

    beta  = Sig[clamp(bw; -16,384 .. 16,383)]        exponent 16; range condition L2 on bw
    gamma = D_h[aw]                                    exponent ed = 15; range condition -32,768 .. 32,767 on aw

Public variant of gamma: key = aw + db_h (range condition -32,768 .. 32,767); sp = SP[key]
(exponent 8); u = rq(Aq_h sp, kA_h), or Aq_h sp 2^-kA_h if kA_h <= 0 (exponent 12);
gamma = EXd[min(u, 65,536)].

### 6.6 The recurrence (new)

**State.** For every value head h, an integer matrix S of dk x dv entries at exponent ES, one per
position: S_t is the state after token t, S_{-1} = 0. It is never clamped. Its entries are bounded by
range condition 10 (L3). In the toy the fit puts the calibration maximum at 2^21 (ES = 22 or 23,
real maximum about 0.23 to 0.37), so a state entry is a 22-bit signed integer written in three
limbs. Section 11 has the measured widths and section 10 the headroom.

**Step.** With k = kn_t[g(h)], q = qn_t[g(h)], v = sv_t[h], gamma = gamma_t[h], beta = beta_t[h],
for j < dv and i < dk:

    Pk[j]   = sum over i of S_{t-1}[i][j] k[i]                    exact, exponent ES + Ek
    mem[j]  = rq(gamma Pk[j], ed + Ek)                             gamma S^T k, exponent ES
    vs[j]   = v[j] 2^(ES - Ev) if ES >= Ev, else rq(v[j], Ev - ES)
    delta[j]= rq(beta (vs[j] - mem[j]), 16)                       exponent ES; range condition 9 (L3)
    S_t[i][j] = rq(gamma S_{t-1}[i][j] 2^Ek + k[i] delta[j] 2^ed, ed + Ek)     range condition 10 (L3)
    o[j]    = rq(sum over i of S_t[i][j] q[i], ko),  ko = Eq + ES - Eo        range condition 11 (L2)

In real arithmetic this is Transformers' `torch_recurrent_gated_delta_rule`: S <- gamma S;
mem = S^T k; delta = beta (v - mem); S <- S + k delta^T; o = S^T q. The decay and the rank-1 update
share one rounding per state entry, so each step rounds each state entry once, each delta once, each
mem once and each o once. That is close to wakesync's M1 relation (credit:
`third-party/flashprove-qwen/research/operators/qwen_deltanet/README.md`, which floors instead of
rounding to nearest and puts the decay into the memory read the same way).

**What grows with the sequence length.**

- Bit widths: nothing by construction. The state is a fixed dk x dv matrix of fixed-width cells,
  re-rounded at every step, so the integers do not grow with t. In real arithmetic, with
  ||k||_2 = 1 and 0 <= beta <= 1, the step is S' = (I - beta k k^T)(gamma S) + beta k v^T, whose
  first factor has spectral norm <= 1, so ||S_t||_2 <= gamma ||S_{t-1}||_2 + beta ||v_t||_2.
- The a-priori bound (what a worst-case check like `cp_commit`'s would have to use) grows linearly:
  |S_t[i][j]| <= ||S_t||_2 <= sum over s <= t of ||v_s||_2 <= (t + 1) sqrt(dv) max|v|, plus the
  rounding (at most one unit per entry and step, times the contraction). For the toy at T = 64 with
  max|v| <= 1: 362 in real units, 2^31.5 at ES = 23, about 10.5 bits above the measured maximum. A
  geometric bound max|v| sqrt(dv) / (1 - gamma_max) helps only for heads whose gamma stays away from
  1, which long-memory heads of a real model do not.
- Measured: the state saturates. Over 32 windows of 512 tokens (8 times the window the scales were
  fitted on) the largest |S| rises from 0.23-0.37 at t < 64 to at most 0.44, about one bit.
- Witness volume (for a proof): nv dk dv state entries per token per layer, plus one remainder for
  each rq (S, delta, mem, o). This is linear in T (the "SA-1" design of the proposal, section 5.2).
- Rounding error: each step adds independent rounding errors of half a unit, damped by gamma and by
  the delta rule's correction. Top-1 agreement over 512-token windows (99.68%) is the same as over
  64-token windows (99.77%); per 64-token block it stays between 99.56% and 99.76%.

### 6.7 Gated norm and output projection

    gn[h] = N(o[h]; Mg, 32, eps_g) over dv,  eps_g = max(1, RNE(dv dk eps_m 4^Eo))   (dk: see 6.4)
    sz    = Tsz[gate path(zw)]                                                       exponent Esz
    ad[k] = rq(sum over j < nv dv of gn[j] sz[j] Wout[j][k], kout),  kout = Egn + Esz + e(Wout) - e_res

The last line has the form of FlashProve's down projection, s[j] u[j] Wd[j][k] (its model.md 7),
with the norm's cell in place of u.

## 7 Gated attention layer

1. a = N(x; M1, 32, eps_d). qw = rq(a Wq, kq), kw = rq(a Wk, kk) (range condition L2 on each; not
   clamped: they feed norms). vw = rq(a Wv, kv) (L2), v = clamp(vw; 2,047). gw = rq(a Wgt, kgt) at
   exponent 8 (L2), sg = Sig[clamp(gw; -16,384 .. 16,383)] / 16 (Sig is a multiple of 16; exponent 12).
2. Per head: qn = N(qw; Mqn, 32, eps_qn), kn = N(kw; Mkn, 32, eps_kn) over dh, with
   eps = max(1, RNE(dh eps_m 4^Eqw)) (and 4^Ekw).
3. Gain and partial rotary, one rounding: A[c] = qn[c] Gq[c]; for i < r/2,
   p[i] = C(t, i) A[i] - S(t, i) A[i + r/2] and p[i + r/2] = S(t, i) A[i] + C(t, i) A[i + r/2];
   for c >= r, p[c] = 2^cs A[c]. qrw = rq(p, kqr), kqr = Eqn + e(Gq) + cs - Eqr (L2), q = clamp(qrw;
   2,047). Keys likewise with Gk. The pairs are (i, i + r/2) (Transformers' `rotate_half`), not
   FlashProve's neighbours (2i, 2i + 1).
4. Causal attention: FlashProve's model.md section 6, step 4, unchanged, with sh = Eqr + Ekr - 8 and
   the score scale already in Gq (section 3).
5. ad[k] = rq(sum over j of o[j] sg[j] Wo[j][k], ko), ko = Ev + 12 + e(Wo) - e_res. Same form as 6.7.

## 8 Feed-forward

FlashProve's dense layer (its model.md section 7) with m = N(x'; M2, 32, eps_d): gw = rq(m Wg, kg),
s = Ts[gate path(gw)], u = rq(m Wu, ku) (range condition L2, not clamped),
ad = rq(sum over j of s[j] u[j] Wd[j][k], kd), kd = Es + Eu + e(Wd) - e_res. With a fitted table,
kg uses that table's eg and kd its eo.

## 9 Embedding, head and output

x^0_t = Emb[tok_t]; the layers; aF = N(x^L; MF, 32, eps_d); lam = aF Wh; y = argmax of lam_(T-1).
The logits' exponent is EnF + e(Wh). As FlashProve's model.md section 8, with Wh made from the tied
embedding (section 3).

## 10 Range conditions

A value outside its interval makes the model undefined there (a prover makes no proof). The Python
reference counts violations per site and per window instead of stopping. "Headroom" is
log2(limit / largest value) over the 256 held-out windows, fitted-tables variant (`results/`).

| # | value | where | interval | headroom (toy) |
|---|---|---|---|---|
| 1, 2 | a norm's sum of squares, quotient w | every norm (5) | FlashProve's 1, 2 | >= 3.9 bits on w |
| 3 | cwq, cwk, cwv | 6.1 | L2 | >= 4.1 |
| 4 | gh of every SiLU key (conv, z, MLP gate) | 4.1 | -16,384 .. 16,383 | >= 7.8 |
| 5 | bw; gw of the attention gate | 6.5, 7.1 | L2 | >= 3.4 |
| 6 | aw (or aw + db_h) | 6.5 | -32,768 .. 32,767 | >= 4.5 |
| 7 | qw, kw, vw | 7.1 | L2 | >= 1.8 |
| 8 | qrw, krw | 7.3 | L2 | >= 4.4 |
| 9 | delta | 6.6 | L3 | >= 1.2 |
| 10 | a state entry S_t[i][j] | 6.6 | L3 | >= 2.1 |
| 11 | o | 6.6 | L2 | >= 0.7 |
| 12 | u (MLP up projection) | 8 | L2 | >= 4.0 |
| 13 | a stream value x | 5 | L5 | >= 23 |

No condition failed on any held-out window, nor on 32 windows of 512 tokens.

## 11 Exactness and widths

Products are exact integers. The largest magnitudes, for the toy and (in brackets) at the 0.8B's
sizes, with cells at 2^11, weights at 2^12 and the state and delta at their L3 limit 2^23:
projections 2^11 2^12 d < 2^33 [2^35]; conv 2^25; GDN output 2^11 2^12 2^12 nv dv < 2^42 [2^46];
attention output the same with nh dh; Pk and the o sum dk 2^23 2^11 = 2^39 [2^41]; gamma Pk 2^54
[2^56]; the state numerator 2^50. All are below 2^63; the Python reference computes the recurrence on
float64 tensors holding integers and asserts |S|, |delta| < 2^25 so that every intermediate stays
below 2^53, and test_exact.py compares it with unbounded integers.

Measured state width needed (fitted tables, 256 held-out windows): magnitude 2^21 or 2^16: 99.77% and
99.80% top-1 agreement (the same within noise); 2^12: 99.52%; 2^10: 98.25%; 2^8: 92.41%; 2^6: 86.66%.
So about 16 bits of magnitude (17-bit signed entries) suffice here, which still needs three limbs; a
two-limb state (2^15) is at the edge.

## 12 Fit of the scales

`fit_scales.py`: one float64 pass (`float_ref.py`) over 64 calibration windows of 64 tokens (first
half of the TinyStories validation split, disjoint from the held-out windows) records the largest
|value| at every site. Then, as FlashProve's `scales/README.md` "The fit of the scales":

| kind | sites | Es |
|---|---|---|
| cell | cq, ck, cv, v, gn, qn, kn, qna, kna, qr, kr, u | largest E with mx 2^E <= 2,047 |
| norm | n1, n2, nF | the same, at most 14; M = 32 + Es |
| wide (16-bit, feeds a norm) | qw, kw, o | largest E with mx 2^E <= 2^14 |
| state | S | largest E with mx 2^E <= 2^state_bits (21 by default) |
| fixed | Sig keys 8; decay keys 8; Ts keys 8, outputs 6; Sig 16; gamma 15; e_res 11 | |
| fitted tables | each SiLU site | eg: largest E <= 12 with mx(key) 2^E <= 2^14; eo: largest E with mx(SiLU) 2^E <= 4,095 |

The shifts follow from the exponents and the weight exponents (FlashProve's "The shifts"); every
shift is checked to be >= 1. One sh per attention layer (there is one). The norms' M and K, the
epsilons and the logit exponent are as FlashProve's, with the width-general folds of section 3.

## 13 What a proof would need, operation by operation

(a) FlashProve's proof primitives suffice (possibly at a new placement or shape); (b) a new table
only; (c) a new proof primitive or design.

| operation | class | why |
|---|---|---|
| embedding lookup; tied head Wh | (a) | two committed matrices from one tensor; the tie lives in the (unproved) conversion |
| zero-centred stream RMSNorm (gain 1 + w) | (a) | FlashProve's norm; the gain folds like any gain; only the conversion's constant changes (sqrt(d), not sqrt(5,120)/64) |
| every projection (qkv split, z, a, b, q/gate split, k, v, MLP) | (a) | 12-bit cell x 13-bit weight, rq; splitting a tensor is conversion only |
| causal conv1d, kernel 4 (6.2) | (c) | the first cross-position operation besides attention: each output reads four positions of a committed tensor (a shifted-read relation); at a window that does not start a sequence, three carried rows of history must be bound |
| SiLU after the conv (6.3) | (b) | same lookup and key layout as Ts; FlashProve's Ts costs 2.7 points of top-1 here, fitted tables (new entries, new digests) fix it |
| L2 norm of GDN q and k (6.4) | (a) | the isqrt norm over dk-wide groups (new placement); dropping 1/sqrt(dk) needs no operation |
| beta = sigmoid(b) (6.5) | (a) | FlashProve's Sig table and key clamp, as the router uses them |
| decay gamma, per-head table (4.3, 6.5) | (c) | a lookup into a table that depends on weights, so it is committed, not public; no FlashProve lookup reads a committed table |
| decay gamma, public variant | (b) | public softplus and fine exp tables; the per-head bias add and the scalar product Aq sp are linear/product relations FlashProve already has; equally good in the toy (99.79%), but wakesync found it fails a per-token decay bar on real Qwen heads |
| recurrence (6.6) | (c) | a state carried across positions, re-rounded every step, with remainders and L3 range conditions; nothing in FlashProve's relation carries state between positions |
| recurrence output o feeding the gated norm (6.7) | (a) | o is an ordinary wide value read by the norm |
| gated RMSNorm (6.7) | (a) | per-head norm (new placement); the gain folds into Wout |
| silu(z) of the gated norm | (a) or (b) | FlashProve's Ts costs 0.03 points here; a fitted table is optional |
| gn sz Wout; o sg Wo | (a) | the form of FlashProve's s u Wd down projection |
| attention q/k RMSNorm with gain (7.2, 7.3) | (a) | per-head norm (new placement); the gain is an elementwise 12-bit x 13-bit product folded into the rotary step's single rounding |
| partial rotary, rotate-half, theta 10^7 (7.3) | (b) | a new rotary table (theta 10^7, r = dh/4), identity on the other dims, pairs (i, i + r/2): same relation, different layout; FlashProve's tie analysis does not cover theta 10^7 |
| softmax attention and rounded division (7.4) | (a) | unchanged at dh = 64; at dh = 256 the score bound breaks FlashProve's layout (the proposal, row 4); the toy does not test it |
| attention output gate (7.1, 7.5) | (a) | Sig lookup plus the s u Wd form |
| MLP (8) | (a) | FlashProve's dense layer; its Ts costs 0.08 points here |
| final norm, logits, argmax | (a) | unchanged |
| 3:1 schedule of two layer kinds | (c) for the prover, not the function | a per-layer kind in the parameter file and the layout; arithmetic unchanged |

No step needs a division other than the norm's and attention's (both FlashProve's), a reciprocal
square root of a running value, or an exp of a non-table input. The gated norm's isqrt reads o, which
is a per-position value, not a running one.
