"""The integer model of the toy Qwen3.5 text model (INTEGER_MODEL.md), in FlashProve's conventions.

This is a Python reference of the function that INTEGER_MODEL.md defines. Its variables follow that
document's symbols. It is modelled on FlashProve's integrations/vllm/integer_model/integer_model/
model.py (read, not imported): integer weights |w| <= 4,095, activations clamped to 12 bits with sign,
power-of-two scales, rounding shifts rq, the isqrt norm, table lookups, and range conditions with the
limits that the prover writes in signed-byte limbs. A failing range condition does not stop the
evaluation here (FlashProve's extend() raises); it is counted, per site and per window, by Ranges.

IntModel(cfg, W, scales, variant) converts the float weights (float_ref.load_weights) and builds the
tables; forward(tokens, rec, ranges) returns the integer logits lam (B, T, V) as int64 and the
logits' exponent. rec(name, layer, tensor) receives the dequantized value (integer / 2^E) under the
names that float_ref.py records, so the two can be compared site by site.

Every integer step is exact: products go through iprod(), which uses a float64 matrix product only
when the sum of absolute products is below 2^53 (as FlashProve's exact_product), and splits an
operand otherwise; elementwise steps are int64 with bounds stated in INTEGER_MODEL.md, section 8.
"""

import math

import torch

I64 = torch.int64
F64 = torch.float64
CELL = 2047
TWO_LIMBS = (-32768, 32639)                     # two balanced signed bytes
THREE = 127 * (256**3 - 1) // 255               # 8,355,839: three balanced signed bytes
STREAM = 127 * (256**5 - 1) // 255              # 547,599,908,735: five limbs (FlashProve xl 5)
GATE_HIGH = (-16384, 16383)                     # FlashProve's condition 6 on gh
KEY16 = 1 << 15
KEY15 = 1 << 14


# ---------------------------------------------------------------- integer helpers (section 1)

def rq(a, k):
    """floor((a + 2^(k-1)) / 2^k), k >= 1: divide by 2^k, round to nearest, ties up."""
    assert k >= 1, k
    return (a + (1 << (k - 1))) >> k


def clamp(a, b):
    return a.clamp(-b, b)


def low8(a):
    return ((a + 128) % 256) - 128


def isqrt(a):
    """The largest r with r^2 <= a, for an int64 tensor a >= 0 (a < 2^62)."""
    r = torch.sqrt(a.to(F64)).floor().to(I64)
    for _ in range(3):
        r = torch.where(r * r > a, r - 1, r)
        r = torch.where((r + 1) * (r + 1) <= a, r + 1, r)
    return r


def iprod(x, w):
    """x (..., n) times w (n, m), exact. float64 when the sum of absolute products is < 2^53."""
    n = x.shape[-1]
    if x.numel() == 0:
        return torch.zeros(*x.shape[:-1], w.shape[-1], dtype=I64)
    bound = int(x.abs().max()) * int(w.abs().max()) * n
    if bound < (1 << 53):
        return torch.matmul(x.to(F64), w.to(F64)).round().to(I64)
    lo = low8(x)  # split x = 256 hi + lo, both parts smaller
    hi = (x - lo) >> 8
    return iprod(hi, w) * 256 + iprod(lo, w)


# ---------------------------------------------------------------- range bookkeeping (section 9)

class Ranges:
    """Counts range-condition violations and clamps per (site, layer), and which windows fail."""

    def __init__(self, B):
        self.B = B
        self.fail = torch.zeros(B, dtype=torch.bool)
        self.stats = {}

    def _entry(self, site, layer, limit):
        key = (site, layer)
        if key not in self.stats:
            self.stats[key] = dict(site=site, layer=layer, limit=limit, n=0, violations=0, clamped=0,
                                   absmax=0, windows_failing=0)
        return self.stats[key]

    def check(self, site, layer, v, lo, hi):
        e = self._entry(site, layer, [lo, hi])
        bad = (v < lo) | (v > hi)
        e["n"] += v.numel()
        e["violations"] += int(bad.sum())
        e["absmax"] = max(e["absmax"], int(v.abs().max()))
        wbad = bad.reshape(self.B, -1).any(1)
        e["windows_failing"] += int(wbad.sum())
        self.fail |= wbad
        return v

    def clampstat(self, site, layer, wide, c=CELL):
        e = self._entry(site, layer, [-c, c])
        e["clamped"] += int((wide.abs() > c).sum())
        if e["n"] == 0:
            e["n"] = wide.numel()
            e["absmax"] = max(e["absmax"], int(wide.abs().max()))


class _NoRanges:
    def check(self, site, layer, v, lo, hi):
        return v

    def clampstat(self, *a, **k):
        pass


# ---------------------------------------------------------------- tables (section 4)

def rha(v):
    return math.floor(v + 0.5) if v >= 0 else -math.floor(-v + 0.5)


def silu_table(eg=8, eo=6, smax=4095):
    """Ts for keys c = -32,768 .. 32,767 (index c + 32,768). FlashProve's Ts is eg 8, eo 6, smax
    4,095; other eo give the finer tables of INTEGER_MODEL.md 4.1."""
    out = []
    for c in range(-KEY16, KEY16):
        z = min(max(c, -(64 << eg)), (64 << eg) - 1) / float(1 << eg)
        s = z / (1.0 + math.exp(-z))
        out.append(min(max(rha(float(1 << eo) * s), -smax), smax))
    return torch.tensor(out, dtype=I64)


def sigmoid_table():
    """Sig for keys -16,384 .. 16,383 (index c + 16,384): 16 rha(4096 / (1 + exp(-c / 256)))."""
    return torch.tensor([16 * rha(4096.0 / (1.0 + math.exp(-c / 256.0))) for c in range(-KEY15, KEY15)],
                        dtype=I64)


def softmax_table(expS=12, rx=8):
    t = []
    while True:
        e = round(float(1 << expS) * math.exp(-len(t) / float(1 << rx)))
        if e == 0:
            return torch.tensor(t + [0], dtype=I64)
        t.append(e)


def rope_tables(T, rot, cs, theta0):
    """C(t, i), S(t, i) for i < rot / 2: b = (-2 i) / rot; w = pow(theta0, b); x = t * w."""
    C = [[rha(float(1 << cs) * math.cos(float(t) * math.pow(float(theta0), (-2.0 * i) / rot)))
          for i in range(rot // 2)] for t in range(T)]
    S = [[rha(float(1 << cs) * math.sin(float(t) * math.pow(float(theta0), (-2.0 * i) / rot)))
          for i in range(rot // 2)] for t in range(T)]
    return torch.tensor(C, dtype=I64), torch.tensor(S, dtype=I64)


def decay_table(A_log, dt_bias, eg=8, ed=15):
    """One head's decay table Dh for keys c = -32,768 .. 32,767 (INTEGER_MODEL.md 4.3):
    A = exp(A_log); x = c / 2^eg + dt_bias; sp = x if x > 30 else log1p(exp(x)); g = A * sp;
    Dh[c] = rha(2^ed * exp(-g)). A_log and dt_bias are the stored float32 numbers."""
    A = math.exp(float(A_log))
    db = float(dt_bias)
    out = []
    for c in range(-KEY16, KEY16):
        x = c / float(1 << eg) + db
        sp = x if x > 30.0 else math.log1p(math.exp(x))
        out.append(rha(float(1 << ed) * math.exp(-(A * sp))))
    return torch.tensor(out, dtype=I64)


def softplus_table(eg=8, esp=8):
    """Public softplus table (variant 'public' of the decay): SP[c] = rha(2^esp log1p(exp(c / 2^eg)))
    for keys -32,768 .. 32,767, with x > 30 taken as x."""
    out = []
    for c in range(-KEY16, KEY16):
        x = c / float(1 << eg)
        out.append(rha(float(1 << esp) * (x if x > 30.0 else math.log1p(math.exp(x)))))
    return torch.tensor(out, dtype=I64)


def exp_table(eo=15, rx=12, umax=1 << 16):
    """Public fine exp table EXd[u] = rha(2^eo exp(-u / 2^rx)) for u = 0 .. umax (variant 'public')."""
    return torch.tensor([rha(float(1 << eo) * math.exp(-u / float(1 << rx))) for u in range(umax + 1)],
                        dtype=I64)


# ---------------------------------------------------------------- weights (section 3, 11)

def quant(pi):
    """FlashProve's rule (docs/model.md 11.4) in float64: e is the largest integer with
    RNE(2^e mx) <= 4,095, w = RNE(2^e pi)."""
    mx = float(pi.abs().max())
    assert mx > 0
    e = math.floor(math.log2(4095.0 / mx))
    while round(mx * 2.0 ** (e + 1)) <= 4095:
        e += 1
    while round(mx * 2.0**e) > 4095:
        e -= 1
    w = torch.round(pi * 2.0**e).to(I64)  # round half to even
    assert int(w.abs().max()) <= 4095
    return w, e


DEFAULT_VARIANT = dict(
    conv_silu="ts",     # 'ts': FlashProve's Ts (out exponent 6, smax 4,095) after the conv; 'fine': fitted
    mlp_silu="ts",      # likewise for the MLP's gate
    z_silu="ts",        # likewise for the gated norm's silu(z)
    decay="perhead",    # 'perhead': committed table per V head; 'public': softplus + fine exp tables
    state_bits=21,      # the state cell's fitted maximum is at most 2^state_bits
    ed=15,              # exponent of the decay gamma
)


class IntModel:
    def __init__(self, cfg, W, scales, variant=None):
        self.cfg = cfg
        self.v = dict(DEFAULT_VARIANT, **(variant or {}))
        self.sc = scales
        d = cfg["hidden_size"]
        self.d = d
        eres = scales["e_res"]
        self.eps_stream = max(1, round(d * cfg["rms_norm_eps"] * 4.0**eres))
        self.Emb = torch.round(W["embed_tokens.weight"] * 2.0**eres).to(I64)
        assert int(self.Emb.abs().max()) < 1 << 30
        self.L = []
        cs = 12
        self.cs = cs
        self.Ts = silu_table()
        self.Sig = sigmoid_table()
        self.EX = softmax_table()
        self.fine_silu = {}
        for l, kind in enumerate(cfg["layer_types"]):
            p = f"layers.{l}."
            g1 = (1 + W[p + "input_layernorm.weight"]) * math.sqrt(d)
            g2 = (1 + W[p + "post_attention_layernorm.weight"]) * math.sqrt(d)
            E = scales["layers"][l]
            Lw = dict(kind=kind, E=E)
            if kind == "linear_attention":
                self._convert_gdn(Lw, W, p + "linear_attn.", g1, E)
            else:
                self._convert_attn(Lw, W, p + "self_attn.", g1, E)
            # MLP: FlashProve's dense layer
            Lw["Wg"], eg_ = quant(W[p + "mlp.gate_proj.weight"].T * g2[:, None])
            Lw["Wu"], eu_ = quant(W[p + "mlp.up_proj.weight"].T * g2[:, None])
            Lw["Wd"], ed_ = quant(W[p + "mlp.down_proj.weight"].T)
            Lw["M2"], Lw["K2"] = 32 + E["n2"], 32
            Lw["Ts_mlp"], E_s, Lw["eg_mlp"] = self._silu_for(self.v["mlp_silu"], E, "mlp_s", "mlp_gk")
            Lw["kg"] = E["n2"] + eg_ - Lw["eg_mlp"]
            Lw["ku"] = E["n2"] + eu_ - E["mlp_u"]
            Lw["kd"] = E_s + E["mlp_u"] + ed_ - eres
            Lw["E_mlp_s"] = E_s
            self.L.append(Lw)
        gF = (1 + W["norm.weight"]) * math.sqrt(d)
        self.Wh, eh = quant(W["lm_head.weight"].T * gF[:, None])
        self.MF, self.KF = 32 + scales["nF"], 32
        self.E_logit = scales["nF"] + eh
        for Lw in self.L:
            for k, val in Lw.items():
                if k.startswith("k") and isinstance(val, int) and k not in ("kind",):
                    assert val >= 1, (k, val)

    def _silu_for(self, mode, E, out_site, key_site):
        """(table, output exponent, key exponent). 'ts': FlashProve's Ts (key 8, output 6). 'fine': key
        and output exponents fitted at this site (INTEGER_MODEL.md 4.1), smax 4,095 as in Ts."""
        if mode == "ts":
            return self.Ts, 6, 8
        eg, eo = E[key_site + "_eg"], E[out_site + "_eo"]
        if (eg, eo) not in self.fine_silu:
            self.fine_silu[(eg, eo)] = silu_table(eg, eo, 4095)
        return self.fine_silu[(eg, eo)], eo, eg

    def _convert_gdn(self, Lw, W, p, g1, E):
        c = self.cfg
        nk, nv, dk, dv = (c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"],
                          c["linear_value_head_dim"])
        kd = nk * dk
        Wqkv = W[p + "in_proj_qkv.weight"].T * g1[:, None]
        conv = W[p + "conv1d.weight"][:, 0, :]
        eres = self.sc["e_res"]
        Lw["M1"], Lw["K1"] = 32 + E["n1"], 32
        for name, sl in (("q", slice(0, kd)), ("k", slice(kd, 2 * kd)), ("v", slice(2 * kd, None))):
            Wm, e = quant(Wqkv[:, sl])
            Lw["Wc" + name] = Wm
            Lw["kc" + name] = E["n1"] + e - E["c" + name]
            Cw, ec = quant(conv[sl])
            Lw["C" + name] = Cw  # (channels, 4)
            Lw["Ts_" + name], Lw["E_s" + name], Lw["eg_" + name] = self._silu_for(
                self.v["conv_silu"], E, "s" + name, "conv" + name)
            Lw["kconv" + name] = E["c" + name] + ec - Lw["eg_" + name]
        Lw["Wz"], ez = quant(W[p + "in_proj_z.weight"].T * g1[:, None])
        Lw["Ts_z"], Lw["E_sz"], Lw["eg_z"] = self._silu_for(self.v["z_silu"], E, "sz", "zk")
        Lw["kz"] = E["n1"] + ez - Lw["eg_z"]
        Lw["Wb"], eb = quant(W[p + "in_proj_b.weight"].T * g1[:, None])
        Lw["kb"] = E["n1"] + eb - 8
        Lw["Wa"], ea = quant(W[p + "in_proj_a.weight"].T * g1[:, None])
        Lw["ka"] = E["n1"] + ea - 8
        ed = self.v["ed"]
        if self.v["decay"] == "perhead":
            Lw["D"] = torch.stack([decay_table(W[p + "A_log"][h], W[p + "dt_bias"][h], 8, ed) for h in range(nv)])
        else:
            # public tables: sp = SP[aw + db_h] (db_h = RNE(256 dt_bias_h), a committed integer per head),
            # u = rq(Aq_h sp, kA_h) at exponent 12, gamma = EXd[u]
            self.SP = getattr(self, "SP", None)
            if self.SP is None:
                self.SP = softplus_table(8, 8)
                self.EXd = exp_table(ed, 12)
            Lw["db"] = torch.round(W[p + "dt_bias"] * 256).to(I64)
            A = torch.exp(W[p + "A_log"])
            Aq, kA = [], []
            for h in range(nv):
                # A_h = Aq_h 2^-eA_h with Aq_h in 2,048 .. 4,095; u = rq(Aq sp, eA + 8 - 12)
                eA = math.floor(math.log2(4095.0 / float(A[h])))
                Aq.append(int(round(float(A[h]) * 2.0**eA)))
                kA.append(eA + 8 - 12)
            Lw["Aq"], Lw["kA"] = torch.tensor(Aq, dtype=I64), kA
        # L2 norms of q and k (no 1/sqrt(dk): INTEGER_MODEL.md 6.6)
        Lw["Mq"], Lw["Kq"] = 32 + E["qn"], 32
        Lw["Mk"], Lw["Kk"] = 32 + E["kn"], 32
        Lw["eps_q"] = max(1, round(1e-6 * 4.0 ** Lw["E_sq"]))
        Lw["eps_k"] = max(1, round(1e-6 * 4.0 ** Lw["E_sk"]))
        ES = E["S"]
        Lw["ko"] = E["qn"] + ES - E["o"]
        Lw["Mg"], Lw["Kg"] = 32 + E["gn"], 32
        Lw["eps_g"] = max(1, round(dv * dk * c["rms_norm_eps"] * 4.0 ** E["o"]))
        gn_gain = W[p + "norm.weight"].repeat(nv) * math.sqrt(dv)
        Lw["Wout"], eout = quant(W[p + "out_proj.weight"].T * gn_gain[:, None])
        Lw["kout"] = E["gn"] + Lw["E_sz"] + eout - eres

    def _convert_attn(self, Lw, W, p, g1, E):
        c = self.cfg
        nh, ng, dh = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        eres = self.sc["e_res"]
        Wqg = W[p + "q_proj.weight"].reshape(nh, 2 * dh, -1)
        Wq = Wqg[:, :dh].reshape(nh * dh, -1).T * g1[:, None]
        Wgt = Wqg[:, dh:].reshape(nh * dh, -1).T * g1[:, None]
        Lw["M1"], Lw["K1"] = 32 + E["n1"], 32
        Lw["Wq"], eq = quant(Wq)
        Lw["kq"] = E["n1"] + eq - E["qw"]
        Lw["Wk"], ek = quant(W[p + "k_proj.weight"].T * g1[:, None])
        Lw["kk"] = E["n1"] + ek - E["kw"]
        Lw["Wv"], ev = quant(W[p + "v_proj.weight"].T * g1[:, None])
        Lw["kv"] = E["n1"] + ev - E["v"]
        Lw["Wgt"], egt = quant(Wgt)
        Lw["kgt"] = E["n1"] + egt - 8
        Lw["Mqn"], Lw["Kqn"] = 32 + E["qna"], 32
        Lw["Mkn"], Lw["Kkn"] = 32 + E["kna"], 32
        Lw["eps_qn"] = max(1, round(dh * c["rms_norm_eps"] * 4.0 ** E["qw"]))
        Lw["eps_kn"] = max(1, round(dh * c["rms_norm_eps"] * 4.0 ** E["kw"]))
        Gq, egq = quant(1 + W[p + "q_norm.weight"])
        Gk, egk = quant((1 + W[p + "k_norm.weight"]) * math.sqrt(dh))
        Lw["Gq"], Lw["Gk"] = Gq, Gk
        Lw["kqr"] = E["qna"] + egq + self.cs - E["qr"]
        Lw["kkr"] = E["kna"] + egk + self.cs - E["kr"]
        Lw["sh"] = E["qr"] + E["kr"] - 8
        assert Lw["sh"] >= 0
        Wo, eo = quant(W[p + "o_proj.weight"].T)
        Lw["Wo"] = Wo
        Lw["ko"] = E["v"] + 12 + eo - eres  # o (exponent E_v) times sg = Sig / 16 (exponent 12)
        rp = c["rope_parameters"]
        rot = int(dh * rp["partial_rotary_factor"])
        Lw["rot"] = rot
        Lw["theta0"] = rp["rope_theta"]

    # ------------------------------------------------------------ forward

    def norm(self, x, M, K, eps, R, site, layer):
        """N(x; M, K, eps) on the last axis (FlashProve docs/model.md 5)."""
        Vx = (x * x).sum(-1, keepdim=True)
        assert int(Vx.max()) < (1 << 62)
        sigma = isqrt(Vx + eps)
        Rc = ((1 << M) + (sigma >> 1)) // sigma
        w = rq(x * Rc, K)
        R.check(site + "_w", layer, w, *TWO_LIMBS)
        R.clampstat(site, layer, w)
        return clamp(w, CELL)

    def silu_lookup(self, gw, table, R, site, layer):
        """FlashProve's gate path with gcl 1: gw = 256 gh + g0, key = 256 clamp(gh; 127) + g0."""
        g0 = low8(gw)
        gh = (gw - g0) >> 8
        R.check(site + "_gh", layer, gh, *GATE_HIGH)
        key = 256 * gh.clamp(-127, 127) + g0
        return table[key + KEY16]

    def sigmoid_lookup(self, bw, R, site, layer):
        R.check(site, layer, bw, *TWO_LIMBS)
        return self.Sig[bw.clamp(-KEY15, KEY15 - 1) + KEY15]

    def forward(self, tokens, rec=None, ranges=None):
        rec = rec or (lambda *a: None)
        R = ranges or _NoRanges()
        sc = self.sc
        eres = sc["e_res"]
        B, T = tokens.shape
        x = self.Emb[tokens]
        for l, Lw in enumerate(self.L):
            rec("x", l, x, eres)
            R.check("x", l, x, -STREAM, STREAM)
            E = Lw["E"]
            n1 = self.norm(x, Lw["M1"], Lw["K1"], self.eps_stream, R, "n1", l)
            rec("n1", l, n1, E["n1"])
            if Lw["kind"] == "linear_attention":
                x = x + self.gdn(Lw, n1, R, rec, l)
            else:
                x = x + self.attn(Lw, n1, R, rec, l)
            rec("x_mid", l, x, eres)
            R.check("x", l, x, -STREAM, STREAM)
            m = self.norm(x, Lw["M2"], Lw["K2"], self.eps_stream, R, "n2", l)
            rec("n2", l, m, E["n2"])
            gw = rq(iprod(m, Lw["Wg"]), Lw["kg"])
            rec("mlp_gk", l, gw, Lw["eg_mlp"])
            s = self.silu_lookup(gw, Lw["Ts_mlp"], R, "mlp_g", l)
            u = rq(iprod(m, Lw["Wu"]), Lw["ku"])
            R.check("mlp_u", l, u, *TWO_LIMBS)
            rec("mlp_u", l, u, E["mlp_u"])
            rec("mlp_s", l, s, Lw["E_mlp_s"])
            x = x + rq(iprod(s * u, Lw["Wd"]), Lw["kd"])
        rec("x_last", None, x, eres)
        aF = self.norm(x, self.MF, self.KF, self.eps_stream, R, "nF", None)
        rec("nF", None, aF, sc["nF"])
        lam = iprod(aF, self.Wh)
        rec("lam", None, lam, self.E_logit)
        return lam

    def gdn(self, Lw, n1, R, rec, l):
        c = self.cfg
        E = Lw["E"]
        nk, nv, dk, dv = (c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"],
                          c["linear_value_head_dim"])
        B, T, _ = n1.shape
        out = {}
        for name in ("q", "k", "v"):
            cw = rq(iprod(n1, Lw["Wc" + name]), Lw["kc" + name])
            R.check("c" + name + "_wide", l, cw, *TWO_LIMBS)
            R.clampstat("c" + name, l, cw)
            cc = clamp(cw, CELL)
            rec("c" + name, l, cc, E["c" + name])
            # causal depthwise conv, kernel 4, zero history: acc[t] = sum_tau C[tau] cc[t - 3 + tau]
            Cw = Lw["C" + name]
            K = Cw.shape[1]
            pad = torch.cat([torch.zeros(B, K - 1, cc.shape[-1], dtype=I64), cc], dim=1)
            acc = sum(Cw[:, tau] * pad[:, tau : tau + T, :] for tau in range(K))
            key = rq(acc, Lw["kconv" + name])
            rec("conv" + name, l, key, Lw["eg_" + name])
            s = self.silu_lookup(key, Lw["Ts_" + name], R, "conv" + name, l)
            rec("s" + name, l, s, Lw["E_s" + name])
            out[name] = s
        q = out["q"].reshape(B, T, nk, dk)
        k = out["k"].reshape(B, T, nk, dk)
        v = out["v"].reshape(B, T, nv, dv)
        qn = self.norm(q, Lw["Mq"], Lw["Kq"], Lw["eps_q"], R, "qn", l)
        kn = self.norm(k, Lw["Mk"], Lw["Kk"], Lw["eps_k"], R, "kn", l)
        rec("qn", l, qn, E["qn"])
        rec("kn", l, kn, E["kn"])
        rep = nv // nk
        qn = qn.repeat_interleave(rep, dim=2)
        kn = kn.repeat_interleave(rep, dim=2)
        # gates
        bw = rq(iprod(n1, Lw["Wb"]), Lw["kb"])
        rec("bk", l, bw, 8)
        beta = self.sigmoid_lookup(bw, R, "bk", l)  # exponent 16
        rec("beta", l, beta, 16)
        aw = rq(iprod(n1, Lw["Wa"]), Lw["ka"])
        rec("ak", l, aw, 8)
        ed = self.v["ed"]
        if self.v["decay"] == "perhead":
            R.check("ak", l, aw, -KEY16, KEY16 - 1)
            idx = aw.clamp(-KEY16, KEY16 - 1) + KEY16
            gamma = torch.stack([Lw["D"][h][idx[..., h]] for h in range(nv)], dim=-1)
        else:
            key = aw + Lw["db"]
            R.check("ak", l, key, -KEY16, KEY16 - 1)
            sp = self.SP[key.clamp(-KEY16, KEY16 - 1) + KEY16]  # exponent 8
            u = torch.stack([rq(Lw["Aq"][h] * sp[..., h], Lw["kA"][h]) if Lw["kA"][h] >= 1
                             else (Lw["Aq"][h] * sp[..., h]) << (-Lw["kA"][h]) for h in range(nv)], dim=-1)
            gamma = self.EXd[u.clamp(0, self.EXd.shape[0] - 1)]
        rec("gamma", l, gamma, ed)
        z = rq(iprod(n1, Lw["Wz"]), Lw["kz"])
        rec("zk", l, z, Lw["eg_z"])
        sz = self.silu_lookup(z, Lw["Ts_z"], R, "zk", l)
        rec("sz", l, sz.reshape(B, T, nv, dv), Lw["E_sz"])
        # the recurrence (INTEGER_MODEL.md 6.5), state S (B, nv, dk, dv) at exponent ES
        ES, Eq, Ek, Ev = E["S"], E["qn"], E["kn"], Lw["E_sv"]
        # S is held in a float64 tensor whose entries are integers; every intermediate below stays
        # under 2^53 while |S| and |delta| are under 2^25 (asserted after the loop), so each floor is
        # exact: num < 2^(15 + 25 + 11 + 1), Pk < dk 2^(25 + 11).
        S = torch.zeros(B, nv, dk, dv, dtype=F64)
        kf, qf = kn.to(F64), qn.to(F64)
        o = torch.zeros(B, T, nv, dv, dtype=I64)
        Smax = torch.zeros(B, T, dtype=I64)
        dmax = torch.zeros(B, T, dtype=I64)
        two_k = float(1 << (ed + Ek))
        half_k = float(1 << (ed + Ek - 1))
        for t in range(T):
            g_t = gamma[:, t, :, None]          # (B, nv, 1), exponent ed
            b_t = beta[:, t, :, None]           # exponent 16
            Pk = torch.einsum("bnij,bni->bnj", S, kf[:, t]).to(I64)   # sum_i S[i][j] k[i]: ES + Ek
            mem = rq(g_t * Pk, ed + Ek)                                 # gamma S^T k at ES
            dvv = (v[:, t] << (ES - Ev) if ES >= Ev else rq(v[:, t], Ev - ES)) - mem
            delta = rq(b_t * dvv, 16)                                   # beta (v - mem) at ES
            num = (g_t[..., None].to(F64) * S) * float(1 << Ek) + \
                (kf[:, t, :, :, None] * delta[:, :, None, :].to(F64)) * float(1 << ed)
            S = torch.floor((num + half_k) / two_k)                    # rq(gamma S 2^Ek + k delta 2^ed, ed + Ek)
            o[:, t] = rq(torch.einsum("bnij,bni->bnj", S, qf[:, t]).to(I64), Lw["ko"])
            Smax[:, t] = S.abs().flatten(1).amax(1).to(I64)
            dmax[:, t] = delta.abs().flatten(1).amax(1)
        assert int(Smax.max()) < 1 << 25 and int(dmax.max()) < 1 << 25, "outside the exact float64 range"
        # range conditions on S and delta, evaluated on each position's largest entry
        R.check("S", l, Smax, -THREE, THREE)
        R.check("delta", l, dmax, -THREE, THREE)
        rec("S_absmax", l, Smax, ES)
        rec("delta_absmax", l, dmax, ES)
        R.check("o", l, o, *TWO_LIMBS)
        rec("o", l, o, E["o"])
        gn = self.norm(o, Lw["Mg"], Lw["Kg"], Lw["eps_g"], R, "gn", l)
        rec("gn", l, gn, E["gn"])
        y = gn.reshape(B, T, nv * dv) * sz
        return rq(iprod(y, Lw["Wout"]), Lw["kout"])

    def attn(self, Lw, n1, R, rec, l):
        c = self.cfg
        E = Lw["E"]
        nh, ng, dh = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        B, T, _ = n1.shape
        qw = rq(iprod(n1, Lw["Wq"]), Lw["kq"]).reshape(B, T, nh, dh)
        kw = rq(iprod(n1, Lw["Wk"]), Lw["kk"]).reshape(B, T, ng, dh)
        R.check("qw", l, qw, *TWO_LIMBS)
        R.check("kw", l, kw, *TWO_LIMBS)
        rec("qw", l, qw, E["qw"])
        rec("kw", l, kw, E["kw"])
        vw = rq(iprod(n1, Lw["Wv"]), Lw["kv"]).reshape(B, T, ng, dh)
        R.check("vw", l, vw, *TWO_LIMBS)
        R.clampstat("v", l, vw)
        v = clamp(vw, CELL)
        rec("v", l, v, E["v"])
        gw = rq(iprod(n1, Lw["Wgt"]), Lw["kgt"]).reshape(B, T, nh, dh)
        rec("gk", l, gw, 8)
        sg = self.sigmoid_lookup(gw, R, "gk", l) >> 4  # Sig is a multiple of 16: exponent 12
        rec("sg", l, sg, 12)
        qn = self.norm(qw, Lw["Mqn"], Lw["Kqn"], Lw["eps_qn"], R, "qna", l)
        kn = self.norm(kw, Lw["Mkn"], Lw["Kkn"], Lw["eps_kn"], R, "kna", l)
        rec("qna", l, qn, E["qna"])
        rec("kna", l, kn, E["kna"])
        # gain, then partial rotary (pairs i, i + rot/2 for i < rot/2; others times 2^cs), one rq
        rot = Lw["rot"]
        Ct, St = rope_tables(T, rot, self.cs, Lw["theta0"])

        def rope(A):
            h = rot // 2
            C = Ct[None, :, None, :]
            S = St[None, :, None, :]
            a0, a1, ap = A[..., :h], A[..., h:rot], A[..., rot:]
            return torch.cat([C * a0 - S * a1, S * a0 + C * a1, ap << self.cs], dim=-1)

        qp = rq(rope(qn * Lw["Gq"]), Lw["kqr"])
        kp = rq(rope(kn * Lw["Gk"]), Lw["kkr"])
        R.check("qr_wide", l, qp, *TWO_LIMBS)
        R.check("kr_wide", l, kp, *TWO_LIMBS)
        R.clampstat("qr", l, qp)
        R.clampstat("kr", l, kp)
        q, k = clamp(qp, CELL), clamp(kp, CELL)
        rec("qr", l, q, E["qr"])
        rec("kr", l, k, E["kr"])
        rep = nh // ng
        k = k.repeat_interleave(rep, dim=2)
        vv = v.repeat_interleave(rep, dim=2)
        s = torch.einsum("bthc,bshc->bhts", q.to(F64), k.to(F64)).round().to(I64)  # |s| < 2^53
        causal = torch.ones(T, T, dtype=torch.bool).tril()
        s = torch.where(causal, s, -(1 << 62))
        m = s.amax(-1, keepdim=True)
        u = (m - s) >> Lw["sh"]
        u0 = self.EX.shape[0] - 1
        e = self.EX[u.clamp(max=u0)]
        Z = e.sum(-1, keepdim=True)
        acc = torch.einsum("bhts,bshc->bhtc", e.to(F64), vv.to(F64)).round().to(I64)
        o = torch.div(2 * acc + Z, 2 * Z, rounding_mode="floor").permute(0, 2, 1, 3)  # (B, T, nh, dh)
        rec("o_att", l, o, E["v"])
        y = (o * sg).reshape(B, T, nh * dh)
        return rq(iprod(y, Lw["Wo"]), Lw["ko"])
