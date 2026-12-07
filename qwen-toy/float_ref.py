"""A minimal float64 forward pass of the toy Qwen3.5 text model, written from the equations of
Transformers' modeling_qwen3_5.py (Qwen3_5DecoderLayer, Qwen3_5GatedDeltaNet with the recurrent form
of the gated delta rule, Qwen3_5Attention with its output gate, q/k norms and partial rotary,
Qwen3_5MLP, the zero-centred RMSNorm and the gated RMSNorm).

forward(W, tokens, rec=None) takes the weights dict (load_weights) and an int tensor (B, T) of token
ids and returns the logits (B, T, V) in float64. rec(name, layer, tensor) receives intermediate values
under the same names as the integer model (integer_model.py), in the integer model's units: for
example "n1" is x / sqrt(sum x^2 + d eps), the norm's output before its gain and before the factor
sqrt(d), and "o" is the recurrence output computed with the unscaled unit query (the integer model
drops the factor 1/sqrt(dk) and corrects the gated norm's epsilon instead; INTEGER_MODEL.md, 6.6).
Every value recorded has its float shape with the batch first.

Run as a script, it compares the logits with Transformers' own forward pass (float32) on held-out
windows and prints the largest absolute difference.
"""

import json
import math
import os
import sys

import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
F64 = torch.float64


def load_weights(ckpt=f"{HERE}/ckpt"):
    cfg = json.load(open(f"{ckpt}/config.json"))
    sd = load_file(f"{ckpt}/model.safetensors")
    W = {k.removeprefix("model."): v.to(F64) for k, v in sd.items()}
    if "lm_head.weight" not in W:  # tied
        W["lm_head.weight"] = W["embed_tokens.weight"]
    return cfg, W


def _rec_none(name, layer, t):
    pass


def silu(x):
    return x * torch.sigmoid(x)


def norm_root_sum(x, eps_sum):
    """x / sqrt(sum x^2 + eps_sum) over the last axis: the unit that the integer norm outputs."""
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + eps_sum)


def rope_tables(cfg, T):
    rp = cfg["rope_parameters"]
    dh = cfg["head_dim"]
    rot = int(dh * rp["partial_rotary_factor"])
    inv = 1.0 / (rp["rope_theta"] ** (torch.arange(0, rot, 2, dtype=F64) / rot))
    ang = torch.arange(T, dtype=F64)[:, None] * inv[None, :]
    return torch.cos(ang), torch.sin(ang), rot


def apply_rope(x, cos, sin, rot):
    """x (B, T, H, dh). rotate_half on the first rot dims: pairs (i, i + rot/2)."""
    h = rot // 2
    x1, x2, xp = x[..., :h], x[..., h:rot], x[..., rot:]
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, xp], dim=-1)


def forward(cfg, W, tokens, rec=None):
    rec = rec or _rec_none
    B, T = tokens.shape
    d = cfg["hidden_size"]
    eps = cfg["rms_norm_eps"]
    x = W["embed_tokens.weight"][tokens]
    for l, kind in enumerate(cfg["layer_types"]):
        p = f"layers.{l}."
        rec("x", l, x)
        n1 = norm_root_sum(x, d * eps)
        rec("n1", l, n1)
        h = n1 * math.sqrt(d) * (1 + W[p + "input_layernorm.weight"])
        if kind == "linear_attention":
            x = x + gated_deltanet(cfg, W, p + "linear_attn.", h, l, rec)
        else:
            x = x + gated_attention(cfg, W, p + "self_attn.", h, l, rec)
        rec("x_mid", l, x)
        n2 = norm_root_sum(x, d * eps)
        rec("n2", l, n2)
        h = n2 * math.sqrt(d) * (1 + W[p + "post_attention_layernorm.weight"])
        gk = h @ W[p + "mlp.gate_proj.weight"].T
        u = h @ W[p + "mlp.up_proj.weight"].T
        s = silu(gk)
        rec("mlp_gk", l, gk)
        rec("mlp_u", l, u)
        rec("mlp_s", l, s)
        x = x + (s * u) @ W[p + "mlp.down_proj.weight"].T
    rec("x_last", None, x)
    nF = norm_root_sum(x, d * eps)
    rec("nF", None, nF)
    h = nF * math.sqrt(d) * (1 + W["norm.weight"])
    lam = h @ W["lm_head.weight"].T
    rec("lam", None, lam)
    return lam


def gated_deltanet(cfg, W, p, h, l, rec):
    B, T, d = h.shape
    nk, nv = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
    dk, dv = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
    eps = cfg["rms_norm_eps"]
    kd, vd = nk * dk, nv * dv
    qkv = h @ W[p + "in_proj_qkv.weight"].T  # (B, T, 2kd + vd)
    z = h @ W[p + "in_proj_z.weight"].T
    b = h @ W[p + "in_proj_b.weight"].T
    a = h @ W[p + "in_proj_a.weight"].T
    for name, t in (("cq", qkv[..., :kd]), ("ck", qkv[..., kd : 2 * kd]), ("cv", qkv[..., 2 * kd :]),
                    ("zk", z), ("bk", b), ("ak", a)):
        rec(name, l, t)
    # causal depthwise conv, kernel K, zero left padding: out[t] = sum_tau w[tau] x[t - K + 1 + tau]
    w = W[p + "conv1d.weight"][:, 0, :]  # (C, K)
    K = w.shape[1]
    xp = torch.cat([torch.zeros(B, K - 1, qkv.shape[-1], dtype=F64), qkv], dim=1)
    conv = sum(w[:, tau] * xp[:, tau : tau + T, :] for tau in range(K))
    rec("convq", l, conv[..., :kd])
    rec("convk", l, conv[..., kd : 2 * kd])
    rec("convv", l, conv[..., 2 * kd :])
    sa = silu(conv)
    q, k, v = sa[..., :kd], sa[..., kd : 2 * kd], sa[..., 2 * kd :]
    rec("sq", l, q)
    rec("sk", l, k)
    rec("sv", l, v)
    q = q.reshape(B, T, nk, dk)
    k = k.reshape(B, T, nk, dk)
    v = v.reshape(B, T, nv, dv)
    # l2norm(x, eps=1e-6) = x / sqrt(sum x^2 + 1e-6); the 1/sqrt(dk) on q is left out (see docstring)
    qn = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    kn = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    rec("qn", l, qn)
    rec("kn", l, kn)
    rep = nv // nk
    qn = qn.repeat_interleave(rep, dim=2)
    kn = kn.repeat_interleave(rep, dim=2)
    beta = torch.sigmoid(b)
    A = torch.exp(W[p + "A_log"])
    g = -A * torch.nn.functional.softplus(a + W[p + "dt_bias"])
    gamma = torch.exp(g)
    rec("beta", l, beta)
    rec("gamma", l, gamma)
    S = torch.zeros(B, nv, dk, dv, dtype=F64)
    o = torch.zeros(B, T, nv, dv, dtype=F64)
    Smax = torch.zeros(B, T, dtype=F64)
    dmax = torch.zeros(B, T, dtype=F64)
    for t in range(T):
        S = S * gamma[:, t, :, None, None]
        mem = torch.einsum("bnij,bni->bnj", S, kn[:, t])
        delta = (v[:, t] - mem) * beta[:, t, :, None]
        S = S + kn[:, t, :, :, None] * delta[:, :, None, :]
        o[:, t] = torch.einsum("bnij,bni->bnj", S, qn[:, t])
        Smax[:, t] = S.abs().flatten(1).amax(1)
        dmax[:, t] = delta.abs().flatten(1).amax(1)
    rec("S_absmax", l, Smax)
    rec("delta_absmax", l, dmax)
    rec("o", l, o)
    # gated RMSNorm: weight * o / sqrt(mean o^2 + eps) * silu(z). With the unscaled query, o is
    # sqrt(dk) times the model's, so the epsilon on the sum of squares becomes dv * dk * eps.
    gn = norm_root_sum(o, dv * dk * eps)
    rec("gn", l, gn)
    z = z.reshape(B, T, nv, dv)
    sz = silu(z)
    rec("sz", l, sz)
    y = gn * math.sqrt(dv) * W[p + "norm.weight"] * sz
    return y.reshape(B, T, vd) @ W[p + "out_proj.weight"].T


def gated_attention(cfg, W, p, h, l, rec):
    B, T, d = h.shape
    nh, ng, dh = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    qg = (h @ W[p + "q_proj.weight"].T).reshape(B, T, nh, 2 * dh)
    q, gate = qg[..., :dh], qg[..., dh:]
    k = (h @ W[p + "k_proj.weight"].T).reshape(B, T, ng, dh)
    v = (h @ W[p + "v_proj.weight"].T).reshape(B, T, ng, dh)
    rec("qw", l, q)
    rec("kw", l, k)
    rec("v", l, v)
    rec("gk", l, gate)
    qn = norm_root_sum(q, dh * eps)
    kn = norm_root_sum(k, dh * eps)
    rec("qna", l, qn)
    rec("kna", l, kn)
    # q_norm output (q/rms)(1+w) = qn sqrt(dh)(1+w); the score scale 1/sqrt(dh) cancels sqrt(dh)
    qs = qn * (1 + W[p + "q_norm.weight"])
    ks = kn * math.sqrt(dh) * (1 + W[p + "k_norm.weight"])
    cos, sin, rot = rope_tables(cfg, T)
    qr = apply_rope(qs, cos, sin, rot)
    kr = apply_rope(ks, cos, sin, rot)
    rec("qr", l, qr)
    rec("kr", l, kr)
    rep = nh // ng
    kr = kr.repeat_interleave(rep, dim=2)
    vv = v.repeat_interleave(rep, dim=2)
    s = torch.einsum("bthc,bshc->bhts", qr, kr)
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    s = s.masked_fill(~mask, float("-inf"))
    pr = torch.softmax(s, dim=-1)
    o = torch.einsum("bhts,bshc->bthc", pr, vv)
    rec("o_att", l, o)
    sg = torch.sigmoid(gate)
    rec("sg", l, sg)
    return (o * sg).reshape(B, T, nh * dh) @ W[p + "o_proj.weight"].T


def compare_with_transformers(ckpt=f"{HERE}/ckpt", n=16):
    import numpy as np
    from transformers import Qwen3_5ForCausalLM

    cfg, W = load_weights(ckpt)
    toks = torch.from_numpy(np.load(f"{HERE}/data/heldout.npy")[:n]).long()
    model = Qwen3_5ForCausalLM.from_pretrained(ckpt, dtype=torch.float32).eval()
    with torch.no_grad():
        hf = model(input_ids=toks, use_cache=False).logits.to(F64)
        hf64 = Qwen3_5ForCausalLM.from_pretrained(ckpt, dtype=torch.float64).eval()(
            input_ids=toks, use_cache=False).logits
    ours = forward(cfg, W, toks)
    d32 = (ours - hf).abs().max().item()
    d64 = (ours - hf64).abs().max().item()
    agree = (ours.argmax(-1) == hf.argmax(-1)).double().mean().item()
    return {"windows": n, "max_abs_logit_diff_vs_hf_fp32": d32, "max_abs_logit_diff_vs_hf_fp64": d64,
            "logit_absmax": ours.abs().max().item(), "top1_agreement_vs_hf_fp32": agree}


if __name__ == "__main__":
    print(json.dumps(compare_with_transformers(sys.argv[1] if len(sys.argv) > 1 else f"{HERE}/ckpt"), indent=1))
