"""Train the toy Qwen3.5 text model with the Hugging Face Transformers implementation.

Usage: python train.py [--steps N] [--out ckpt]

Writes ckpt/ (config.json, model.safetensors, tokenizer files), ckpt/train_log.txt and
ckpt/samples.txt. GPU memory is capped at about 6 GB (set_per_process_memory_fraction).
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast, Qwen3_5ForCausalLM

from toy_config import toy_config

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default=f"{HERE}/ckpt")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, 6e9 / total))
        torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(args.out, exist_ok=True)

    cfg = toy_config()
    model = Qwen3_5ForCausalLM(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print("parameters", n_params)

    data = np.memmap(f"{HERE}/data/train.bin", dtype=np.uint16, mode="r")
    val = np.fromfile(f"{HERE}/data/val.bin", dtype=np.uint16)
    rng = np.random.default_rng(0)

    def batch(src, n):
        ix = rng.integers(0, len(src) - args.seq - 1, n)
        x = np.stack([src[i : i + args.seq + 1] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(dev)

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.dim() < 2 or "norm" in name or "A_log" in name or "dt_bias" in name else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )
    warm = 200

    def lr_at(s):
        if s < warm:
            return args.lr * (s + 1) / warm
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / (args.steps - warm))))

    log = open(f"{args.out}/train_log.txt", "w")
    t0 = time.time()
    model.train()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        xb = batch(data, args.batch)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            # HF's causal-LM loss shifts the labels itself
            out = model(input_ids=xb[:, :-1], labels=xb[:, :-1], use_cache=False)
        loss = out.loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == args.steps - 1:
            model.eval()
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
                vb = batch(val, 64)
                vl = model(input_ids=vb[:, :-1], labels=vb[:, :-1], use_cache=False).loss.item()
            model.train()
            line = f"step {step} loss {loss.item():.4f} val {vl:.4f} lr {lr_at(step):.2e} t {time.time() - t0:.0f}s"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
    train_seconds = time.time() - t0

    model.eval()
    model.save_pretrained(args.out)
    tok = PreTrainedTokenizerFast(
        tokenizer_file=f"{HERE}/tokenizer/tokenizer.json", eos_token="<|endoftext|>", bos_token="<|endoftext|>"
    )
    tok.save_pretrained(args.out)
    prompts = ["Once upon a time", "Lily and Tom went to the park.", "The little dog was sad because",
               "One day, a big bear", "Sam wanted to fly"]
    with open(f"{args.out}/samples.txt", "w") as f:
        for p in prompts:
            ids = torch.tensor([[0] + tok.encode(p)], device=dev)
            g = model.generate(ids, max_new_tokens=63 - ids.shape[1] + 1, do_sample=False, use_cache=True,
                               eos_token_id=None, pad_token_id=0)
            text = tok.decode(g[0, 1:])
            f.write(f"[greedy] {text}\n\n")
            torch.manual_seed(1)
            g = model.generate(ids, max_new_tokens=100, do_sample=True, temperature=0.8, top_k=50,
                               use_cache=True, pad_token_id=0)
            f.write(f"[sampled T=0.8] {tok.decode(g[0, 1:])}\n\n")
    json.dump({"parameters": n_params, "train_seconds": train_seconds, "steps": args.steps,
               "batch": args.batch, "seq": args.seq, "tokens": args.steps * args.batch * args.seq},
              open(f"{args.out}/train_info.json", "w"), indent=1)
    print(open(f"{args.out}/samples.txt").read())


if __name__ == "__main__":
    main()
