"""Collects the proved windows of a demo run (from its signed messages) for the token-for-token
comparisons, and compares the GPU-generated replies with the CPU run (validation/cpu_planet.json).

usage: collect_windows.py DEMO_OUT_DIR WINDOWS.json [CPU_RUN.json]
"""
import base64
import json
import os
import struct
import sys

out, dst = sys.argv[1], sys.argv[2]
wins = []
for f in sorted(os.listdir(os.path.join(out, "messages"))):
    if f.startswith("00"):
        continue
    b = json.load(open(os.path.join(out, "messages", f)))["body"]
    req = base64.b64decode(b["proof"]["request_b64"])
    words = list(struct.unpack("<%dI" % (len(req) // 4), req))
    toks, r, e = words[:-2], words[-2], words[-1]
    wins.append({"label": f, "window": toks, "r": r, "e": e, "reply": b["reply"]["token_ids"],
                 "context": toks[: r + 1]})
json.dump(wins, open(dst, "w"))
print(f"{len(wins)} windows written to {dst}")
if len(sys.argv) > 3:
    cpu = json.load(open(sys.argv[3]))
    for w, c in zip(wins, cpu):
        print(f"{w['label']}: context equal {w['context'] == c['context']}, "
              f"GPU reply == CPU reply: {w['reply'] == c['reply']} ({len(w['reply'])} tokens)")
