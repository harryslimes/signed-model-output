"""One GPU generation run (meant to be started under flock on the GPU lock).

usage: python -m agentproof.gen_cli DEPLOYMENT.json JOB.json OUT.json

JOB.json: {"context": [ids], "max_tokens": n|null}
OUT.json: {"reply": [ids], "ended": bool, "seconds": s, "tok_per_s": x,
           "window_check": {...}}  -- the window check runs one prefill over the full T-token
window the prover will see (context + reply + filler) and requires (a) no range condition fails at
any of the T positions, padding included, and (b) the teacher-forced greedy choice at every checked
position equals the reply token (prefill and decode agree).
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from agentproof.intgen import Generator, RangeConditionFailed  # noqa: E402
from agentproof.request import FILL  # noqa: E402


def main():
    dep = json.load(open(sys.argv[1]))
    job = json.load(open(sys.argv[2]))
    g = Generator(dep["config_dir"], dep["gguf_dir"], device=job.get("device", "cuda"),
                  verify_sums=job.get("verify_sums", True), log=lambda s: print(s, file=sys.stderr))
    out = {"load_seconds": round(g.load_seconds, 1), "device": job.get("device", "cuda")}
    if "teacher_forced" in job:
        t0 = time.monotonic()
        out["choices"] = g.teacher_forced(job["teacher_forced"])
        out["seconds"] = round(time.monotonic() - t0, 2)
    else:
        ctx = job["context"]
        reply, ended, secs, _ = g.greedy(ctx, set(dep["end_tokens"]), job.get("max_tokens"))
        out.update(reply=reply, ended=ended, seconds=round(secs, 2),
                   tok_per_s=round(len(reply) / secs, 3))
        window = ctx + reply + [FILL] * (g.T - len(ctx) - len(reply))
        wc = {"T": g.T}
        try:
            ch = g.teacher_forced(window)
            P = len(ctx)
            wc["range_conditions"] = "hold at all T positions"
            wc["teacher_forced_equals_reply"] = ch[P - 1:P - 1 + len(reply)] == reply
        except RangeConditionFailed as f:
            wc["range_conditions"] = f"FAIL at position {f.position}, condition {f.condition}"
            wc["teacher_forced_equals_reply"] = None
        out["window_check"] = wc
    json.dump(out, open(sys.argv[3], "w"))


if __name__ == "__main__":
    main()
