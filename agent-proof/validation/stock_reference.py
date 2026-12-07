"""Token-for-token check of the generator against the unmodified reference load path.

Loads the 3B worktree's integer model exactly as llama32/greedy.py does (load_from_folder, stock
BlockWeights with all 32 routed experts kept as blocks, on the CPU; about 40 GB of host memory) and
computes the greedy choice at every position of each full T-token window that the demo proved.
Compares it with the generator's own choices (CompactBlockWeights; GPU and CPU runs).

usage: stock_reference.py WINDOWS.json OUT.json
WINDOWS.json: [{"label", "window": [T ids], "r", "e", "reply": [ids]}, ...]
"""
import json
import os
import shutil
import sys
import tempfile
import time

import torch

REF = "/home/jc2301/Projects/signed-model-output/wt-llama32-3b/integrations/vllm/integer_model"
sys.path.insert(0, REF)
sys.dont_write_bytecode = True
from integer_model.model import load_from_folder  # noqa: E402

kit, gg = "/home/jc2301/fp3b-runs/s3b/config", "/home/jc2301/fp3b-runs/gguf_L28"
windows = json.load(open(sys.argv[1]))
folder = tempfile.mkdtemp(prefix="im")
for f in ("policy.txt", "KL.bin"):
    shutil.copy(os.path.join(kit, f), folder)
json.dump({"weights": "blocks", "weight_settings": {"blocks": "gguf", "setup_folder": gg,
           "shards": [os.path.join(gg, "model.gguf")], "check_free_memory": False}},
          open(os.path.join(folder, "integer_model.json"), "w"))
torch.set_num_threads(12)
t0 = time.time()
im = load_from_folder(folder, "cpu")
print(f"stock reference loaded in {time.time() - t0:.0f} s", flush=True)
out = []
for w in windows:
    seq = im.new_sequence()
    t0 = time.time()
    ch = [int(c) for c in im.extend(seq, w["window"])]
    im.free(seq)
    r, e = w["r"], w["e"]
    out.append({"label": w["label"], "choices": ch, "reply_matches": ch[r:e] == w["reply"],
                "seconds": round(time.time() - t0, 1)})
    print(w["label"], "reply tokens equal stock reference's greedy choices:", ch[r:e] == w["reply"], flush=True)
json.dump(out, open(sys.argv[2], "w"))
shutil.rmtree(folder)
