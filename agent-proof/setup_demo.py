#!/usr/bin/env python3
"""Creates the demo's keys, deployment file and pinned registry (idempotent).

usage: setup_demo.py [DEPLOYMENT_NAME]     (default s3b-T64; see deploy/*.json)

- keys/<agent>.key  Ed25519 private keys (0600), for agent-A, agent-B and an unregistered mallory.
- pinned/<commitment_id>/{config,ivk}  the receiver's pinned copies of the three public
  configuration files and the public key directory (key.bin, leaf/*.bin), copied once from the
  commitment directory. In a real deployment these come from the party that vouches for the model,
  over a channel the sender does not control, before any prompt is sent.
- registry.json  agent ID -> Ed25519 public key + pinned commitments (ID, config hashes, window T,
  tokenizer hash, end tokens, accepted proof of work).
"""

import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from agentproof import envelope as E  # noqa: E402
from agentproof.agent import config_hashes  # noqa: E402
from agentproof.request import window_T  # noqa: E402


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "s3b-T64"
    dep_path = os.path.join(HERE, "deploy", f"{name}.json")
    dep = json.load(open(dep_path))
    os.makedirs(os.path.join(HERE, "keys"), mode=0o700, exist_ok=True)
    pubs = {}
    for agent in ("agent-A", "agent-B", "mallory"):
        p = os.path.join(HERE, "keys", f"{agent}.key")
        k = E.load_key(p) if os.path.exists(p) else E.new_key(p)
        pubs[agent] = E.public_hex(k)
    cid = dep["commitment_id"]
    pin = os.path.join(HERE, "pinned", cid)
    if not os.path.exists(pin):
        os.makedirs(os.path.join(pin, "config"))
        for f in ("policy.txt", "KL.bin", "layout.txt"):
            shutil.copyfile(os.path.join(dep["config_dir"], f), os.path.join(pin, "config", f))
        shutil.copytree(dep["public_key_dir"], os.path.join(pin, "ivk"))
    hashes = config_hashes(os.path.join(pin, "config"))
    if hashes != dep["config_sha256"]:
        raise SystemExit(f"pinned config hashes {hashes} differ from the deployment's {dep['config_sha256']}")
    entry = {
        "config_sha256": hashes,
        "config_dir": os.path.join(pin, "config"),
        "public_key_dir": os.path.join(pin, "ivk"),
        "window_T": window_T(os.path.join(pin, "config", "policy.txt")),
        "tokenizer_sha256": E.sha256_hex(open(dep["tokenizer"], "rb").read()),
        "end_tokens": dep["end_tokens"],
        "chat_format": "llama3-chat-nosystem-v1",
        "proof_of_work_bits": 32,
        "model": dep.get("model_note", ""),
    }
    reg = {"note": "Pinned by each receiver's operator before any prompt; never taken from a sender.",
           "agents": {a: {"ed25519_pub": pubs[a], "key_id": E.key_id(pubs[a]),
                          "commitments": {cid: entry}, "vouched_commitments": {}}
                      for a in ("agent-A", "agent-B")}}
    json.dump(reg, open(os.path.join(HERE, "registry.json"), "w"), indent=1)
    print(f"registry.json written: agents A, B pinned to commitment {cid}; window T={entry['window_T']}")


if __name__ == "__main__":
    main()
