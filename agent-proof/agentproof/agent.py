"""An agent: holds a key, a pinned registry of peers, and its own copy of each conversation.
Sends proved, signed replies and checks received ones (PROTOCOL.md)."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

from . import envelope as E
from . import request as R
from . import verify as V
from .chat import FORMAT_ID, Tokenizer, render_context

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(HERE, ".venv", "bin", "python")
MAX_SKEW_S = 3600  # a reply's timestamp may be at most this far from the receiver's clock
END_OF_TURN = 128009


def _ts_seconds(ts):
    return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def config_hashes(config_dir):
    return {f: E.sha256_hex(open(os.path.join(config_dir, f), "rb").read())
            for f in ("policy.txt", "KL.bin", "layout.txt")}


class Agent:
    def __init__(self, agent_id, key_path, registry_path, deployment_path, state_dir, log=print):
        self.id = agent_id
        self.key = E.load_key(key_path)
        self.registry = json.load(open(registry_path))
        self.dep = json.load(open(deployment_path))
        self.dep_path = deployment_path
        self.state_dir = state_dir
        os.makedirs(state_dir, exist_ok=True)
        self.tok = Tokenizer(self.dep["tokenizer"])
        self.T = R.window_T(os.path.join(self.dep["config_dir"], "policy.txt"))
        self.log = log
        self.convs = {}
        self.now = time.time  # the receiver's clock; the demo's re-check mode replays message times
        mine = self.registry["agents"][agent_id]
        if mine["ed25519_pub"] != E.public_hex(self.key):
            raise ValueError("registry key for this agent is not this agent's key")

    # ---- state ----
    def _conv_path(self, cid):
        return os.path.join(self.state_dir, f"{cid}.json")

    def conv(self, cid):
        if cid not in self.convs and os.path.exists(self._conv_path(cid)):
            self.convs[cid] = json.load(open(self._conv_path(cid)))
        return self.convs.get(cid)

    def _save(self, cid):
        json.dump(self.convs[cid], open(self._conv_path(cid), "w"), indent=1)

    def _accept_into_state(self, cid, env, speaker, tokens):
        c = self.convs[cid]
        h = E.envelope_hash(env)
        c["messages"].append({"speaker": speaker, "tokens": tokens, "seq": env["body"]["seq"],
                              "envelope_hash": h})
        c["last_seq"] = env["body"]["seq"]
        c["last_hash"] = h
        c["last_timestamp"] = env["body"]["timestamp"]
        c["seen"].append(h)
        self._save(cid)

    # ---- opening ----
    def open_conversation(self, peer, opener_text):
        cid = os.urandom(16).hex()
        tokens = self.tok.encode_message(opener_text)
        body = {"protocol": E.PROTOCOL, "sender": self.id, "receiver": peer, "conversation_id": cid,
                "seq": 0, "timestamp": E.now_utc(), "chat_format": FORMAT_ID,
                "opener": {"text": opener_text, "token_ids": tokens,
                           "note": "operator-written opener: signed, not model output, not proved"}}
        env = E.sign("open", body, self.key)
        self.convs[cid] = {"conversation_id": cid, "participants": [self.id, peer], "messages": [],
                           "seen": [], "last_seq": -1}
        self._accept_into_state(cid, env, self.id, tokens)
        return env

    def receive_open(self, env):
        b = env.get("body", {})
        sender = b.get("sender")
        reg = self.registry["agents"].get(sender)
        if env.get("type") != "open" or reg is None or not E.verify_signature(env, reg["ed25519_pub"]):
            return False, "open: bad type, unknown sender or bad signature"
        if b.get("receiver") != self.id or b.get("seq") != 0 or b.get("chat_format") != FORMAT_ID:
            return False, "open: not for me, or wrong seq/format"
        cid = b["conversation_id"]
        if self.conv(cid) is not None:
            return False, "open: conversation ID already known (replayed open)"
        if abs(self.now() - _ts_seconds(b["timestamp"])) > MAX_SKEW_S:
            return False, "open: stale timestamp"
        toks = b["opener"]["token_ids"]
        if not toks or toks[-1] != END_OF_TURN:
            return False, "open: opener must end with <|eot_id|>"
        self.convs[cid] = {"conversation_id": cid, "participants": [sender, self.id], "messages": [],
                           "seen": [], "last_seq": -1}
        self._accept_into_state(cid, env, sender, toks)
        return True, "open accepted"

    # ---- sending a reply ----
    def generate(self, context, gen_dir, max_tokens=None):
        job = os.path.join(gen_dir, "gen_job.json")
        out = os.path.join(gen_dir, "gen_out.json")
        json.dump({"context": context, "max_tokens": max_tokens}, open(job, "w"))
        t0 = time.monotonic()
        subprocess.run(["flock", self.dep["gpu_lock"], PY, "-m", "agentproof.gen_cli", self.dep_path, job, out],
                       check=True, cwd=HERE)
        res = json.load(open(out))
        res["wall_seconds"] = round(time.monotonic() - t0, 1)
        return res

    def make_reply(self, cid, turn_name, work_dir, ledger, max_tokens=None, require_end=True):
        """Generate, prove, self-verify and sign the next reply. Returns (envelope, report)."""
        c = self.conv(cid)
        peer = [p for p in c["participants"] if p != self.id][0]
        context = render_context(c["messages"], self.id)
        os.makedirs(work_dir, exist_ok=True)
        gen = self.generate(context, work_dir, max_tokens)
        reply = gen["reply"]
        wc = gen["window_check"]
        if wc["range_conditions"] != "hold at all T positions" or not wc["teacher_forced_equals_reply"]:
            raise RuntimeError(f"window check failed: {wc}")
        ended = reply[-1] in self.dep["end_tokens"]
        if require_end and not ended:
            raise RuntimeError("reply did not end with an end token within the window")
        req = R.build_request(context, reply, self.T, END_OF_TURN if ended else None)
        ans = R.answer_bytes()
        from .prover import prove
        pr = prove(self.dep, turn_name, req, ledger, log=self.log)
        if not pr["ok"]:
            raise RuntimeError(f"cp_prove failed: {pr}")
        if pr["y"] != ans:
            raise RuntimeError("prover's y file is not 0")
        _, r, e = R.parse_request(req)
        vr = V.run_cp_verify(self.dep["verifier"], self.dep["config_dir"], self.dep["public_key_dir"],
                             req, ans, pr["proof"], self.dep["commitment_id"], self.dep["runs_root"])
        ok, why, det = V.judge(vr, self.dep["commitment_id"], r, e, self.T)
        if not ok:
            raise RuntimeError(f"self-verification failed: {why}")
        for name, data in ((f"{turn_name}.req", req), (f"{turn_name}.y", ans), (f"{turn_name}.proof", pr["proof"])):
            open(os.path.join(work_dir, name), "wb").write(data)
        env = self.sign_reply(cid, peer, context, reply, req, ans, pr["proof"])
        report = {"generation": gen, "prove_seconds": pr["seconds"], "prove_run": pr["run_dir"],
                  "count_bin": [pr["count_bin_before"], pr["count_bin_after"]],
                  "self_verify": {"ok": ok, "why": why, **det}, "range": [r, e],
                  "context_tokens": len(context), "reply_tokens": len(reply)}
        return env, report

    def sign_reply(self, cid, peer, context, reply, req, ans, proof, seq=None, prev=None,
                   context_sha=None, commitment_id=None, timestamp=None):
        """Builds and signs a reply envelope. The optional overrides exist only for negative tests."""
        c = self.conv(cid)
        _, r, e = R.parse_request(req)
        body = {
            "protocol": E.PROTOCOL, "sender": self.id, "receiver": peer, "conversation_id": cid,
            "seq": c["last_seq"] + 1 if seq is None else seq,
            "timestamp": timestamp or E.now_utc(),
            "prev_hash": c["last_hash"] if prev is None else prev,
            "context": {"sha256": context_sha or E.context_hash(cid, FORMAT_ID, self.id, c["messages"]),
                        "chat_format": FORMAT_ID, "n_tokens": len(context),
                        "tokens_sha256": E.sha256_hex(R.tokens_u32(context))},
            "reply": {"text": self.tok.decode(reply), "token_ids": list(reply)},
            "model": {"commitment_id": commitment_id or self.dep["commitment_id"],
                      "config_sha256": config_hashes(self.dep["config_dir"]), "window_T": self.T,
                      "tokenizer_sha256": E.sha256_hex(open(self.dep["tokenizer"], "rb").read())},
            "proof": {"range": [r, e], "request_b64": E.b64(req), "request_sha256": E.sha256_hex(req),
                      "answer_b64": E.b64(ans), "proof_b64": E.b64(proof),
                      "proof_sha256": E.sha256_hex(proof)},
        }
        return E.sign("reply", body, self.key)

    def record_own(self, cid, env):
        """After sending: the sender's own copy of the conversation grows by its reply."""
        self._accept_into_state(cid, env, self.id, env["body"]["reply"]["token_ids"])

    # ---- checking a received reply ----
    def check(self, env, commit=True, run_cp_verify=True):
        """Returns (accepted, reason, checks). checks is an ordered list of (name, ok, detail).
        All checks are evaluated (for diagnosis); accepted iff all pass; reason = first failure."""
        checks = []

        def add(name, ok, detail):
            checks.append((name, bool(ok), detail))
            return ok

        b = env.get("body", {}) if isinstance(env, dict) else {}
        sender = b.get("sender")
        reg = self.registry["agents"].get(sender)
        # 1. signature against the pinned registry
        sig_ok = env.get("type") == "reply" and reg is not None and E.verify_signature(env, reg["ed25519_pub"])
        add("signature", sig_ok, "Ed25519 over type+body verifies with the pinned key of " + str(sender)
            if sig_ok else f"signature does not verify with the pinned key of {sender!r}")
        # 2. freshness: conversation, receiver, sequence, chain, replay, time
        cid = b.get("conversation_id")
        c = self.conv(cid) if cid else None
        if c is None:
            add("freshness", False, "unknown conversation ID")
        else:
            h = E.envelope_hash(env)
            probs = []
            if b.get("receiver") != self.id:
                probs.append("receiver is not me")
            if sender not in c["participants"] or sender == self.id:
                probs.append("sender is not the other participant")
            if h in c["seen"]:
                probs.append("envelope already accepted (replay)")
            if b.get("seq") != c["last_seq"] + 1:
                probs.append(f"seq {b.get('seq')} is not the next ({c['last_seq'] + 1})")
            if b.get("prev_hash") != c["last_hash"]:
                probs.append("prev_hash is not the last accepted message")
            try:
                t = _ts_seconds(b["timestamp"])
                if abs(self.now() - t) > MAX_SKEW_S or t < _ts_seconds(c["last_timestamp"]):
                    probs.append("timestamp outside the window")
            except (KeyError, ValueError):
                probs.append("bad timestamp")
            add("freshness", not probs, "; ".join(probs) or f"conversation {cid[:8]}.., seq {b.get('seq')} is next, not seen before")
        # 3. model: commitment and config pinned for this sender
        m = b.get("model", {})
        pinned = (reg or {}).get("commitments", {}).get(m.get("commitment_id"))
        if pinned is None:
            add("commitment", False, f"commitment ID {str(m.get('commitment_id'))[:16]}.. is not pinned for {sender}")
        else:
            okm = (m.get("config_sha256") == pinned["config_sha256"] and m.get("window_T") == pinned["window_T"]
                   and m.get("tokenizer_sha256") == pinned["tokenizer_sha256"]
                   and config_hashes(pinned["config_dir"]) == pinned["config_sha256"])
            add("commitment", okm, "commitment ID, config hashes, window and tokenizer match the registry"
                if okm else "config hashes / window / tokenizer differ from the registry")
        # 4. context: rebuilt from the receiver's own copy
        reply = list(b.get("reply", {}).get("token_ids", []))
        own_ctx = None
        if c is not None:
            own_ctx = render_context(c["messages"], sender)
            want = E.context_hash(cid, FORMAT_ID, sender, c["messages"])
            okc = (b.get("context", {}).get("sha256") == want
                   and b["context"].get("tokens_sha256") == E.sha256_hex(R.tokens_u32(own_ctx))
                   and b["context"].get("n_tokens") == len(own_ctx))
            add("context", okc, "context hash equals the hash of my own copy of the conversation"
                if okc else "context hash differs from my own copy of the conversation")
        else:
            add("context", False, "no own copy of the conversation")
        # 5. request file rebuilt by me; must equal the sender's
        own_req = None
        T = (pinned or {}).get("window_T", self.T)
        try:
            if own_ctx is None:
                raise ValueError("no context")
            own_req = R.build_request(own_ctx, reply, T, None)
            sender_req = E.unb64(b["proof"]["request_b64"])
            okr = sender_req == own_req and E.sha256_hex(sender_req) == b["proof"]["request_sha256"]
            add("request", okr, "my rebuilt request file equals the sender's" if okr
                else "my rebuilt request file differs from the sender's (proof is for another window)")
        except Exception as ex:  # noqa: BLE001
            add("request", False, f"cannot rebuild request: {ex}")
        # 6. reply: end token, text
        ends = set((pinned or {}).get("end_tokens", self.dep["end_tokens"]))
        oke = bool(reply) and reply[-1] in ends and not any(t in ends for t in reply[:-1])
        add("end-token", oke, f"reply ends with end token {reply[-1]} and has none earlier" if oke
            else "reply does not end with an end token (it may be cut short)")
        okt = b.get("reply", {}).get("text") == self.tok.decode(reply)
        add("text", okt, "reply text is the decoding of the token IDs" if okt else "reply text does not decode from the token IDs")
        # 7. the unmodified cp_verify on MY request file and MY y file, pinned ID, pinned config
        if run_cp_verify and own_req is not None and pinned is not None:
            _, r, e = R.parse_request(own_req)
            try:
                proof = E.unb64(b["proof"]["proof_b64"])
                okh = E.sha256_hex(proof) == b["proof"]["proof_sha256"]
            except Exception:  # noqa: BLE001
                proof, okh = b"", False
            vr = V.run_cp_verify(self.dep["verifier"], pinned["config_dir"], pinned["public_key_dir"],
                                 own_req, R.answer_bytes(), proof, m["commitment_id"], self.dep["runs_root"])
            okv, why, det = V.judge(vr, m["commitment_id"], r, e, T, pinned.get("proof_of_work_bits", 32))
            add("cp_verify", okv and okh, f"{why} [{det.get('covered', det.get('last_line'))}; {det['seconds']} s]")
            self.last_verify = det
        else:
            add("cp_verify", False, "not run (no pinned commitment or no rebuilt request)")
        accepted = all(ok for _, ok, _ in checks)
        reason = "accepted" if accepted else next(f"{n}: {d}" for n, ok, d in checks if not ok)
        if accepted and commit:
            self._accept_into_state(cid, env, sender, reply)
        return accepted, reason, checks

    # ---- commitment rollover ----
    def make_rollover(self, old_id, new_id, new_config_sha, new_T, reason):
        body = {"protocol": E.PROTOCOL, "sender": self.id, "timestamp": E.now_utc(),
                "old_commitment_id": old_id,
                "new_commitment": {"commitment_id": new_id, "config_sha256": new_config_sha, "window_T": new_T},
                "reason": reason}
        return E.sign("rollover", body, self.key)

    def check_rollover(self, env):
        b = env.get("body", {})
        reg = self.registry["agents"].get(b.get("sender"))
        if env.get("type") != "rollover" or reg is None or not E.verify_signature(env, reg["ed25519_pub"]):
            return False, "rollover: bad signature or unknown sender"
        if b.get("old_commitment_id") not in reg["commitments"]:
            return False, "rollover: old commitment is not pinned for this sender"
        if abs(self.now() - _ts_seconds(b["timestamp"])) > MAX_SKEW_S:
            return False, "rollover: stale timestamp"
        new = b["new_commitment"]
        vouched = reg.get("vouched_commitments", {}).get(new["commitment_id"])
        if vouched is None:
            return False, ("rollover: signed by the agent, but the new commitment ID is not vouched for "
                           "in my registry (get it from the party that vouches for the model)")
        if vouched["config_sha256"] != new["config_sha256"] or vouched["window_T"] != new["window_T"]:
            return False, "rollover: new config hashes differ from the vouched ones"
        return True, "rollover accepted: new commitment is vouched and the agent signed the switch"
