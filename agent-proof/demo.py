#!/usr/bin/env python3
"""Proof-carrying messages between two agents: the whole demo.

    .venv/bin/python demo.py                       # live: generate, prove, sign, send, check (spends 4 batches)
    .venv/bin/python demo.py --recheck demo-out/X  # re-run every check and negative test on saved messages
                                                   # (no GPU, no batches; the receivers' clock replays the
                                                   # messages' own times so freshness can be judged)

Live run: agent-A opens a conversation (operator-written opener, signed, not proved). Then turns
alternate B, A, B: each turn is the greedy reply of the committed integer model, proved with
cp_prove (one proof covering every reply token, end-of-turn included, at exact match), self-checked
with cp_verify, signed with the sender's Ed25519 key, written to a message file and checked by the
other agent. A fourth turn by A runs into the end of the 64-token window, so it stops before the
end-of-turn token; it is proved and sent anyway, as the negative test "reply stops before the end
token". Then the negative tests run against saved messages.
"""

import argparse
import copy
import json
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from agentproof import envelope as E  # noqa: E402
from agentproof import request as R  # noqa: E402
from agentproof.agent import Agent, _ts_seconds  # noqa: E402
from agentproof.chat import render_context  # noqa: E402

OPENER = "Name one planet. Answer in two words."
LEDGER = os.path.join(HERE, "batches.log")


def p(*a):
    print(*a, flush=True)


def show_checks(accepted, reason, checks, indent="    "):
    for name, ok, detail in checks:
        p(f"{indent}[{'PASS' if ok else 'FAIL'}] {name:10s} {detail}")
    p(f"{indent}=> {'ACCEPT' if accepted else 'REJECT'}" + ("" if accepted else f"  (reason: {reason})"))


def make_agents(dep_path, state_root):
    reg = os.path.join(HERE, "registry.json")
    A = Agent("agent-A", os.path.join(HERE, "keys", "agent-A.key"), reg, dep_path, os.path.join(state_root, "A"))
    B = Agent("agent-B", os.path.join(HERE, "keys", "agent-B.key"), reg, dep_path, os.path.join(state_root, "B"))
    return {"agent-A": A, "agent-B": B}


def save(out, name, env):
    path = os.path.join(out, "messages", name)
    with open(path, "w") as f:
        json.dump(env, f)
    return path


def live(args, dep_path):
    out = os.path.join(HERE, "demo-out", time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(os.path.join(out, "messages"))
    os.makedirs(os.path.join(out, "work"))
    agents = make_agents(dep_path, os.path.join(out, "state"))
    A, B = agents["agent-A"], agents["agent-B"]
    p(f"== demo output: {out}")
    opened = A.open_conversation("agent-B", args.opener)
    cid = opened["body"]["conversation_id"]
    save(out, "00-open-A-to-B.json", opened)
    ok, why = B.receive_open(opened)
    p(f"== open  conversation {cid}  A -> B  opener {args.opener!r}: B says {why}")
    transcript = {"conversation_id": cid, "opener": args.opener, "turns": []}
    order = ["agent-B", "agent-A", "agent-B", "agent-A"]
    for k in range(1, args.turns + 2):
        sender = agents[order[k - 1]]
        receiver = agents["agent-A" if sender.id == "agent-B" else "agent-B"]
        truncated = k == args.turns + 1
        if truncated and args.skip_truncated:
            break
        label = f"turn{k}" + ("-truncated" if truncated else "")
        p(f"\n== {label}: {sender.id} generates, proves, signs -> {receiver.id}")
        env, rep = sender.make_reply(cid, label, os.path.join(out, "work", label), LEDGER,
                                     require_end=not truncated)
        fname = f"{k:02d}-{sender.id[-1]}-to-{receiver.id[-1]}{'-truncated' if truncated else ''}.json"
        mpath = save(out, fname, env)
        g = rep["generation"]
        b = env["body"]
        r, e = rep["range"]
        P, n = rep["context_tokens"], rep["reply_tokens"]
        p(f"   reply: {b['reply']['text']!r}  ({n} tokens: {b['reply']['token_ids']})")
        p(f"   window: context {P} tokens + reply {n} = {P + n} of T={sender.T}; request r={r} e={e} -> "
          f"checked positions {r}..{e - 1}, i.e. tokens {r + 1}..{e} (all reply tokens"
          f"{', end token included' if b['reply']['token_ids'][-1] == 128009 else ', NO end token'})")
        p(f"   generate: {g['seconds']} s ({g['tok_per_s']} tok/s; model load {g['load_seconds']} s); "
          f"window check: {g['window_check']['range_conditions']}, teacher-forced == reply: "
          f"{g['window_check']['teacher_forced_equals_reply']}")
        p(f"   cp_prove: {rep['prove_seconds']} s  (count.bin {rep['count_bin'][0]} -> {rep['count_bin'][1]} bytes); "
          f"sender self-check: {rep['self_verify']['why']} ({rep['self_verify']['seconds']} s)")
        p(f"   message: {mpath} ({os.path.getsize(mpath) / 1e6:.1f} MB)")
        accepted, reason, checks = receiver.check(env)
        p(f"   {receiver.id} checks:")
        show_checks(accepted, reason, checks, "     ")
        if accepted:
            sender.record_own(cid, env)
        transcript["turns"].append({
            "label": label, "sender": sender.id, "receiver": receiver.id, "text": b["reply"]["text"],
            "token_ids": b["reply"]["token_ids"], "context_tokens": P, "range": [r, e],
            "checked_tokens": [r + 1, e], "generate_seconds": g["seconds"], "tok_per_s": g["tok_per_s"],
            "prove_seconds": rep["prove_seconds"], "self_verify_seconds": rep["self_verify"]["seconds"],
            "receiver_verify_seconds": receiver.last_verify.get("seconds"),
            "covered": receiver.last_verify.get("covered"), "accepted": accepted, "reason": reason,
            "message_file": mpath, "prove_run": rep["prove_run"]})
        json.dump(transcript, open(os.path.join(out, "transcript.json"), "w"), indent=1)
    negatives(out, dep_path)


# ---------------- negative tests ----------------

def load_msgs(out):
    d = os.path.join(out, "messages")
    return {f: json.load(open(os.path.join(d, f))) for f in sorted(os.listdir(d))}


def replay_state(out, dep_path, upto):
    """Fresh agents whose conversation state holds the open and the honest turns before `upto`
    (1-based), as if they had been accepted. Test harness only: the honest turns were checked live."""
    msgs = load_msgs(out)
    tmp = tempfile.mkdtemp(prefix="replay-", dir=os.path.join(out, "work"))
    agents = make_agents(dep_path, tmp)
    A, B = agents["agent-A"], agents["agent-B"]
    opened = msgs["00-open-A-to-B.json"]
    for ag in (A, B):
        ag.now = lambda ts=opened["body"]["timestamp"]: _ts_seconds(ts)
    A.convs[opened["body"]["conversation_id"]] = {"conversation_id": opened["body"]["conversation_id"],
                                                  "participants": ["agent-A", "agent-B"], "messages": [],
                                                  "seen": [], "last_seq": -1}
    A._accept_into_state(opened["body"]["conversation_id"], opened, "agent-A", opened["body"]["opener"]["token_ids"])
    ok, why = B.receive_open(opened)
    assert ok, why
    turns = [m for f, m in msgs.items() if f[:2].isdigit() and f[:2] != "00" and "truncated" not in f]
    for env in turns[: upto - 1]:
        b = env["body"]
        for ag in (A, B):
            ag._accept_into_state(b["conversation_id"], env, b["sender"], b["reply"]["token_ids"])
    return agents, msgs, turns


def at_time_of(agent, env):
    agent.now = lambda ts=env["body"]["timestamp"]: _ts_seconds(ts) + 1


def resign(env, key_path, **changes):
    """A misbehaving sender (holding the real key) changes fields and signs again."""
    body = copy.deepcopy(env["body"])
    for path, value in changes.items():
        cur = body
        keys = path.split(".")
        for k in keys[:-1]:
            cur = cur[k]
        cur[keys[-1]] = value
    return E.sign("reply", body, E.load_key(key_path))


def negatives(out, dep_path):
    keys = os.path.join(HERE, "keys")
    results = []

    def run(name, expect, receiver, env, note):
        p(f"\n-- NEGATIVE: {name}\n   {note}")
        accepted, reason, checks = receiver.check(env, commit=False)
        show_checks(accepted, reason, checks, "     ")
        right = (not accepted) and reason.split(":")[0] == expect
        p(f"   expected: REJECT by '{expect}' -> {'OK' if right else 'UNEXPECTED'}")
        results.append({"test": name, "accepted": accepted, "reason": reason, "expected_check": expect,
                        "as_expected": right, "failed_checks": [n for n, ok, _ in checks if not ok]})

    p("\n================ negative tests ================")
    # Turn 1 is B -> A: "the honest message" for most tests, against A's state before turn 1.
    agents, msgs, turns = replay_state(out, dep_path, 1)
    A, B = agents["agent-A"], agents["agent-B"]
    t1 = turns[0]
    at_time_of(A, t1)
    cid = t1["body"]["conversation_id"]
    accepted, reason, checks = A.check(t1, commit=False)
    p(f"\n-- CONTROL: honest turn 1 re-checked by A: {'ACCEPT' if accepted else 'REJECT ' + reason}")
    results.append({"test": "control: honest turn 1", "accepted": accepted, "reason": reason,
                    "expected_check": None, "as_expected": accepted, "failed_checks": [n for n, ok, _ in checks if not ok]})
    tok = A.tok

    # 1. tampered reply token (sender re-signs and rebuilds the request consistently)
    ids = list(t1["body"]["reply"]["token_ids"])
    alt = tok._t.encode(" Venus" if ids[0] != tok._t.encode(" Venus", add_special_tokens=False).ids[0] else " Mars",
                        add_special_tokens=False).ids[0]
    ids2 = [alt] + ids[1:]
    ctx = render_context(A.conv(cid)["messages"], "agent-B")
    req2 = R.build_request(ctx, ids2, A.T, 128009)
    bad = resign(t1, os.path.join(keys, "agent-B.key"), **{"reply.token_ids": ids2, "reply.text": tok.decode(ids2),
                 "proof.request_b64": E.b64(req2), "proof.request_sha256": E.sha256_hex(req2)})
    run("tampered reply token", "cp_verify", A, bad,
        f"B changes reply token 0 from {ids[0]} ({tok.decode(ids[:1])!r}) to {alt} ({tok.decode([alt])!r}), "
        "rebuilds the request to match and signs again; the proof is the honest one")

    # 2. tampered context: B claims the reply answers a different context than A's copy
    fake_msgs = copy.deepcopy(A.conv(cid)["messages"])
    fake_msgs[0]["tokens"] = tok.encode_message("Name one star. Answer in two words.")
    fctx = render_context(fake_msgs, "agent-B")
    freq = R.build_request(fctx, ids, A.T, 128009)
    bad = resign(t1, os.path.join(keys, "agent-B.key"), **{
        "context.sha256": E.context_hash(cid, "llama3-chat-nosystem-v1", "agent-B", fake_msgs),
        "context.tokens_sha256": E.sha256_hex(R.tokens_u32(fctx)), "context.n_tokens": len(fctx),
        "proof.request_b64": E.b64(freq), "proof.request_sha256": E.sha256_hex(freq)})
    run("tampered context", "context", A, bad,
        "B signs a claim that its reply answers an opener 'Name one star...' that A never sent")

    # 3. wrong commitment ID
    other = E.sha256_hex(b"some other commitment")
    bad = resign(t1, os.path.join(keys, "agent-B.key"), **{"model.commitment_id": other})
    run("wrong commitment ID", "commitment", A, bad,
        f"B names commitment {other[:16]}.. (not pinned for agent-B) and signs again")

    # 4. replay: A accepts turn 1, then the same message arrives again
    A2 = A
    acc, why, _ = A2.check(t1, commit=True)
    assert acc, why
    run("replayed message", "freshness", A2, t1, "the honest turn-1 message, delivered a second time after A accepted it")

    # 5a. bad signature (one bit flipped)
    agents, _, _ = replay_state(out, dep_path, 1)
    A = agents["agent-A"]
    at_time_of(A, t1)
    bad = copy.deepcopy(t1)
    sig = bytearray(E.unb64(bad["signature"]["sig"]))
    sig[10] ^= 1
    bad["signature"]["sig"] = E.b64(bytes(sig))
    run("bad signature (bit flip)", "signature", A, bad, "one bit of the honest message's signature flipped")
    # 5b. signed by an unregistered key claiming to be agent-B (anyone can make a valid proof: weights are public)
    bad = E.sign("reply", copy.deepcopy(t1["body"]), E.load_key(os.path.join(keys, "mallory.key")))
    run("signature by an impostor key", "signature", A, bad,
        "mallory re-sends B's exact body (valid proof included) signed with her own key, claiming sender agent-B")
    # 5c. a man in the middle edits a reply token without re-signing
    bad = copy.deepcopy(t1)
    bad["body"]["reply"]["token_ids"] = ids2
    run("tampered token, not re-signed", "signature", A, bad, "the body changes in transit; the signature no longer covers it")

    # 6. reply stops before the end token (proved for real in the live run)
    trunc = [m for f, m in msgs.items() if "truncated" in f]
    if trunc:
        agents, _, _ = replay_state(out, dep_path, 4)
        B = agents["agent-B"]
        at_time_of(B, trunc[0])
        run("reply stops before the end token", "end-token", B, trunc[0],
            "A's turn-4 reply ran into the end of the 64-token window; its proof is valid and covers every "
            "token it has, but it has no end-of-turn token")
    else:
        p("\n-- NEGATIVE: reply stops before the end token: SKIPPED (no truncated message in this run)")

    # 7. proof for a different context: at turn 3 (B -> A), B sends turn 1's reply with turn 1's proof
    agents, _, _ = replay_state(out, dep_path, 3)
    A = agents["agent-A"]
    t3 = turns[2]
    at_time_of(A, t3)
    c3 = A.conv(cid)
    ctx3 = render_context(c3["messages"], "agent-B")
    b1 = t1["body"]
    bad = resign(t3, os.path.join(keys, "agent-B.key"), **{
        "reply.token_ids": b1["reply"]["token_ids"], "reply.text": b1["reply"]["text"],
        "proof": b1["proof"]})
    run("proof for a different context", "request", A, bad,
        f"at turn 3 B replies {b1['reply']['text']!r} and attaches turn 1's valid proof and request "
        f"(made for the {b1['context']['n_tokens']}-token context of turn 1, not this {len(ctx3)}-token one)")

    # rollover messages
    p("\n-- ROLLOVER messages")
    agents, _, _ = replay_state(out, dep_path, 1)
    A, B = agents["agent-A"], agents["agent-B"]
    dep = B.dep
    new_id = E.sha256_hex(b"hypothetical new commitment")
    ro = B.make_rollover(dep["commitment_id"], new_id, dep["config_sha256"], 64, "leaf batches nearly used up")
    A.now = time.time
    ok, why = A.check_rollover(ro)
    p(f"   rollover to an ID not vouched for in A's registry: {'ACCEPT' if ok else 'REJECT'} ({why})")
    results.append({"test": "rollover to unvouched ID", "accepted": ok, "reason": why, "expected_check": "vouching",
                    "as_expected": not ok, "failed_checks": []})
    A.registry["agents"]["agent-B"]["vouched_commitments"][new_id] = {"config_sha256": dep["config_sha256"], "window_T": 64}
    ok, why = A.check_rollover(ro)
    p(f"   same rollover after A's operator pins the new ID out of band: {'ACCEPT' if ok else 'REJECT'} ({why})")
    results.append({"test": "rollover to vouched ID", "accepted": ok, "reason": why, "expected_check": None,
                    "as_expected": ok, "failed_checks": []})
    forged = E.sign("rollover", copy.deepcopy(ro["body"]), E.load_key(os.path.join(keys, "mallory.key")))
    ok, why = A.check_rollover(forged)
    p(f"   the same rollover signed by mallory: {'ACCEPT' if ok else 'REJECT'} ({why})")
    results.append({"test": "rollover signed by impostor", "accepted": ok, "reason": why, "expected_check": "signature",
                    "as_expected": not ok, "failed_checks": []})

    json.dump(results, open(os.path.join(out, "negative_results.json"), "w"), indent=1)
    p("\n================ summary ================")
    for r_ in results:
        p(f"  {'OK ' if r_['as_expected'] else 'BAD'} {r_['test']:38s} -> {'ACCEPT' if r_['accepted'] else 'REJECT'}: {r_['reason'][:150]}")
    p(f"  all as expected: {all(r_['as_expected'] for r_ in results)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deployment", default="s3b-T64")
    ap.add_argument("--opener", default=OPENER)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--skip-truncated", action="store_true")
    ap.add_argument("--recheck", help="re-run the checks and negative tests on a saved demo-out directory")
    args = ap.parse_args()
    dep_path = os.path.join(HERE, "deploy", f"{args.deployment}.json")
    if args.recheck:
        out = os.path.abspath(args.recheck)
        recheck_live(out, dep_path)
        negatives(out, dep_path)
    else:
        live(args, dep_path)


def recheck_live(out, dep_path):
    """Re-runs each honest turn's receiver check in order, on fresh state, with the messages' times."""
    p(f"== re-checking saved messages in {out}")
    msgs = load_msgs(out)
    agents = make_agents(dep_path, tempfile.mkdtemp(prefix="recheck-", dir=os.path.join(out, "work")))
    opened = msgs["00-open-A-to-B.json"]
    for ag in agents.values():
        at_time_of(ag, opened)
    A = agents["agent-A"]
    cid = opened["body"]["conversation_id"]
    A.convs[cid] = {"conversation_id": cid, "participants": ["agent-A", "agent-B"], "messages": [], "seen": [], "last_seq": -1}
    A._accept_into_state(cid, opened, "agent-A", opened["body"]["opener"]["token_ids"])
    p(f"   open: {agents['agent-B'].receive_open(opened)}")
    for f, env in msgs.items():
        if f.startswith("00"):
            continue
        b = env["body"]
        rcv, snd = agents[b["receiver"]], agents[b["sender"]]
        at_time_of(rcv, env)
        accepted, reason, checks = rcv.check(env)
        p(f"\n   {f}: {b['sender']} -> {b['receiver']}: {b['reply']['text']!r}")
        show_checks(accepted, reason, checks, "     ")
        if accepted:
            snd.record_own(cid, env)


if __name__ == "__main__":
    main()
