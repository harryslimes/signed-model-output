"""Running the unmodified cp_verify and reading its verdict (guide/verify-a-proof.md).

Accepted only if: exit code 0 and the last line of standard output is exactly "YES"; the line
`covered:` has our r, e, T, policy=exact-match, sh=8, tokens=<first>..<last> equal to the reply
tokens, y=no (e < T); the line `commitment:` is present and carries "; the table has a record:";
the line `proof of work:` shows what we decided beforehand to accept ("up to 32 bits"); and the
`result-v1` line repeats our commitment ID, range and claim=exact-match. Every check here is a
comparison with values the caller computed itself; nothing is searched for in the output.
"""

import os
import re
import shutil
import subprocess
import tempfile
import time

COVERED = re.compile(
    r"^covered: r=(\d+) e=(\d+) T=(\d+) C=(\d+) theta=(\d+) cap=(\d+) s=(\d+) sh=(\d+) "
    r"positions=(\S+) tokens=(\S+) y=(yes|no) next-token=(yes|no) policy=(\S+) above-clip=(\d+) "
)
RECORD_CLAUSE = "; the table has a record: "


def run_cp_verify(verifier, config_dir, public_key_dir, request_bytes, answer_bytes, proof_bytes,
                  commitment_id, work_root, timeout=600, mem_kib=8 * 1024 * 1024):
    """Runs cp_verify on private copies in a fresh 0700 directory under work_root.
    Returns dict(exit, stdout, stderr, seconds)."""
    os.makedirs(work_root, mode=0o700, exist_ok=True)
    d = tempfile.mkdtemp(prefix="verify-", dir=work_root)
    try:
        cfg = os.path.join(d, "config")
        os.mkdir(cfg, 0o700)
        for f in ("policy.txt", "KL.bin", "layout.txt"):
            shutil.copyfile(os.path.join(config_dir, f), os.path.join(cfg, f))
        ivk = os.path.join(d, "ivk")
        shutil.copytree(public_key_dir, ivk)
        paths = {}
        for name, data in (("x.req", request_bytes), ("x.y", answer_bytes), ("x.proof", proof_bytes)):
            paths[name] = os.path.join(d, name)
            with open(paths[name], "xb") as f:
                f.write(data)
        cmd = (f"ulimit -v {mem_kib}; exec timeout {timeout} '{verifier}' '{cfg}' '{ivk}' "
               f"'{paths['x.req']}' '{paths['x.y']}' '{paths['x.proof']}' -id {commitment_id}")
        t0 = time.monotonic()
        p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, cwd=d)
        return {"exit": p.returncode, "stdout": p.stdout, "stderr": p.stderr,
                "seconds": round(time.monotonic() - t0, 2)}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def judge(result, commitment_id, r, e, T, accept_work_bits=32):
    """Returns (ok, reason, details). Applies rules 4-7 of guide/verify-a-proof.md "When to accept"."""
    out = result["stdout"].splitlines()
    last = out[-1] if out else ""
    details = {"exit": result["exit"], "last_line": last, "seconds": result["seconds"]}
    if result["exit"] != 0 or last != "YES":
        return False, f"cp_verify did not accept: exit {result['exit']}, last line {last!r}", details
    # cp_verify prints the line more than once (notes and summary); all copies must be equal.
    cov = sorted({l for l in out if l.startswith("covered: ")})
    if len(cov) != 1:
        return False, f"{len(cov)} distinct covered: lines (want exactly 1)", details
    m = COVERED.match(cov[0])
    if not m:
        return False, "covered: line not in the expected form", details
    (cr, ce, cT, C, theta, cap, s, sh, positions, tokens, y, nt, policy, above) = m.groups()
    details["covered"] = f"r={cr} e={ce} T={cT} positions={positions} tokens={tokens} y={y} policy={policy}"
    first, last_tok = r + 1, min(e, T - 1)
    want_tokens = f"{first}..{last_tok}" if last_tok >= first else "none"
    want = (str(r), str(e), str(T), "exact-match", "8", want_tokens, "yes" if e == T else "no")
    got = (cr, ce, cT, policy, sh, tokens, y)
    if got != want:
        return False, f"covered: line {got} is not ours {want}", details
    if (C, theta, cap) != ("256", "256", "0"):
        return False, "policy lines are not exact match (C, theta, cap = 256, 256, 0)", details
    com = [l for l in out if l.startswith("commitment: ")]
    if not com or RECORD_CLAUSE not in com[-1]:
        return False, "no commitment: line with a record clause", details
    pow_lines = [l for l in out if l.startswith("proof of work: ")]
    if not pow_lines or not pow_lines[-1].startswith(f"proof of work: up to {accept_work_bits} bits counted in "):
        return False, f"proof of work line is not the pinned 'up to {accept_work_bits} bits'", details
    rv = [l for l in out if l.startswith("result-v1 ")]
    if not rv:
        return False, "no result-v1 line", details
    fields = dict(kv.split("=", 1) for kv in rv[-1].split()[1:] if "=" in kv)
    if (fields.get("status"), fields.get("claim"), fields.get("id"), fields.get("r"), fields.get("e"),
            fields.get("T"), fields.get("policy"), fields.get("record")) != (
            "0", "exact-match", commitment_id, str(r), str(e), str(T), "exact-match", "1"):
        return False, f"result-v1 line does not repeat our values: {rv[-1][:200]}", details
    details["proof_of_work"] = pow_lines[-1]
    return True, "cp_verify YES; covered every reply token at exact match", details
