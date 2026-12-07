"""Proving one request with cp_prove (one batch of one request; the s3b commitment has M = 1).

Each call makes a fresh 0700 run directory under runs_root (outside /home/jc2301/Projects, which
FlashProve's programs refuse because it is group-writable), writes in/<name>.req, and runs

    flock GPU_LOCK env HOME=... TMPDIR=... cp_prove -isk ISK -in IN -out OUT

in its own session (setsid). The secret key directory is used in place: copying it would copy
count.bin and break the batch counter. Every call spends one of the leaf's batches, failed or not.
A ledger line is appended to batches.log before and after.
"""

import json
import os
import subprocess
import time


def _meminfo_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    return 0.0


def _drop_page_cache(paths):
    for top in paths:
        walk = os.walk(top) if os.path.isdir(top) else [(os.path.dirname(top), None, [os.path.basename(top)])]
        for root, _, files in walk:
            for f in files:
                try:
                    fd = os.open(os.path.join(root, f), os.O_RDONLY)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    os.close(fd)
                except OSError:
                    pass


def count_bin_size(isk):
    try:
        return os.path.getsize(os.path.join(isk, "leaf", "0", "count.bin"))
    except OSError:
        return None


def prove(dep, name, request_bytes, ledger_path, need_gb=50, log=print):
    """Returns dict(ok, proof, y, run_dir, seconds, log_tail)."""
    runs_root = dep["runs_root"]
    os.makedirs(runs_root, mode=0o700, exist_ok=True)
    run = os.path.join(runs_root, f"{name}-{time.strftime('%Y%m%d-%H%M%S')}")
    os.mkdir(run, 0o700)
    for sub in ("in", "home", "tmp"):
        os.mkdir(os.path.join(run, sub), 0o700)
    with open(os.path.join(run, "in", f"{name}.req"), "xb") as f:
        f.write(request_bytes)
    out = os.path.join(run, "out")
    isk = dep["secret_key_dir"]
    # Wait (outside the lock) until there is room: earlyoom kills the largest process under 6 %.
    while _meminfo_available_gb() < need_gb:
        log(f"prover: waiting for memory ({_meminfo_available_gb():.0f} GB available, need {need_gb})")
        time.sleep(30)
    _drop_page_cache([dep["gguf_dir"], run])
    env = dict(os.environ, HOME=os.path.join(run, "home"), TMPDIR=os.path.join(run, "tmp"),
               PATH=dep["cuda_bin"] + ":" + os.environ.get("PATH", ""))
    before = count_bin_size(isk)
    with open(ledger_path, "a") as L:
        L.write(json.dumps({"event": "prove-start", "name": name, "run": run, "time": time.time(),
                            "count_bin_size": before}) + "\n")
    # Inside the lock, check memory again before starting (another job may have started).
    script = (f"while [ $(awk '/MemAvailable/{{print int($2/1048576)}}' /proc/meminfo) -lt {need_gb} ]; "
              f"do sleep 20; done; exec '{dep['prover']}' -isk '{isk}' -in '{run}/in' -out '{out}'")
    t0 = time.monotonic()
    with open(os.path.join(run, "cp_prove.log"), "w") as lf:
        p = subprocess.run(["setsid", "flock", dep["gpu_lock"], "bash", "-c", script],
                           stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=run)
    secs = time.monotonic() - t0
    after = count_bin_size(isk)
    proof_path, y_path = os.path.join(out, f"{name}.proof"), os.path.join(out, f"{name}.y")
    ok = p.returncode == 0 and os.path.exists(proof_path) and os.path.exists(y_path)
    with open(ledger_path, "a") as L:
        L.write(json.dumps({"event": "prove-end", "name": name, "run": run, "exit": p.returncode,
                            "ok": ok, "seconds": round(secs, 1), "count_bin_size": after}) + "\n")
    tail = open(os.path.join(run, "cp_prove.log")).read().splitlines()[-5:]
    res = {"ok": ok, "run_dir": run, "seconds": round(secs, 1), "exit": p.returncode, "log_tail": tail,
           "count_bin_before": before, "count_bin_after": after}
    if ok:
        res["proof"] = open(proof_path, "rb").read()
        res["y"] = open(y_path, "rb").read()
    return res
