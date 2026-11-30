#!/usr/bin/env python3
"""Cloud/laptop side of RunPod job orchestration. Subcommands:

  check-access    read-only: API reads, volume present, billing, and a NON-MUTATING stop probe on a nonexistent pod id
  preflight       read-only: no pod running, budget check -> plan (exit 0 ok / 3 refused)
  launch          preflight, then (only with --confirm-paid RUN_NAME and --watchdog-armed) create ONE pod. Dry run otherwise.
  boreal-v2       launch preset: 3 Model B seeds on Boreal v2 + Level 2 evaluation (docs/experiments/boreal_v2.md); 16200 s hard timeout
  transfer-test   launch preset: serve a 256 KiB disposable artifact through the RunPod HTTPS proxy (tests the return path), 600 s hard timeout
  lifecycle-test  launch preset: disposable job (no model, no dataset), 60 s hard timeout, run name lifecycle_test_*
  enforce         one pass of the off-pod watchdog (same as watchdog.py)
  status          what is running, deadlines, spend, and the append-only watchdog log (works from any new session)

The pod needs no files on the network volume: this launcher ships the supervisor (and the job files) inside the pod's
start command as a base64 tar.gz split over $ORCH_BUNDLE_B64_<i> (repo files under repo/). The pod's name carries its hard deadline (`<run>__dl<epoch>`), which the
independent GitHub Actions watchdog (.github/workflows/runpod-watchdog.yml) enforces. No delete/terminate call exists here.
"""
import argparse
import base64
import gzip
import hashlib
import io
import json
import os
import shlex
import sys
import subprocess
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rp_common as C  # noqa: E402

DEFAULTS = {"gpu": "NVIDIA GeForce RTX 4090", "data_center": "US-IL-1", "volume_id": "sej40ez3ia", "mount": "/workspace",
            "image": "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404", "container_disk_gb": 30}
CORE_FILES = ["rp_common.py", "pod_supervisor.py"]
CHUNK_B64 = 50_000   # one env var per chunk (execve limit is 128 KiB per string)
MAX_CHUNKS = 8


def make_bundle(extra_files=(), repo_paths=()):
    """Deterministic tar.gz of the supervisor (+ extra eval/runpod files at the top level, + repo files under repo/), base64, split
    into chunks of at most CHUNK_B64 characters (one environment variable each). Returns (chunks, sha256 of the tarball).
    repo_paths are repo-relative files or directories (only *.py/*.sh/*.yaml/*.json/*.md files; no caches, weights or data)."""
    root = os.path.dirname(os.path.dirname(HERE))
    members = {}
    for name in sorted(set(CORE_FILES) | set(extra_files)):
        path = os.path.realpath(os.path.join(HERE, name))
        if os.path.dirname(path) != os.path.realpath(HERE):
            raise ValueError(f"bundle files must live in eval/runpod/: {name}")
        members[os.path.basename(name)] = path
    for rel in sorted(repo_paths):
        path = os.path.realpath(os.path.join(root, rel))
        if not path.startswith(os.path.realpath(root) + os.sep):
            raise ValueError(f"repo path outside the repository: {rel}")
        walk = [path] if os.path.isfile(path) else [os.path.join(d, f) for d, _, fs in os.walk(path) for f in fs]
        for fp in sorted(walk):
            if "__pycache__" in fp or os.path.splitext(fp)[1] not in (".py", ".sh", ".yaml", ".json", ".md"):
                continue
            members["repo/" + os.path.relpath(fp, root)] = fp
    buf = io.BytesIO()
    # gzip's header carries a timestamp: pin it to 0 so the same files always give the same bytes (and the same BUNDLE_SHA256)
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for arc in sorted(members):
            with open(members[arc], "rb") as fh:
                data = fh.read()
            ti = tarfile.TarInfo(arc)
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o755 if arc.endswith(".sh") else 0o644
            tf.addfile(ti, io.BytesIO(data))
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode()
    chunks = [b64[i:i + CHUNK_B64] for i in range(0, len(b64), CHUNK_B64)]
    if len(chunks) > MAX_CHUNKS:
        raise ValueError(f"bundle too large ({len(b64)} chars, {len(chunks)} chunks)")
    return chunks, hashlib.sha256(raw).hexdigest()


def build_spec(a, git_commit, bundle, deadline_epoch):
    chunks, bundle_sha = bundle
    result_dir = f"{a.mount}/runs/{a.run_name}_orch"
    sup = ["python3", "pod_supervisor.py", "--run-name", a.run_name, "--result-dir", result_dir,
           "--hard-timeout-s", str(a.hard_timeout_s)]
    for art in a.artifact:
        sup += ["--artifact", art]
    sup += ["--"] + shlex.split(a.job)
    names = [f"ORCH_BUNDLE_B64_{i}" for i in range(len(chunks))]
    boot = ('set -e; D=$(mktemp -d); { ' + " ".join(f'printf %s "${n}";' for n in names)
            + ' } | base64 -d | tar xz -C "$D"; cd "$D"; exec ' + shlex.join(sup))
    env = {"GIT_COMMIT": git_commit, "BUNDLE_SHA256": bundle_sha, **dict(zip(names, chunks)), **dict(getattr(a, "extra_env", {}) or {})}
    if getattr(a, "results_token", None):
        env["RESULTS_TOKEN"] = a.results_token
    # REST v2 create body (nested gpu / mounts; v1's flat fields are rejected with 422)
    spec = {"name": C.tag_name(a.run_name, deadline_epoch), "image": a.image, "cloud": "SECURE",
            "gpu": {"id": a.gpu, "count": int(getattr(a, "gpu_count", 1) or 1)}, "dataCenterIds": [a.data_center],
            "mounts": {"network": [{"volumeId": a.volume_id, "path": a.mount}]}, "disk": int(a.container_disk_gb), "env": env,
            "entrypoint": ["bash", "-lc"], "cmd": [boot]}
    if getattr(a, "ports", None):
        spec["ports"] = list(a.ports)
    return spec


def redact(spec):
    s = json.loads(json.dumps(spec))
    s["env"] = {k: ("<set>" if v else "<unset>") for k, v in s["env"].items()}
    return s


def preflight(api, a):
    pods = api.list_pods()
    running = [p for p in pods if C.is_running(p)]
    ok, reasons, worst = C.check_budget(price_per_hr=a.max_hourly_price, hard_timeout_s=a.hard_timeout_s,
                                        boot_allowance_s=a.boot_allowance_s,
                                        watchdog_latency_s=a.watchdog_latency_s, billed_usd=api.billed_total(),
                                        ledger_floor_usd=a.ledger_floor_usd, other_running=len(running))
    if not C.RUN_NAME_RE.match(a.run_name):
        ok, reasons = False, reasons + ["run name must match " + C.RUN_NAME_RE.pattern]
    if any(str(p.get("name", "")).startswith(a.run_name + C.DEADLINE_TAG) for p in pods):
        ok, reasons = False, reasons + ["a pod with this name already exists"]
    return {"ok": ok, "reasons": reasons, "worst_case_usd": round(worst, 2), "running_pods": len(running),
            "stopped_pods": len(pods) - len(running)}


def launch(api, a, git_commit, now=time.time):
    bundle = make_bundle(getattr(a, "bundle_files", []), getattr(a, "repo_paths", []))
    plan = preflight(api, a)
    t_create = now()
    deadline = t_create + a.boot_allowance_s + a.hard_timeout_s  # off-pod watchdog stops the pod after this
    spec = build_spec(a, git_commit, bundle, deadline)
    out = {"preflight": plan, "spec": redact(spec), "bundle_chunks": len(bundle[0]), "bundle_sha256": bundle[1], "created": False,
           "deadline_epoch": int(deadline), "deadline_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(deadline))}
    if not plan["ok"]:
        return 3, out
    if a.confirm_paid != a.run_name:
        out["note"] = "dry run: pass --confirm-paid RUN_NAME (after owner approval) to create the pod"
        return 0, out
    if not getattr(a, "watchdog_armed", False):
        out["note"] = ("refused: confirm the GitHub watchdog is live (secret RUNPOD_API_KEY set, workflow on the default branch, "
                       "a successful run seen) and pass --watchdog-armed")
        return 3, out
    try:
        pod = api.create_pod(spec)
    except C.RunPodError as e:      # report the server's reason (never the request: it holds the token and the bundle)
        out["create_error"] = {"code": e.code, "detail": e.detail}
        return 3, out
    out.update(created=True, pod_id=pod.get("id"))
    price = pod.get("cost", pod.get("costPerHr"))
    if pod.get("id") and price is not None and price > a.max_hourly_price:  # price is only known after creation
        api.stop_pod(pod["id"])
        out.update(stopped_for_price=True, cost_per_hr=price)
        return 3, out
    out["cost_per_hr"] = price
    if getattr(a, "ports", None) and pod.get("id"):
        out["proxy_urls"] = {p.split("/")[0]: f"https://{pod['id']}-{p.split('/')[0]}.proxy.runpod.net" for p in a.ports if p.endswith("/http")}
    return 0, out


def status(api, now=time.time, log_lines=20):
    """Everything a new session needs: pods with deadlines, spend, and the tail of the watchdog log branch (if fetchable)."""
    t = now()
    pods = []
    for p in api.list_pods():
        dl = C.parse_deadline(p.get("name"))
        pods.append({"id": p.get("id"), "name": p.get("name"), "state": C.pod_status(p),
                     "deadline_utc": None if dl is None else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(dl)),
                     "overdue_s": None if dl is None else max(0, int(t - dl)) if C.is_running(p) else 0})
    out = {"pods": pods, "running": sum(1 for p in pods if p["state"] == "RUNNING"), "billed_total_usd": round(api.billed_total(), 2)}
    try:
        subprocess.run(["git", "fetch", "-q", "origin", "runpod-logs"], cwd=HERE, capture_output=True, timeout=30)
        r = subprocess.run(["git", "show", "FETCH_HEAD:enforce_events.jsonl"], cwd=HERE, capture_output=True, text=True, timeout=30)
        out["watchdog_log_tail"] = r.stdout.strip().splitlines()[-log_lines:] if r.returncode == 0 else "no runpod-logs branch yet"
    except Exception as e:
        out["watchdog_log_tail"] = f"unavailable ({type(e).__name__})"
    out["note"] = "DONE.json / events.jsonl for each run live on the volume under /workspace/runs/<run>_orch (readable only from a pod or S3 keys)"
    return out


def check_access(api, volume_id=DEFAULTS["volume_id"]):
    """Read-only access report. The stop probe targets a nonexistent id, so it can never stop a real pod."""
    rep = {}
    for name, fn in (("list_pods", api.list_pods), ("billing", api.billed_total)):
        try:
            fn()
            rep[name] = "ok"
        except C.RunPodError as e:
            rep[name] = f"FAIL {e.code}"
    try:
        rep["volume_present"] = any(v.get("id") == volume_id for v in api.list_network_volumes())
    except C.RunPodError as e:
        rep["volume_present"] = f"FAIL {e.code}"
    try:
        api.stop_pod("nonexistent000probe")
        rep["stop_probe"] = "UNEXPECTED success"
    except C.RunPodError as e:
        rep["stop_probe"] = ("NO WRITE SCOPE" if e.code in (401, 403) else
                             "authorized (server reports pod does not exist)" if "not exist" in e.detail else f"inconclusive {e.code}")
    return rep


def add_job_args(p, job_required=True):
    p.add_argument("--run-name", required=job_required)
    p.add_argument("--job", required=job_required, help="command run on the pod from the bundle dir")
    p.add_argument("--hard-timeout-s", type=int, required=job_required)
    p.add_argument("--max-hourly-price", type=float, required=True, help="USD/h you accept; bounds the budget check")
    p.add_argument("--ledger-floor-usd", type=float, default=0.0, help="conservative spend from docs/project-status.md")
    p.add_argument("--boot-allowance-s", type=int, default=600, help="time for pod start/image pull before the supervisor runs")
    p.add_argument("--watchdog-latency-s", type=int, default=600, help="allowed delay of the 5-minute GitHub watchdog (cron can lag)")
    p.add_argument("--watchdog-armed", action="store_true", help="owner/agent attestation that the GitHub watchdog is live")
    p.add_argument("--artifact", action="append", default=[])
    p.add_argument("--bundle-file", action="append", default=[], dest="bundle_files", help="extra file from eval/runpod/")
    p.add_argument("--repo-path", action="append", default=[], dest="repo_paths", help="repo-relative file/dir shipped under repo/")
    for k, v in (("gpu", DEFAULTS["gpu"]), ("data-center", DEFAULTS["data_center"]), ("volume-id", DEFAULTS["volume_id"]),
                 ("mount", DEFAULTS["mount"]), ("image", DEFAULTS["image"])):
        p.add_argument("--" + k, default=v)
    p.add_argument("--container-disk-gb", type=int, default=DEFAULTS["container_disk_gb"])
    p.add_argument("--gpu-count", type=int, default=1, help="GPUs on the one pod (REST v2 gpu.count)")
    p.add_argument("--confirm-paid", default="", help="must equal --run-name to create a pod")
    p.add_argument("--port", action="append", default=[], dest="ports", help="expose a pod port, e.g. 8000/http (RunPod HTTPS proxy)")
    p.add_argument("--results-token-file", default="", help="file holding the results-endpoint token (created 0600 if missing; must be outside the repo)")


def lifecycle_args(ns):
    ns.run_name = ns.run_name or "lifecycle_test_" + time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    if not ns.run_name.startswith("lifecycle_test_"):
        raise SystemExit("lifecycle test run names must start with lifecycle_test_")
    ns.job = f"python3 lifecycle_test_job.py --out {ns.mount}/runs/{ns.run_name}_job"
    ns.hard_timeout_s = 60
    ns.artifact = [f"{ns.mount}/runs/{ns.run_name}_job/*"]
    ns.bundle_files = ["lifecycle_test_job.py"]
    return ns


BOREAL_V2_REPO_PATHS = [
    "eval/__init__.py", "eval/metrics.py", "eval/run_matrix.py", "eval/aggregate_seeds.py", "eval/boreal_split_audit.py",
    "eval/datasets.yaml", "eval/datasets_boreal_v2.yaml",
    "eval/runpod/boreal_v2_materialize.py", "eval/runpod/boreal_v2_train_eval.sh", "eval/runpod/results_server.py",
    "eval/runpod/cache_equivalence_check.py",
    "docs/experiments/boreal_v2/filelists.json", "docs/experiments/boreal_v2/split_audit.json",
    "tests/__init__.py", "tests/test_eval_metrics.py", "tests/test_aggregate_seeds.py", "tests/test_run_matrix.py"]
# RunPod rejects very large environments (60 KB accepted, 300 KB rejected with HTTP 500); keep the whole bundle well under 100 KB.
BOREAL_V2_MAX_BUNDLE_B64 = 100_000


def boreal_v2_args(ns):
    tag = getattr(ns, "run_tag", "") or "boreal_v2"          # a retry after an aborted attempt must use a NEW tag (never overwrites)
    if not C.RUN_NAME_RE.match(tag) or not tag.startswith("boreal_v2"):
        raise SystemExit("run tag must match boreal_v2*")
    ns.run_name = ns.run_name or ("boreal_v2_train_eval" if tag == "boreal_v2" else tag + "_train_eval")
    ns.extra_env = {"RUN_TAG": tag} if tag != "boreal_v2" else {}
    if getattr(ns, "cache", ""):                       # documented speed-only protocol deviation; the job verifies pixel equivalence first
        ns.extra_env["CACHE_MODE"] = ns.cache
    if getattr(ns, "seeds", ""):
        if not all(x in "012" for x in ns.seeds.split()):
            raise SystemExit("--seeds must be a subset of '0 1 2'")
        ns.extra_env["SEEDS"] = ns.seeds
    for spec in getattr(ns, "prior_ckpt", []) or []:     # SEED=PATH:SHA256 (a seed trained by an earlier attempt, reused read-only)
        seed, rest = spec.split("=", 1)
        path, sha = rest.rsplit(":", 1)
        if seed not in "012" or not path.startswith("/workspace/runs/") or len(sha) != 64:
            raise SystemExit("bad --prior-ckpt; expected SEED=/workspace/runs/...pt:SHA256")
        ns.extra_env[f"PRIOR_CKPT_{seed}"] = path
        ns.extra_env[f"PRIOR_SHA_{seed}"] = sha
    if getattr(ns, "epoch_limit_s", 0):
        ns.extra_env["EPOCH_LIMIT_S"] = str(ns.epoch_limit_s)
    ns.job = "bash repo/eval/runpod/boreal_v2_train_eval.sh"
    ns.hard_timeout_s = 16200
    ns.repo_paths = list(BOREAL_V2_REPO_PATHS)
    ns.bundle_files = []
    ns.artifact = [f"/workspace/runs/{tag}/real_boreal_v2_seed*/real_boreal_v2_best_seed*.pt", f"/workspace/runs/{tag}/results_bundle.tgz"]
    ns.ports = ns.ports or ["8000/http"]
    return ns


def transfer_args(ns):
    ns.run_name = ns.run_name or "transfer_test_" + time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    if not ns.run_name.startswith("transfer_test_"):
        raise SystemExit("transfer test run names must start with transfer_test_")
    script = ("checkpoint_backup_job.py" if getattr(ns, "checkpoint_backup", False) else
              "cache_check_job.py" if getattr(ns, "cache_check", False) else
              "stop_probe_job.py" if getattr(ns, "stop_probe", False) else
              "diagnose_job.py" if getattr(ns, "diagnose", False) else "transfer_test_job.py")
    ns.job = f"python3 {script} --out {ns.mount}/runs/{ns.run_name}_job --serve-seconds {1800 if script == 'checkpoint_backup_job.py' else 600 if script in ('diagnose_job.py', 'cache_check_job.py') else 420}" if script != "stop_probe_job.py" else f"python3 stop_probe_job.py --out {ns.mount}/runs/{ns.run_name}_job"
    ns.hard_timeout_s = (2400 if script == "checkpoint_backup_job.py" else 1200 if script == "cache_check_job.py"
                         else 900 if script == "diagnose_job.py" else 600)
    ns.artifact = []
    ns.bundle_files = [script, "results_server.py"]
    ns.ports = ns.ports or ["8000/http"]
    if getattr(ns, "diag_tag", ""):
        ns.extra_env = {**(getattr(ns, "extra_env", {}) or {}), "DIAG_TAG": ns.diag_tag}
    return ns


def load_token(path):
    """Read (or create with mode 0600) the results token. Refuses a path inside the repository."""
    import secrets
    root = os.path.realpath(os.path.dirname(os.path.dirname(HERE)))
    path = os.path.realpath(path)
    if path == root or path.startswith(root + os.sep):
        raise SystemExit("token file must live outside the repository")
    if not os.path.exists(path):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(32) + "\n")
    return open(path).read().strip()


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-access")
    sub.add_parser("status")
    sub.add_parser("enforce")
    for name in ("preflight", "launch"):
        add_job_args(sub.add_parser(name))
    bv = sub.add_parser("boreal-v2")
    add_job_args(bv, job_required=False)
    bv.set_defaults(run_name="", job="", hard_timeout_s=16200)
    bv.add_argument("--cache", default="", choices=["", "ram"], help="Ultralytics cache mode (deviation from v1 args; default none)")
    bv.add_argument("--seeds", default="", help="seeds to train in this run, e.g. '1 2' (default all three)")
    bv.add_argument("--prior-ckpt", action="append", default=[], help="SEED=/workspace/runs/...pt:SHA256 of a seed trained by an earlier attempt")
    bv.add_argument("--epoch-limit-s", type=int, default=0, help="speed-guard limit for mean epoch 2-4 seconds (default 60 in the job)")
    bv.add_argument("--run-tag", default="", help="output directory tag under /workspace/runs (default boreal_v2; use boreal_v2_try2 etc. for a retry)")
    tt = sub.add_parser("transfer-test")
    add_job_args(tt, job_required=False)
    tt.set_defaults(run_name="", job="", hard_timeout_s=600)
    tt.add_argument("--diag-tag", default="", help="with --diagnose: run tag whose logs to export (default boreal_v2)")
    tt.add_argument("--checkpoint-backup", action="store_true", help="run checkpoint_backup_job.py: export exactly the three Model B v2 checkpoints behind the token")
    tt.add_argument("--cache-check", action="store_true", help="run cache_check_job.py (Ultralytics cache=ram/disk feasibility and pixel equivalence)")
    tt.add_argument("--stop-probe", action="store_true", help="run stop_probe_job.py (which on-pod method can stop the pod?)")
    tt.add_argument("--diagnose", action="store_true", help="run diagnose_job.py (host probe + export of earlier run logs) instead of the payload test")
    lt = sub.add_parser("lifecycle-test")
    add_job_args(lt, job_required=False)
    lt.set_defaults(run_name="", job="", hard_timeout_s=60)
    a = ap.parse_args(argv)
    api = C.RunPodAPI()
    if a.cmd == "check-access":
        rep = check_access(api)
        print(json.dumps(rep, indent=2))
        return 0 if rep.get("stop_probe", "").startswith("authorized") else 3
    if a.cmd == "status":
        print(json.dumps(status(api), indent=2))
        return 0
    if a.cmd == "enforce":
        import watchdog
        return watchdog.enforce(api, lambda n, **f: print(C.utc_now(), n, f))
    if a.cmd == "lifecycle-test":
        a = lifecycle_args(a)
    if a.cmd == "transfer-test":
        a = transfer_args(a)
    if a.cmd == "boreal-v2":
        a = boreal_v2_args(a)
    a.results_token = load_token(a.results_token_file) if getattr(a, "results_token_file", "") else None
    commit = os.environ.get("GIT_COMMIT", "unknown")
    if a.cmd == "preflight":
        out = {"preflight": preflight(api, a)}
        print(json.dumps(out, indent=2))
        return 0 if out["preflight"]["ok"] else 3
    if a.cmd in ("transfer-test", "boreal-v2"):
        a.cmd = "launch"
    rc, out = launch(api, a, commit)
    print(json.dumps(out, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
