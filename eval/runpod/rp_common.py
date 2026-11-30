"""Shared pieces for RunPod job orchestration (stdlib only; imported by launch_job.py and pod_supervisor.py).

Credentials are read from the environment by name and are never logged, written to result files or put in exceptions.
"""
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

API_BASE = "https://api.runpod.io/v2"   # REST v1 (rest.runpod.io/v1) was retired 2026-11-15; migrated 2026-11-30
GRAPHQL_URL = "https://api.runpod.io/graphql"
UA = "wildfire-orchestrator/1"  # the default urllib User-Agent is rejected with 403

# Limits from CLAUDE.md "Autonomous Development and Compute Policy".
# Owner decision 2026-11-30 (V2): "use however much you like" with a $131.88 prepaid balance. Per-experiment cap raised to $40, cumulative
# project cap to $140 billed ($18.11 billed before V2 + about $120); the prepaid balance is the hard limit. Still one paid pod at a time.
LIMITS = {"per_experiment_usd": 40.0, "autonomous_usd": 140.0, "max_running_pods": 1}
RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,63}$")


class RunPodError(RuntimeError):
    def __init__(self, msg, code=None, detail=""):
        super().__init__(msg)
        self.code, self.detail = code, detail


class RunPodAPI:
    """Minimal REST client. `key` defaults to $RUNPOD_API_KEY. Has no delete method on purpose."""

    def __init__(self, key=None, base=API_BASE, timeout=30):
        self._key = key or os.environ.get("RUNPOD_API_KEY")
        if not self._key:
            raise RunPodError("RUNPOD_API_KEY is not set")
        self.base, self.timeout = base, timeout

    def _call(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method, headers={
            "Authorization": "Bearer " + self._key, "Content-Type": "application/json", "User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:  # never include request headers
            try:
                detail = str(json.loads(e.read()).get("error", ""))[:120]
            except Exception:
                detail = ""
            raise RunPodError(f"{method} {path} -> HTTP {e.code}", code=e.code, detail=detail) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise RunPodError(f"{method} {path} -> {type(e).__name__}") from None
        return json.loads(raw) if raw.strip() else {}

    def _list(self, path, key):
        """v2 wraps lists ({key: [...], pagination}) and pages them; return the plain list like v1 did."""
        out, cursor = [], None
        for _ in range(100):
            q = "?limit=100" + (f"&cursor={urllib.parse.quote(cursor)}" if cursor else "")
            r = self._call("GET", path + q)
            if isinstance(r, list):                 # tolerate a bare array
                return r
            out += r.get(key) or []
            pg = r.get("pagination") or {}
            if not pg.get("hasNextPage") or not pg.get("nextCursor"):
                break
            cursor = pg["nextCursor"]
        return out

    def list_pods(self):
        return self._list("/pods", "pods")

    def get_pod(self, pod_id):
        return self._call("GET", f"/pods/{pod_id}")

    def create_pod(self, spec):
        return self._call("POST", "/pods", spec)

    def stop_pod(self, pod_id):
        return self._call("POST", f"/pods/{pod_id}/action", {"action": "stop"})

    def list_network_volumes(self):
        return self._list("/network-volumes", "networkVolumes")

    def stop_pod_graphql(self, pod_id):
        """Stop via GraphQL `podStop`. The key RunPod injects into a pod gets HTTP 403 on REST stop but this mutation works with it
        (observed 2026-10-29: pod EXITED 9 s after the call). Only the podStop mutation exists here; there is no delete path."""
        if not re.fullmatch(r"[A-Za-z0-9]{6,40}", str(pod_id)):
            raise RunPodError("bad pod id")
        body = json.dumps({"query": 'mutation { podStop(input: {podId: "%s"}) { id desiredStatus } }' % pod_id}).encode()
        req = urllib.request.Request(GRAPHQL_URL, data=body, method="POST", headers={
            "Authorization": "Bearer " + self._key, "Content-Type": "application/json", "User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                res = json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            raise RunPodError(f"graphql podStop -> HTTP {e.code}", code=e.code) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise RunPodError(f"graphql podStop -> {type(e).__name__}") from None
        if res.get("errors"):
            raise RunPodError("graphql podStop -> errors", detail=str(res["errors"][0].get("message", ""))[:120])
        return res.get("data", {})

    def billed_total(self):
        """Total billed spend since 2026-09-01 (project start), all resource kinds, from the aggregated v2 billing endpoint."""
        r = self._call("GET", "/billing?bucketSize=month&startTime=2026-09-01T00:00:00Z&limit=100")
        recs = r.get("records", []) if isinstance(r, dict) else r
        return float(sum(float(x.get("totalAmount", 0.0) or 0.0) for x in recs))


def pod_status(pod):
    """v2 reports `status`; v1 reported `desiredStatus`."""
    return str(pod.get("status") or pod.get("desiredStatus") or "").upper()


def is_running(pod):
    return pod_status(pod) in ("RUNNING", "PROVISIONING", "STARTING")


def is_stopped(pod):
    return pod_status(pod) in ("EXITED", "STOPPED", "TERMINATED")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class EventLog:
    """Append-only JSONL log (one object per line) so a crash never corrupts earlier records."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def emit(self, event, /, **fields):
        rec = {"t": utc_now(), "event": event, **fields}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return rec


def write_json_new(path, obj):
    """Write JSON atomically and refuse to overwrite (results are never replaced)."""
    if os.path.exists(path):
        raise FileExistsError(path)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, path)  # fails if path appeared meanwhile
    os.remove(tmp)


DEADLINE_TAG = "__dl"
NAME_MAX = 60


def tag_name(run_name, deadline_epoch):
    """Pod name carrying its own hard deadline, so a stateless off-pod watchdog can enforce it: <run>__dl<epoch>."""
    name = f"{run_name}{DEADLINE_TAG}{int(deadline_epoch)}"
    if len(name) > NAME_MAX:
        raise ValueError("run name too long for a deadline-tagged pod name")
    return name


def parse_deadline(name):
    m = re.search(re.escape(DEADLINE_TAG) + r"(\d{9,11})$", str(name))
    return int(m.group(1)) if m else None


def check_budget(*, price_per_hr, hard_timeout_s, billed_usd, ledger_floor_usd=0.0, other_running=0, setup_margin_usd=0.25,
                 boot_allowance_s=0, watchdog_latency_s=0, limits=LIMITS):
    """Return (ok, reasons, worst_case_usd).

    Worst case = price * (boot allowance + hard timeout + watchdog latency) + margin. The off-pod watchdog stops the pod at its
    deadline (creation + boot allowance + hard timeout) plus its polling latency, even if the pod's own supervisor never starts."""
    worst = price_per_hr * (hard_timeout_s + boot_allowance_s + watchdog_latency_s) / 3600.0 + setup_margin_usd
    spent = max(billed_usd, ledger_floor_usd)  # billing lags by hours, so the ledger floor is the conservative bound
    reasons = []
    if other_running >= limits["max_running_pods"]:
        reasons.append(f"{other_running} pod(s) already running (limit {limits['max_running_pods']})")
    if worst > limits["per_experiment_usd"]:
        reasons.append(f"worst case ${worst:.2f} exceeds per-experiment limit ${limits['per_experiment_usd']:.2f}")
    if spent + worst > limits["autonomous_usd"]:
        reasons.append(f"spent ${spent:.2f} + worst case ${worst:.2f} exceeds autonomous allowance ${limits['autonomous_usd']:.2f}")
    return (not reasons), reasons, worst
