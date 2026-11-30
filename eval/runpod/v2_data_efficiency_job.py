#!/usr/bin/env python3
"""
eval/runpod/v2_data_efficiency_job.py — V2 GPU experiment: "does synthetic data help when real data is scarce?"

Runs on ONE RunPod pod with N GPUs (one training per GPU at a time), volume `wildfire-datasets` at /workspace, from a git checkout of
this repository at a pinned commit, under eval/runpod/pod_supervisor.py (which stops the pod when this exits).

Design (fixed before any training; docs/experiments/v2_data_efficiency.md):
  real fraction   r10 / r25 / r50 / r100 = nested whole-clip subsets of the frozen Boreal v2 TRAIN partition
                  (docs/experiments/v2_data_efficiency/subsets.json, eval/v2_data_efficiency_subsets.py)
  condition       real   = the Boreal subset only
                  mixed  = the Boreal subset + all 3,479 synth_smoke_v1 train images (frozen, untouched)
  seeds           0, 1, 2
  real r100       = the existing Model B v2 checkpoints (not retrained; re-evaluated here as the reference)
  budget          equal image presentations for every run: epochs = round(100 * 3462 / n_train_images), i.e. the compute of one
                  Model B v2 training. patience = epochs (no early stopping). Everything else = the Model B v2 recipe (YOLOv8s from COCO,
                  imgsz 640, batch 32, AdamW lr0 0.002 momentum 0.9 warmup_bias_lr 0.0, deterministic, cache=ram as in Boreal v2).
  selection       best.pt by fitness on the FULL Boreal v2 val split (same for every run); test sets are never used for selection.
  evaluation      eval/run_matrix.py (the one harness) on boreal_v2_test / _pos / _neg, synth_test_pos / _all, and FASDD smoke-positive
                  (external, exploratory) when present on the volume.

Never modifies frozen data: datasets are symlink farms under the NEW run directory; aborts if the run directory exists.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = os.environ.get("WORKSPACE", "/workspace")       # override only for local dry tests
TAG = os.environ.get("RUN_TAG", "v2_dataeff")
OUT = f"{W}/runs/{TAG}"
SPL = f"{W}/splits/boreal_v2"
SYN = f"{W}/synth_smoke_v1"
EXP = f"{OUT}/export"
# Attempt 1 (v2_dataeff, 2026-11-30) ran at ~17 s/epoch with GPUs ~3% busy: Ultralytics writes last.pt/best.pt every epoch and the run directory
# was on the network volume. Training now writes to the pod's local disk; each finished run is copied to the volume. Protocol unchanged.
LOCAL = os.environ.get("LOCAL_DIR", "/root/v2_local")
TRAIN_DEADLINE_S = int(os.environ.get("TRAIN_DEADLINE_S", "63000"))   # no training STARTS after this; running ones are cut here + 1 h

FULL_TRAIN = 3462
BASE_EPOCHS = 100
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0 1 2").split()]
FRACTIONS = os.environ.get("FRACTIONS", "r10 r25 r50 r100").split()
T0 = time.time()
STATE = {"phase": "starting", "runs": {}}
LOCK = threading.Lock()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_status():
    with LOCK:
        s = dict(STATE, t=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), elapsed_s=int(time.time() - T0))
    tmp = f"{EXP}/status.tmp"
    json.dump(s, open(tmp, "w"), indent=1)
    os.replace(tmp, f"{EXP}/status.json")


def status_loop():
    while True:
        try:
            for name, r in list(STATE["runs"].items()):
                rc = f"{LOCAL}/train/{name}/results.csv"
                if not os.path.exists(rc):
                    rc = f"{OUT}/train/{name}/results.csv"
                if os.path.exists(rc):
                    rows = open(rc).read().strip().splitlines()
                    r["epochs_done"] = max(0, len(rows) - 1)
                    if len(rows) > 1:
                        hdr = [h.strip() for h in rows[0].split(",")]
                        last = dict(zip(hdr, rows[-1].split(",")))
                        r["last_val_mAP50"] = last.get("metrics/mAP50(B)")
            write_status()
        except Exception as e:
            log("status error", e)
        time.sleep(30)


# ------------------------------------------------------------------ setup / integrity

def setup():
    if os.path.exists(OUT):
        sys.exit(f"ABORT: {OUT} exists (refusing to overwrite)")
    os.makedirs(EXP)
    json.dump({"files": {}}, open(f"{EXP}/export_manifest.json", "w"))
    threading.Thread(target=status_loop, daemon=True).start()
    if os.environ.get("RESULTS_TOKEN"):
        subprocess.Popen([sys.executable, f"{REPO}/eval/runpod/results_server.py", "--root", EXP, "--port", "8000", "--serve-seconds", "60000"],
                         stdout=open(f"{OUT}/results_server.log", "w"), stderr=subprocess.STDOUT)
    STATE["phase"] = "env"
    r = sh(f"{sys.executable} -m pip install -q --break-system-packages ultralytics==8.4.173 pyyaml pillow numpy 2>&1 | tail -2")
    log("pip", r.stdout.strip())
    import torch
    import ultralytics
    env = {"ultralytics": ultralytics.__version__, "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
           "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "nproc": os.cpu_count(),
           "mem_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1),
           "git_commit": sh(f"git -C {REPO} rev-parse HEAD").stdout.strip(), "python": sys.version.split()[0]}
    log("ENV", json.dumps(env))
    json.dump(env, open(f"{OUT}/environment.json", "w"), indent=1)
    STATE["env"] = env

    STATE["phase"] = "integrity"
    frozen = json.load(open(f"{REPO}/docs/experiments/boreal_v2/split_audit.json"))["filelist_sha256"]
    for p in ("train", "val", "test"):
        names = sorted(os.listdir(f"{SPL}/images/{p}"))
        if hashlib.sha256("\n".join(names).encode()).hexdigest() != frozen[p]:
            sys.exit(f"ABORT: boreal_v2 {p} file list does not match the frozen hash")
    r = sh(f"cd {SYN} && sha256sum -c --quiet {W}/incoming/synth_smoke_v1.SHA256SUMS")
    if r.returncode != 0:
        sys.exit("ABORT: synth_smoke_v1 hash check failed: " + r.stdout[-500:] + r.stderr[-500:])
    log("integrity OK (boreal_v2 file lists, synth_smoke_v1 10,616 hashes)")
    # fetch the COCO start weights once, so parallel trainings do not race on the same download
    os.makedirs(LOCAL, exist_ok=True)
    r = sh(f"cd {LOCAL} && {sys.executable} -c \"from ultralytics import YOLO; YOLO('yolov8s.pt')\"")
    log("yolov8s.pt", "ok" if os.path.exists(f"{LOCAL}/yolov8s.pt") else ("MISSING " + r.stdout[-300:] + r.stderr[-300:]))
    return env


def farm(name, items):
    """Symlink farm <OUT>/data/<name>/{images,labels}/train from (image_path, label_path_or_None). Labels are symlinked when they
    exist; a missing label = background image (Ultralytics treats it as empty)."""
    d = f"{LOCAL}/data/{name}"
    os.makedirs(f"{d}/images/train")
    os.makedirs(f"{d}/labels/train")
    for img, lab in items:
        b = os.path.basename(img)
        os.symlink(img, f"{d}/images/train/{b}")
        if lab and os.path.exists(lab):
            os.symlink(lab, f"{d}/labels/train/{os.path.splitext(b)[0]}.txt")
    return d


def build_data():
    STATE["phase"] = "data"
    subsets = json.load(open(f"{REPO}/docs/experiments/v2_data_efficiency/subsets.json"))["subsets"]
    # shared val farm (full Boreal v2 val), so no Ultralytics label cache is ever written into the frozen split directory
    val = sorted(os.listdir(f"{SPL}/images/val"))
    vd = f"{LOCAL}/data/val"
    os.makedirs(f"{vd}/images/val")
    os.makedirs(f"{vd}/labels/val")
    for b in val:
        os.symlink(f"{SPL}/images/val/{b}", f"{vd}/images/val/{b}")
        lab = f"{SPL}/labels/val/{os.path.splitext(b)[0]}.txt"
        if os.path.exists(lab):
            os.symlink(lab, f"{vd}/labels/val/{os.path.splitext(b)[0]}.txt")
    syn = sorted(glob.glob(f"{SYN}/images/train/*"))
    if len(syn) != 3479:
        sys.exit(f"ABORT: expected 3479 synth train images, found {len(syn)}")
    syn_items = [(p, f"{SYN}/labels/train/{os.path.splitext(os.path.basename(p))[0]}.txt") for p in syn]
    runs = []
    for fr in FRACTIONS:
        names = subsets[fr]["files"]
        have = set(os.listdir(f"{SPL}/images/train"))
        miss = [n for n in names if n not in have]
        if miss:
            sys.exit(f"ABORT: {fr}: {len(miss)} subset files missing from the Boreal v2 train split")
        real = [(f"{SPL}/images/train/{n}", f"{SPL}/labels/train/{os.path.splitext(n)[0]}.txt") for n in names]
        for cond in ("real", "mixed"):
            if fr == "r100" and cond == "real":
                continue                      # = existing Model B v2 (reference, re-evaluated below)
            items = real + (syn_items if cond == "mixed" else [])
            d = farm(f"{cond}_{fr}", items)
            n = len(items)
            yml = f"{d}/data.yaml"
            open(yml, "w").write(f"path: {d}\ntrain: images/train\nval: {vd}/images/val\nnames:\n  0: smoke\n")
            epochs = max(1, round(BASE_EPOCHS * FULL_TRAIN / n))
            for s in SEEDS:
                runs.append({"name": f"{cond}_{fr}_seed{s}", "cond": cond, "fraction": fr, "seed": s, "data": yml, "n_train": n,
                             "n_real": len(real), "n_synth": n - len(real), "epochs": epochs, "subset_sha256": subsets[fr]["filelist_sha256"]})
    order = {"mixed_r100": 0, "mixed_r50": 1, "mixed_r25": 2, "mixed_r10": 3, "real_r50": 4, "real_r25": 5, "real_r10": 6}
    runs.sort(key=lambda r: (order[f"{r['cond']}_{r['fraction']}"], r["seed"]))   # most important first: Model C (mixed r100) and the mixed arms
    json.dump(runs, open(f"{OUT}/plan.json", "w"), indent=1)
    for r in runs:
        STATE["runs"][r["name"]] = {"state": "queued", "epochs": r["epochs"], "n_train": r["n_train"]}
    log(f"planned {len(runs)} trainings:", [(r["name"], r["epochs"], r["n_train"]) for r in runs])
    return runs


# ------------------------------------------------------------------ training

def train(run, gpu, workers, cache):
    name = run["name"]
    STATE["runs"][name].update(state="training", gpu=gpu, start_s=int(time.time() - T0))
    args = (f"yolo detect train model=yolov8s.pt data={run['data']} epochs={run['epochs']} patience={run['epochs']} imgsz=640 batch=32 "
            f"seed={run['seed']} deterministic=True workers={workers} plots=True optimizer=AdamW lr0=0.002 momentum=0.9 warmup_bias_lr=0.0 "
            f"{'cache=ram ' if cache else ''}device={gpu} project={LOCAL}/train name={name} exist_ok=False")
    t0 = time.time()
    limit = max(600, TRAIN_DEADLINE_S + 3600 - int(time.time() - T0))
    with open(f"{OUT}/train/{name}_train.log", "w") as lf:
        try:
            rc = subprocess.run(args, shell=True, stdout=lf, stderr=subprocess.STDOUT, cwd=LOCAL, timeout=limit).returncode
        except subprocess.TimeoutExpired:
            sh(f"pkill -f 'name={name} '")
            rc = -9
    wall = int(time.time() - t0)
    if os.path.isdir(f"{LOCAL}/train/{name}"):
        shutil.copytree(f"{LOCAL}/train/{name}", f"{OUT}/train/{name}")
    best = f"{OUT}/train/{name}/weights/best.pt"
    rec = dict(run, train_rc=rc, train_wall_seconds=wall, gpu=gpu, workers=workers, cache="ram" if cache else "none", command=args,
               environment=STATE.get("env"))
    rows = open(f"{OUT}/train/{name}/results.csv").read().strip().splitlines() if os.path.exists(f"{OUT}/train/{name}/results.csv") else []
    rec["epochs_completed"] = max(0, len(rows) - 1)
    rec["complete"] = rc == 0 and rec["epochs_completed"] == run["epochs"] and os.path.exists(best)
    if os.path.exists(best):
        ck = f"{OUT}/train/{name}/{name}.pt"
        shutil.copy(best, ck)
        rec["checkpoint"], rec["checkpoint_sha256"] = ck, sha256(ck)
    json.dump(rec, open(f"{OUT}/train/{name}/train_config.json", "w"), indent=1)
    STATE["runs"][name].update(state="done" if rec["complete"] else "FAILED", rc=rc, wall_s=wall, sha256=rec.get("checkpoint_sha256"))
    log(f"TRAIN_DONE {name} rc={rc} wall={wall}s complete={rec['complete']}")
    return rec


def train_all(runs, env):
    STATE["phase"] = "train"
    os.makedirs(f"{OUT}/train", exist_ok=True)
    os.makedirs(f"{LOCAL}/train", exist_ok=True)
    ngpu = max(1, len(env["gpus"]))
    workers = max(2, min(8, (env["nproc"] or 8) // ngpu - 1))
    need_gb = 6 * ngpu + 8
    cache = env["mem_gb"] >= need_gb
    log(f"{ngpu} GPU(s), workers/run={workers}, cache={'ram' if cache else 'none'} (host {env['mem_gb']} GB, need {need_gb})")
    if not cache:
        json.dump({"deviation": "cache=none (host RAM too small for cache=ram)", "mem_gb": env["mem_gb"]}, open(f"{OUT}/PROTOCOL_NOTE.json", "w"))
    q = list(runs)
    recs = []

    def worker(g):
        while True:
            with LOCK:
                if not q:
                    return
                if time.time() - T0 > TRAIN_DEADLINE_S:
                    for r in q:
                        STATE["runs"][r["name"]]["state"] = "SKIPPED_time_guard"
                    log(f"time guard: {len(q)} trainings not started", [r["name"] for r in q])
                    q.clear()
                    return
                r = q.pop(0)
            try:
                recs.append(train(r, g, workers, cache))
            except Exception as e:
                log(f"TRAIN_ERROR {r['name']}: {e}")
                STATE["runs"][r["name"]].update(state="FAILED", error=str(e)[:300])
    ts = [threading.Thread(target=worker, args=(g,)) for g in range(ngpu)]
    for t in ts:
        t.start()
        time.sleep(20)                       # stagger dataset caching
    for t in ts:
        t.join()
    return recs


# ------------------------------------------------------------------ evaluation

def evaluate(recs):
    import yaml
    STATE["phase"] = "evaluate"
    ext_y = yaml.safe_load(open(f"{REPO}/eval/datasets_external.yaml"))
    models = {}
    for k, m in ext_y["models"].items():                    # references: the six frozen Level 3 checkpoints, located on the volume
        if m["family"] == "B":
            p = {0: f"{W}/runs/boreal_v2_try3/real_boreal_v2_seed0/real_boreal_v2_best_seed0.pt",
                 1: f"{W}/runs/boreal_v2_try4/real_boreal_v2_seed1/real_boreal_v2_best_seed1.pt",
                 2: f"{W}/runs/boreal_v2_try4/real_boreal_v2_seed2/real_boreal_v2_best_seed2.pt"}[m["seed"]]
            name = f"real_r100_seed{m['seed']}"
        else:
            sfx = "" if m["seed"] == 0 else f"_seed{m['seed']}"
            p = f"{W}/runs/synth_smoke_a_v1{sfx}/synth_smoke_best_v1{sfx}.pt"
            name = f"synth_only_seed{m['seed']}"
        if os.path.exists(p) and sha256(p) == m["sha256"]:
            models[name] = {"train_domain": "real" if m["family"] == "B" else "synthetic", "family": m["family"], "seed": m["seed"],
                            "checkpoint": p, "sha256": m["sha256"]}
        else:
            log(f"reference {name} not found or hash mismatch at {p}; excluded")
    for r in recs:
        if r.get("complete"):
            models[r["name"]] = {"train_domain": "real" if r["cond"] == "real" else "mixed", "family": r["cond"], "seed": r["seed"],
                                 "checkpoint": r["checkpoint"], "sha256": r["checkpoint_sha256"]}
    json.dump(models, open(f"{OUT}/models_evaluated.json", "w"), indent=1)
    log(f"evaluating {len(models)} models")

    cfg = yaml.safe_load(open(f"{REPO}/eval/datasets_boreal_v2.yaml"))
    cfg["models"] = models
    ds = ["boreal_v2_test", "boreal_v2_test_pos", "boreal_v2_test_neg", "synth_test_pos", "synth_test_all"]
    cfg["cells"] = {"models": list(models), "datasets": ds}
    yaml.safe_dump(cfg, open(f"{OUT}/eval_internal.yaml", "w"), sort_keys=False)
    cells = ",".join(f"{m}:{d}" for m in models for d in ds)
    r = sh(f"cd {REPO} && {sys.executable} -m eval.run_matrix --config {OUT}/eval_internal.yaml --out {OUT}/eval_internal --bootstrap 1000 "
           f"--var BOREAL_V2_SPLIT={SPL} --var SYNTH_ROOT={SYN} --var RUNS={W}/runs --cells '{cells}' > {OUT}/eval_internal.log 2>&1")
    log("internal eval rc", r.returncode)
    rc_int = r.returncode

    rc_ext = None
    fasdd = f"{W}/external_eval/fasdd_uav_test_positive_v1"
    if os.path.isdir(fasdd):
        STATE["phase"] = "evaluate_external"
        v = f"{OUT}/ext/fasdd_uav_smoke_pos_v1"
        os.makedirs(f"{v}/images/test")
        os.makedirs(f"{v}/labels/test")
        for p in sorted(glob.glob(f"{fasdd}/images/*.jpg")):
            b = os.path.basename(p)
            os.symlink(p, f"{v}/images/test/{b}")
            lab = f"{fasdd}/labels_smoke_only/{os.path.splitext(b)[0]}.txt"
            if os.path.exists(lab):
                os.symlink(lab, f"{v}/labels/test/{os.path.splitext(b)[0]}.txt")
        e = dict(ext_y)
        e["datasets"] = {"fasdd_smoke_positive": ext_y["datasets"]["fasdd_smoke_positive"]}
        e["models"] = models
        e["cells"] = {"models": list(models), "datasets": ["fasdd_smoke_positive"]}
        yaml.safe_dump(e, open(f"{OUT}/eval_external.yaml", "w"), sort_keys=False)
        cells = ",".join(f"{m}:fasdd_smoke_positive" for m in models)
        r = sh(f"cd {REPO} && {sys.executable} -m eval.run_matrix --config {OUT}/eval_external.yaml --out {OUT}/eval_external "
               f"--var EXTERNAL_ROOT={OUT}/ext --var BACKUPS=/nonexistent --cells '{cells}' > {OUT}/eval_external.log 2>&1")
        rc_ext = r.returncode
        log("external eval rc", rc_ext)
    else:
        log("FASDD positive set not on the volume; external evaluation skipped")
    return rc_int, rc_ext


# ------------------------------------------------------------------ export

def export(recs, rc_int, rc_ext):
    STATE["phase"] = "export"
    sys.path.insert(0, f"{REPO}/eval/runpod")
    import results_server as RS
    small = [f"{OUT}/{f}" for f in ("plan.json", "environment.json", "models_evaluated.json", "eval_internal.yaml", "eval_external.yaml",
                                     "eval_internal.log", "eval_external.log", "PROTOCOL_NOTE.json") if os.path.exists(f"{OUT}/{f}")]
    tr = []
    for r in recs:
        d = f"{OUT}/train/{r['name']}"
        tr += [p for p in (f"{d}/results.csv", f"{d}/args.yaml", f"{d}/train_config.json", f"{OUT}/train/{r['name']}_train.log") if os.path.exists(p)]
    ev = [p for p in glob.glob(f"{OUT}/eval_*/**", recursive=True) if os.path.isfile(p)]
    rel = [os.path.relpath(p, OUT) for p in small + tr + ev]
    sh(f"cd {OUT} && tar czf {EXP}/results_bundle.tgz " + " ".join(f"'{p}'" for p in rel))
    names = ["results_bundle.tgz"]
    for r in recs:                              # checkpoints: small (22 MB each); exported so they can be backed up locally
        if r.get("checkpoint"):
            shutil.copy(r["checkpoint"], f"{EXP}/{os.path.basename(r['checkpoint'])}")
            names.append(os.path.basename(r["checkpoint"]))
    n_ok = sum(1 for r in recs if r.get("complete"))
    done = {"job_rc": 0 if (n_ok == len(recs) and rc_int == 0) else 1, "trainings_complete": n_ok, "trainings_planned": len(recs),
            "eval_internal_rc": rc_int, "eval_external_rc": rc_ext, "elapsed_s": int(time.time() - T0)}
    json.dump(done, open(f"{EXP}/job_summary.json", "w"), indent=1)
    names.append("job_summary.json")
    man = RS.write_manifest(EXP, names)
    log("EXPORT_MANIFEST", {k: v["bytes"] for k, v in man.items()})
    STATE["phase"] = f"done_job_rc_{done['job_rc']}"
    write_status()
    return done


def main():
    env = setup()
    runs = build_data()
    recs = train_all(runs, env)
    rc_int, rc_ext = evaluate(recs)
    done = export(recs, rc_int, rc_ext)
    log("JOB_RESULT", json.dumps(done))
    wait = int(os.environ.get("SERVE_SECONDS", "3600"))
    if os.environ.get("RESULTS_TOKEN"):
        log(f"RESULTS READY: waiting up to {wait}s for the fetcher (POST /ack)")
        t = time.time()
        while time.time() - t < wait:
            if sh("pgrep -f results_server.py").returncode != 0:
                log("results fetched/acknowledged")
                break
            time.sleep(5)
    sys.exit(done["job_rc"])


if __name__ == "__main__":
    main()
