#!/usr/bin/env python3
"""
eval/runpod/v2_dataeff_eval_job.py — evaluation-only rerun for the V2 data-efficiency experiment (attempt 2, `v2_dataeff_try2`).

Why it exists: attempt 2 finished 20 of 21 trainings but its supervisor hard timeout (72,000 s) fired during evaluation, before export.
The evaluation predicted ~2.6 images/s because every model re-read the test images from the network volume. This job evaluates the SAME
26 models (models_evaluated.json written by attempt 2; every checkpoint hash re-verified) with the SAME harness and settings, after
copying the frozen test sets and the checkpoints to the pod's local disk once. Nothing about the protocol changes: no training, no
selection, same datasets (file-list pins checked by eval/run_matrix.py), same bootstrap.

Writes a NEW directory <run>/eval_rerun_<n>/ (never touches the attempt-2 files), then exports results + the 20 new checkpoints through
results_server.py (--allow-v2-checkpoints) and waits for the fetcher's /ack.
"""
import concurrent.futures as cf
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = os.environ.get("WORKSPACE", "/workspace")
RUN = f"{W}/runs/{os.environ.get('SOURCE_TAG', 'v2_dataeff_try2')}"
LOCAL = os.environ.get("LOCAL_DIR", "/root/v2_eval")
T0 = time.time()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def copy_tree(src, dst, threads=32):
    """Dereferencing parallel copy of images/<split> + labels/<split> (network volume -> local disk)."""
    jobs = []
    for root, _, files in os.walk(src, followlinks=True):
        rel = os.path.relpath(root, src)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        jobs += [(os.path.join(root, f), os.path.join(dst, rel, f)) for f in files]
    with cf.ThreadPoolExecutor(threads) as ex:
        list(ex.map(lambda j: shutil.copyfile(*j), jobs))
    return len(jobs)


def main():
    n = 1
    while os.path.exists(f"{RUN}/eval_rerun_{n}"):
        n += 1
    OUT = f"{RUN}/eval_rerun_{n}"
    EXP = f"{OUT}/export"
    os.makedirs(EXP)
    json.dump({"files": {}}, open(f"{EXP}/export_manifest.json", "w"))
    tok = os.environ.get("RESULTS_TOKEN")
    if tok:
        subprocess.Popen([sys.executable, f"{REPO}/eval/runpod/results_server.py", "--root", EXP, "--port", "8000", "--serve-seconds", "30000",
                          "--allow-v2-checkpoints"], stdout=open(f"{OUT}/results_server.log", "w"), stderr=subprocess.STDOUT)

    r = sh(f"{sys.executable} -m pip install -q --break-system-packages ultralytics==8.4.173 pyyaml pillow numpy 2>&1 | tail -2")
    import torch
    import ultralytics
    import yaml
    env = {"ultralytics": ultralytics.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
           "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "nproc": os.cpu_count(),
           "git_commit": sh(f"git -C {REPO} rev-parse HEAD").stdout.strip(), "python": sys.version.split()[0], "out": OUT}
    log("ENV", json.dumps(env))
    json.dump(env, open(f"{OUT}/environment.json", "w"), indent=1)

    # 1. models: attempt 2's list, hashes re-verified, copied to local disk
    models = json.load(open(f"{RUN}/models_evaluated.json"))
    os.makedirs(f"{LOCAL}/ckpt", exist_ok=True)
    for name, m in models.items():
        dst = f"{LOCAL}/ckpt/{name}.pt"
        shutil.copyfile(m["checkpoint"], dst)
        if sha256(dst) != m["sha256"]:
            sys.exit(f"ABORT: hash mismatch for {name}")
        m["checkpoint_on_volume"], m["checkpoint"] = m["checkpoint"], dst
    log(f"{len(models)} checkpoints copied and verified")

    # 2. test sets to local disk (pins are re-checked by run_matrix from the file lists)
    t = time.time()
    nb = copy_tree(f"{W}/splits/boreal_v2/images/test", f"{LOCAL}/boreal_v2/images/test") + \
        copy_tree(f"{W}/splits/boreal_v2/labels/test", f"{LOCAL}/boreal_v2/labels/test")
    ns = copy_tree(f"{W}/synth_smoke_v1/images/test", f"{LOCAL}/synth/images/test") + \
        copy_tree(f"{W}/synth_smoke_v1/labels/test", f"{LOCAL}/synth/labels/test")
    fasdd = f"{W}/external_eval/fasdd_uav_test_positive_v1"
    nf = 0
    if os.path.isdir(fasdd):
        v = f"{LOCAL}/ext/fasdd_uav_smoke_pos_v1"
        nf = copy_tree(f"{fasdd}/images", f"{v}/images/test") + copy_tree(f"{fasdd}/labels_smoke_only", f"{v}/labels/test")
    log(f"copied boreal {nb}, synth {ns}, fasdd {nf} files in {time.time() - t:.0f}s")

    # 3. internal matrix (identical config construction to v2_data_efficiency_job.evaluate)
    cfg = yaml.safe_load(open(f"{REPO}/eval/datasets_boreal_v2.yaml"))
    cfg["models"] = {k: {kk: vv for kk, vv in m.items() if kk != "checkpoint_on_volume"} for k, m in models.items()}
    ds = ["boreal_v2_test", "boreal_v2_test_pos", "boreal_v2_test_neg", "synth_test_pos", "synth_test_all"]
    cfg["cells"] = {"models": list(models), "datasets": ds}
    yaml.safe_dump(cfg, open(f"{OUT}/eval_internal.yaml", "w"), sort_keys=False)
    json.dump(models, open(f"{OUT}/models_evaluated.json", "w"), indent=1)
    t = time.time()
    r = sh(f"cd {REPO} && {sys.executable} -m eval.run_matrix --config {OUT}/eval_internal.yaml --out {OUT}/eval_internal --bootstrap 1000 "
           f"--var BOREAL_V2_SPLIT={LOCAL}/boreal_v2 --var SYNTH_ROOT={LOCAL}/synth --var RUNS={W}/runs > {OUT}/eval_internal.log 2>&1")
    rc_int = r.returncode
    log(f"internal eval rc {rc_int} in {time.time() - t:.0f}s")

    # 4. external FASDD smoke-positive (exploratory)
    rc_ext = None
    if nf:
        ext_y = yaml.safe_load(open(f"{REPO}/eval/datasets_external.yaml"))
        e = dict(ext_y)
        e["datasets"] = {"fasdd_smoke_positive": ext_y["datasets"]["fasdd_smoke_positive"]}
        e["models"] = cfg["models"]
        e["cells"] = {"models": list(models), "datasets": ["fasdd_smoke_positive"]}
        yaml.safe_dump(e, open(f"{OUT}/eval_external.yaml", "w"), sort_keys=False)
        t = time.time()
        r = sh(f"cd {REPO} && {sys.executable} -m eval.run_matrix --config {OUT}/eval_external.yaml --out {OUT}/eval_external "
               f"--var EXTERNAL_ROOT={LOCAL}/ext --var BACKUPS=/nonexistent > {OUT}/eval_external.log 2>&1")
        rc_ext = r.returncode
        log(f"external eval rc {rc_ext} in {time.time() - t:.0f}s")

    # 5. export: results bundle (with attempt-2 training records) + the new checkpoints
    sys.path.insert(0, f"{REPO}/eval/runpod")
    import results_server as RS
    files = [p for p in glob.glob(f"{OUT}/**", recursive=True) if os.path.isfile(p) and "/export/" not in p and not p.endswith(".pt")]
    files += [p for p in glob.glob(f"{RUN}/train/*/results.csv") + glob.glob(f"{RUN}/train/*/args.yaml") +
              glob.glob(f"{RUN}/train/*/train_config.json") + [f"{RUN}/plan.json", f"{RUN}/environment.json", f"{RUN}/models_evaluated.json"]
              if os.path.isfile(p)]
    rel = [os.path.relpath(p, RUN) for p in files]
    sh(f"cd {RUN} && tar czf {EXP}/results_bundle.tgz " + " ".join(f"'{p}'" for p in rel))
    names = ["results_bundle.tgz"]
    for name, m in models.items():
        if os.path.basename(m["checkpoint_on_volume"]) == f"{name}.pt" and RS.V2_CKPT_RE.match(f"{name}.pt"):
            shutil.copy(m["checkpoint"], f"{EXP}/{name}.pt")
            names.append(f"{name}.pt")
    done = {"job_rc": 0 if rc_int == 0 else 1, "eval_internal_rc": rc_int, "eval_external_rc": rc_ext, "n_models": len(models),
            "elapsed_s": int(time.time() - T0), "out": OUT}
    json.dump(done, open(f"{EXP}/job_summary.json", "w"), indent=1)
    names.append("job_summary.json")
    man = RS.write_manifest(EXP, names)
    log("EXPORT_MANIFEST", {k: v["bytes"] for k, v in man.items()})
    log("JOB_RESULT", json.dumps(done))
    if tok:
        wait = int(os.environ.get("SERVE_SECONDS", "7200"))
        log(f"RESULTS READY: waiting up to {wait}s for the fetcher (POST /ack)")
        t = time.time()
        while time.time() - t < wait and sh("pgrep -f results_server.py").returncode == 0:
            time.sleep(5)
    sys.exit(done["job_rc"])


if __name__ == "__main__":
    main()
