
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import ast
import csv
import fcntl
import hashlib
import json
import os
import shutil
import struct
import subprocess
import time

H = Path("${HOME}")

A = H / "FER_2026_ANALYSIS"

D = A / "day6_pairwise_risk_transfer"

W = A / "PAPER_A_DERIVED_WORKSPACE/FIVE_SEED_EXTENSION_V1"

OUT = W / "QCV_FIVE_SEED_EXTENSION_V1"

HISTORICAL_BANK = D / "results/stage2_target_qcv"

HISTORICAL_MANIFEST = D / "stage1_config_manifest.json"

ORIGINAL_LAUNCHER = D / "scripts/run_stage2_target_cell.sh"

DERIVED_LAUNCHER = OUT / "run_stage2_target_cell_extension_v1.sh"

COMPAT = W / "evaluator_compat_v1.py"

PROV = A / "day3_generalization/provenance/step4a_final_v1"

OLD_CONTRACT = PROV / "STEP4A_SOURCE_CHECKPOINT_CONTRACT_V1.csv"

NEW_CONTRACT = W / "PRIMARY_CHECKPOINT_CONTRACT_V1.csv"

TARGET_CONTRACT = PROV / "STEP4A_TARGET_MANIFEST_CONTRACT_V1.csv"

NEW_CONTRACT_SHA = (
    "571061b1cd1af2b915ac45b5787934091a4383377c363d487bc89720335d1cd9"
)

COMPAT_SHA = (
    "73ee0f81303fc9b9716622d3164363842ddd59f4c355f557bce4f9fcd3a05006"
)

CONFIGS = {
    "POSTERPP_AffectNet": ("POSTER++", "AffectNet-7"),
    "POSTERPP_RAF": ("POSTER++", "RAF-DB"),
    "FERMam_AffectNet": ("FERMam", "AffectNet-7"),
    "FERMam_RAF": ("FERMam", "RAF-DB"),
    "D3FER_AffectNet": ("D3FER", "AffectNet-7"),
}

TARGETS = {
    "affectnet7": ("AffectNet-7", 3493),
    "rafdb": ("RAF-DB", 3068),
    "fer2013": ("FER2013", 3589),
    "expw": ("ExpW-v2", 9091),
}

TARGET_HASHES = {'AffectNet-7': 'b6df81f59d2e163ef378fc2a922d7725874068b7d78282223ce0b1e3408ce75b', 'RAF-DB': '6ea6a515b7b055ce641c14f8533137e40b3eb799d21f97e2beffd716ee0f0b72', 'FER2013': '5a376ee63bf4778a6fa48c0a298e33cc34d238e10ec76a85896c76d9a58cc523', 'ExpW-v2': '84ea69b61776454fbb7466bed9caae3313f71ae52c6c22dfb036d9bccc890f97'}

DET = [
    "gaussian_blur_s2",
    "brightness_s2",
    "jpeg_s2",
]

STOCH = [
    "gaussian_noise_s2",
    "random_occlusion_s2",
]


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def csv_schema(path):
    with Path(path).open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        count = sum(1 for _ in reader)

    return header, count


def npy_header(path):
    # Read the NumPy header without importing NumPy.
    with Path(path).open("rb") as f:

        if f.read(6) != b"\x93NUMPY":
            raise RuntimeError(f"Invalid NumPy file: {path}")

        major, minor = f.read(2)

        if major == 1:
            n = struct.unpack("<H", f.read(2))[0]
        elif major in (2, 3):
            n = struct.unpack("<I", f.read(4))[0]
        else:
            raise RuntimeError(f"Unsupported NPY version: {major}")

        encoding = "utf-8" if major == 3 else "latin1"

        header = ast.literal_eval(
            f.read(n).decode(encoding).strip()
        )

    return header


def make_launcher():
    original = ORIGINAL_LAUNCHER.read_text()
    modified = original

    replacements = [
        (
            'MANIFEST="$ROOT/stage1_config_manifest.json"',
            'MANIFEST="${QCV_EXT_MANIFEST:?Missing manifest}"',
        ),
        (
            'OUTPUT_ROOT="$ROOT/results/stage2_target_qcv"',
            'OUTPUT_ROOT="${QCV_EXT_OUTPUT_ROOT:?Missing output root}"',
        ),
        (
            'LOG_ROOT="$ROOT/logs/stage2_target_qcv"',
            'LOG_ROOT="${QCV_EXT_LOG_ROOT:?Missing log root}"',
        ),
    ]

    for old, new in replacements:

        if modified.count(old) != 1:
            raise RuntimeError(
                f"Historical launcher mismatch: {old}"
            )

        modified = modified.replace(old, new, 1)

    anchor = 'EXTRACTOR_PATH="$EXTRACTOR_ROOT/$EXTRACTOR"'

    addition = '''
EXTRACTOR_PY=(python -B)

if [[ "$MODEL_DIR" == "D3FER" ]]; then
    EXTRACTOR_PY+=("${QCV_EXT_COMPAT:?Missing compatibility wrapper}")
fi
'''

    if modified.count(anchor) != 1:
        raise RuntimeError("Extractor path anchor mismatch")

    modified = modified.replace(
        anchor,
        anchor + "\n" + addition,
        1,
    )

    old_invocation = "python -B " + chr(92)

    new_invocation = '"${EXTRACTOR_PY[@]}" ' + chr(92)

    if modified.count(old_invocation) != 2:
        raise RuntimeError("Expected exactly two extractor calls")

    modified = modified.replace(
        old_invocation,
        new_invocation,
    )

    if DERIVED_LAUNCHER.exists():

        if DERIVED_LAUNCHER.read_text() != modified:
            raise RuntimeError("Existing derived launcher changed")

    else:

        with DERIVED_LAUNCHER.open("x") as f:
            f.write(modified)

    subprocess.run(
        ["bash", "-n", str(DERIVED_LAUNCHER)],
        check=True,
    )


def preflight():

    if sha(NEW_CONTRACT) != NEW_CONTRACT_SHA:
        raise RuntimeError("New checkpoint contract changed")

    if sha(COMPAT) != COMPAT_SHA:
        raise RuntimeError("Compatibility wrapper changed")

    historical = load_json(HISTORICAL_MANIFEST)["configurations"]

    primary = {
        name
        for name, cfg in historical.items()
        if cfg["primary"]
    }

    if primary != set(CONFIGS):
        raise RuntimeError("Primary configuration population changed")

    old = read_csv(OLD_CONTRACT)
    new = read_csv(NEW_CONTRACT)

    if len(old) != 18 or len(new) != 16:
        raise RuntimeError("Checkpoint contract population mismatch")

    lookup = {}

    for r in old + new:

        key = (
            r["model"],
            r["source_domain"],
            int(r["seed"]),
        )

        if key in lookup:
            raise RuntimeError(f"Duplicate checkpoint: {key}")

        lookup[key] = r

    target_rows = read_csv(TARGET_CONTRACT)

    if len(target_rows) != 4:
        raise RuntimeError("Expected four target manifests")

    for row in target_rows:

        domain = row["target_domain"]

        if row["manifest_sha256"] != TARGET_HASHES[domain]:
            raise RuntimeError("Target contract mismatch")

        if sha(row["manifest"]) != TARGET_HASHES[domain]:
            raise RuntimeError("Target manifest changed")

    tasks = []

    for config, (model, source_domain) in CONFIGS.items():

        cfg = historical[config]

        r42 = lookup[(model, source_domain, 42)]

        if Path(cfg["checkpoint"]).resolve() != Path(
            r42["checkpoint"]
        ).resolve():

            raise RuntimeError(
                f"Historical seed42 checkpoint mismatch: {config}"
            )

        if sha(r42["checkpoint"]) != r42["checkpoint_sha256"]:
            raise RuntimeError("Historical checkpoint changed")

        extractor = (
            D / "scripts/stage2_target_extractors"
            / cfg["extractor"]
        )

        for seed in (43, 44, 45, 46):

            r = lookup[(model, source_domain, seed)]

            if sha(r["checkpoint"]) != r["checkpoint_sha256"]:
                raise RuntimeError(
                    f"Checkpoint changed: {config}, seed {seed}"
                )

            for target, (target_domain, n) in TARGETS.items():

                if target_domain == source_domain:
                    continue

                tasks.append({
                    "config": config,
                    "model": model,
                    "seed": seed,
                    "source": cfg["train_domain"],
                    "target": target,
                    "expected_n": n,
                    "checkpoint": r["checkpoint"],
                    "checkpoint_sha256": r["checkpoint_sha256"],
                    "target_manifest_sha256":
                        TARGET_HASHES[target_domain],
                    "extractor_sha256": sha(extractor),
                    "historical_checkpoint": r42["checkpoint"],
                })

    if len(tasks) != 60:
        raise RuntimeError("Expected exactly 60 additional cells")

    print("PREFLIGHT PASSED: 60 cells", flush=True)

    return historical, tasks


def condition_paths(root, cfg, task):

    base = (
        Path(cfg["model_dir"])
        / f"train_{task['source']}"
        / f"eval_{task['target']}"
    )

    paths = [
        root / "deterministic" / base / family
        for family in DET
    ]

    for draw in range(16):

        paths.extend([
            root / f"draw_{draw:02d}" / base / family
            for family in STOCH
        ])

    return paths


def verify_cell(root, cfg, task):

    paths = condition_paths(root, cfg, task)

    refs = condition_paths(
        HISTORICAL_BANK, cfg, task
    )

    artifacts = []

    for p, ref in zip(paths, refs):

        for name in (
            "logits.npy",
            "sample_metrics.csv",
            "run_metadata.json",
        ):

            if not (p / name).is_file():
                raise RuntimeError(
                    f"Missing condition artifact: {p / name}"
                )

            if not (ref / name).is_file():
                raise RuntimeError(
                    f"Missing historical reference: {ref / name}"
                )

        md = load_json(p / "run_metadata.json")

        old_md = load_json(ref / "run_metadata.json")

        if Path(md["checkpoint"]).resolve() != Path(
            task["checkpoint"]
        ).resolve():

            raise RuntimeError(f"Checkpoint mismatch: {p}")

        if Path(old_md["checkpoint"]).resolve() != Path(
            task["historical_checkpoint"]
        ).resolve():

            raise RuntimeError(
                f"Historical checkpoint mismatch: {ref}"
            )

        for key, value in (
            ("train_domain", task["source"]),
            ("eval_domain", task["target"]),
        ):

            if md.get(key) != value:
                raise RuntimeError(f"Metadata mismatch: {p} {key}")

            if old_md.get(key) != value:
                raise RuntimeError(f"Reference mismatch: {ref} {key}")

        header, n = csv_schema(p / "sample_metrics.csv")

        old_header, old_n = csv_schema(
            ref / "sample_metrics.csv"
        )

        if n != task["expected_n"] or old_n != n:
            raise RuntimeError(f"Sample count mismatch: {p}")

        if header != old_header:
            raise RuntimeError(f"CSV schema mismatch: {p}")

        current_array = npy_header(p / "logits.npy")

        historical_array = npy_header(ref / "logits.npy")

        if current_array != historical_array:
            raise RuntimeError(f"Logit array schema mismatch: {p}")

        for name in (
            "logits.npy",
            "sample_metrics.csv",
            "run_metadata.json",
        ):

            artifact = p / name

            artifacts.append({
                "path": str(artifact),
                "sha256": sha(artifact),
                "size_bytes": artifact.stat().st_size,
            })

    if len(artifacts) != 105:
        raise RuntimeError("Expected 35 conditions × 3 artifacts")

    return artifacts


def cell_dir(task):

    return OUT / (
        f"seed{task['seed']}"
    ) / (
        f"{task['config']}__{task['target']}"
    )


def completed(task):

    for marker in sorted(
        cell_dir(task).glob("attempt_*/CELL_COMPLETE.json")
    ):

        record = load_json(marker)

        if record["task"] != task:
            raise RuntimeError("Completed cell contract changed")

        if record["launcher_sha256"] != sha(DERIVED_LAUNCHER):
            raise RuntimeError("Completed cell launcher changed")

        for a in record["artifacts"]:

            if sha(a["path"]) != a["sha256"]:
                raise RuntimeError(
                    f"Completed artifact changed: {a['path']}"
                )

        return record

    return None


def run_cell(task, historical, gpu):

    previous = completed(task)

    if previous is not None:

        print(
            "SKIP VERIFIED:",
            task["seed"], task["config"], task["target"],
            flush=True,
        )

        return previous

    if shutil.disk_usage(W).free < 10 * 1024**3:
        raise RuntimeError("Less than 10 GiB free; stopping safely")

    cell = cell_dir(task)

    cell.mkdir(parents=True, exist_ok=True)

    attempt_number = 1

    while (cell / f"attempt_{attempt_number:02d}").exists():
        attempt_number += 1

    attempt = cell / f"attempt_{attempt_number:02d}"

    attempt.mkdir()

    cfg = dict(historical[task["config"]])

    # Do not attribute seed42 source metadata to the new checkpoint.
    cfg.pop("source_metadata", None)

    cfg["checkpoint"] = task["checkpoint"]

    cfg["provenance"] = (
        f"paperA_frozen_checkpoint_seed{task['seed']}"
        f"_sha256_{task['checkpoint_sha256']}"
    )

    manifest = attempt / "configuration_manifest.json"

    write_json(manifest, {
        "stage": "Paper A five-seed qCV extension",
        "configurations": {
            task["config"]: cfg
        },
    })

    root = attempt / "interventions"

    logs = attempt / "condition_logs"

    env = os.environ.copy()

    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTHONUNBUFFERED": "1",
        "MPLBACKEND": "Agg",
        "QCV_EXT_MANIFEST": str(manifest),
        "QCV_EXT_OUTPUT_ROOT": str(root),
        "QCV_EXT_LOG_ROOT": str(logs),
        "QCV_EXT_COMPAT": str(COMPAT),
    })

    for key in (
        "FER_STAGE1_DRAW_INDEX",
        "FER_STAGE2_FAMILY_MODE",
        "FER_STAGE2_EVAL_DOMAIN",
    ):
        env.pop(key, None)

    cmd = [
        "bash",
        str(DERIVED_LAUNCHER),
        task["config"],
        task["target"],
    ]

    write_json(attempt / "execution_plan.json", {
        "task": task,
        "gpu": gpu,
        "command": cmd,
        "launcher_sha256": sha(DERIVED_LAUNCHER),
        "historical_launcher_sha256": sha(ORIGINAL_LAUNCHER),
        "configuration_manifest_sha256": sha(manifest),
        "common_extractor_sha256": sha(
            D / "scripts/stage2_target_extractors/intervention_common.py"
        ),
    })

    print(
        f"START GPU{gpu}:",
        task["seed"], task["config"], task["target"],
        flush=True,
    )

    start = time.monotonic()

    try:

        with (attempt / "execution.log").open("x") as log:

            proc = subprocess.run(
                cmd,
                cwd=str(D),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

        if proc.returncode != 0:
            raise RuntimeError(
                f"Historical launcher exit code: {proc.returncode}"
            )

        artifacts = verify_cell(root, cfg, task)

        record = {
            "status": "CONDITION_ARTIFACTS_VERIFIED",
            "task": task,
            "gpu": gpu,
            "launcher_sha256": sha(DERIVED_LAUNCHER),
            "condition_count": 35,
            "elapsed_seconds": time.monotonic() - start,
            "retained_artifact_bytes": sum(
                a["size_bytes"] for a in artifacts
            ),
            "artifacts": artifacts,
        }

        write_json(
            attempt / "CELL_COMPLETE.json",
            record,
        )

        print(
            f"CELL COMPLETE GPU{gpu}:",
            task["seed"],
            task["config"],
            task["target"],
            f"{record['elapsed_seconds'] / 60:.2f} minutes",
            f"{record['retained_artifact_bytes'] / 1024**2:.2f} MiB",
            flush=True,
        )

        return record

    except Exception as exc:

        write_json(
            attempt / "CELL_FAILED.json",
            {
                "task": task,
                "gpu": gpu,
                "error": str(exc),
                "elapsed_seconds": time.monotonic() - start,
            },
        )

        print(
            "FAILED:",
            task["seed"], task["config"], task["target"],
            str(exc),
            flush=True,
        )

        raise


def require_idle_gpu(gpu):

    result = subprocess.run(
        [
            "nvidia-smi", "-i", str(gpu),
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    if result.stdout.strip():
        raise RuntimeError(f"GPU {gpu} is occupied")


def run_lane(tasks, historical, gpu):

    results = []

    for i, task in enumerate(tasks, 1):

        print(
            f"GPU{gpu} CELL {i}/{len(tasks)}",
            flush=True,
        )

        results.append(
            run_cell(task, historical, gpu)
        )

    return results


def main():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--all", action="store_true")

    args = parser.parse_args()

    make_launcher()

    historical, tasks = preflight()

    pilot = next(
        t for t in tasks
        if t["config"] == "POSTERPP_AffectNet"
        and t["seed"] == 43
        and t["target"] == "rafdb"
    )

    if args.pilot:

        require_idle_gpu(0)

        run_cell(pilot, historical, 0)

        print("PRODUCTION_PILOT_COMPLETE", flush=True)

        return

    if completed(pilot) is None:
        raise RuntimeError(
            "Run and verify the required production pilot first"
        )

    require_idle_gpu(0)
    require_idle_gpu(1)

    lane0 = [
        t for t in tasks
        if t["seed"] in (43, 45)
    ]

    lane1 = [
        t for t in tasks
        if t["seed"] in (44, 46)
    ]

    assert len(lane0) == 30
    assert len(lane1) == 30

    with ThreadPoolExecutor(max_workers=2) as executor:

        future0 = executor.submit(
            run_lane, lane0, historical, 0
        )

        future1 = executor.submit(
            run_lane, lane1, historical, 1
        )

        results = future0.result() + future1.result()

    if len(results) != 60:
        raise RuntimeError("Expected 60 completed cells")

    if sum(r["condition_count"] for r in results) != 2100:
        raise RuntimeError("Condition population incomplete")

    summary = {
        "status": "ALL60_CONDITION_BANKS_VERIFIED",
        "total_cells": 60,
        "total_conditions": 2100,
        "seeds": [43, 44, 45, 46],
        "results": results,
    }

    marker = OUT / "ALL60_EXTRACTION_SUMMARY_V1.json"

    if not marker.exists():
        write_json(marker, summary)
    else:
        if load_json(marker) != summary:
            raise RuntimeError("Existing completion summary differs")

    print("ALL60_CONDITION_BANKS_VERIFIED", flush=True)
    print("Summary:", marker, flush=True)


if __name__ == "__main__":

    OUT.mkdir(parents=True, exist_ok=True)

    with (OUT / ".master.lock").open("a") as lock:

        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        main()
