
from pathlib import Path
from itertools import combinations
import hashlib
import json
import time

import numpy as np
import pandas as pd

from scipy import sparse
from scipy.stats import spearmanr, pearsonr


# ============================================================
# Configuration: fixed before cross-seed results are inspected
# ============================================================

W = Path(
    "${HOME}/FER_2026_ANALYSIS/"
    "PAPER_A_DERIVED_WORKSPACE/"
    "FIVE_SEED_EXTENSION_V1"
)

INPUT = W / "QCV_FIVE_SEED_ASSEMBLED_V1"

MANIFEST = (
    INPUT / "ALL75_QCV_ASSEMBLY_SUMMARY_V1.json"
)

OUT = W / "QCV_CROSS_SEED_STATISTICS_V1"

SEEDS = (42, 43, 44, 45, 46)

SEED_PAIRS = list(combinations(SEEDS, 2))

N_BOOTSTRAP = 1000

BOOTSTRAP_SEED = 20261206

BOOTSTRAP_BATCH = 25

CI_LEVEL = 0.95


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def sha(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


def write_json(path, value):

    with Path(path).open("x") as f:

        json.dump(
            value,
            f,
            indent=2,
            allow_nan=False,
        )

        f.write("\n")


# ============================================================
# Validate the completed input population.
# ============================================================

def preflight():

    manifest = read_json(MANIFEST)

    require(
        manifest["status"]
        == "ALL75_QCV_MATRICES_VERIFIED",
        "qCV assembly not verified",
    )

    require(
        manifest["cells"] == 75
        and manifest["historical_exact_cells"] == 15
        and manifest["new_cells"] == 60,
        "Unexpected assembly population",
    )

    require(
        manifest["images"] == 397950
        and manifest["planned_pair_records"] == 8356950,
        "Unexpected observation count",
    )

    require(
        manifest["clean_ties"] == 0
        and manifest["finite_qcv_records"] == 8356950,
        "Unexpected undefined qCV population",
    )

    require(
        sha(INPUT / "QCV75_CELL_SUMMARY_V1.csv")
        == manifest["cell_summary_sha256"],
        "Cell summary hash changed",
    )

    groups = {}

    for record in manifest["results"]:

        key = (
            record["config"],
            record["target"],
        )

        seed = int(record["seed"])

        group = groups.setdefault(key, {})

        require(
            seed not in group,
            f"Duplicate seed record: {key}/{seed}",
        )

        group[seed] = record

        for path_key, hash_key in (
            ("npz", "npz_sha256"),
            ("identity", "identity_sha256"),
        ):

            path = Path(record[path_key])

            require(
                path.is_file(),
                f"Missing artifact: {path}",
            )

            require(
                sha(path) == record[hash_key],
                f"Artifact hash changed: {path}",
            )

    require(
        len(groups) == 15,
        "Expected exactly 15 configuration-target cells",
    )

    for key, group in groups.items():

        require(
            set(group) == set(SEEDS),
            f"Incomplete seed population: {key}",
        )

    print(
        "PREFLIGHT PASSED: 75 matrices, 15 cells",
        flush=True,
    )

    return groups


def load_group(records):

    matrices = {}

    reference_identity = None

    for seed in SEEDS:

        record = records[seed]

        identity = pd.read_csv(
            record["identity"],
            dtype={
                "image_id": str,
                "path": str,
            },
        )

        n = int(record["images"])

        require(
            len(identity) == n,
            "Identity length mismatch",
        )

        require(
            identity["image_index"].tolist()
            == list(range(n)),
            "Invalid image-index sequence",
        )

        require(
            identity["image_id"].is_unique
            and identity["path"].is_unique,
            "Duplicate image identity",
        )

        if reference_identity is None:

            reference_identity = identity

        else:

            require(
                reference_identity.equals(identity),
                "Cross-seed image alignment failure",
            )

        with np.load(
            record["npz"],
            allow_pickle=False,
        ) as data:

            q = data["qcv"]

            require(
                q.shape == (n, 21),
                "Invalid qCV shape",
            )

            require(
                q.dtype == np.float32,
                "Invalid qCV dtype",
            )

            require(
                np.isfinite(q).all(),
                "Unexpected nonfinite qCV",
            )

            require(
                (q >= 0.0).all()
                and (q <= 1.0).all(),
                "Invalid qCV range",
            )

            matrices[seed] = q.astype(
                np.float64
            )

    return matrices, reference_identity


# ============================================================
# Exact weighted Spearman from joint frequency tables.
#
# Midranks are recomputed in every bootstrap replicate.
# No rounding or quantization of the qCV values.
# ============================================================

def correlation_from_joint(
    joint, non_ceiling_mask=None
):

    joint = np.asarray(
        joint, dtype=np.float64
    )

    if non_ceiling_mask is not None:

        joint = joint * non_ceiling_mask

    count = joint.sum(
        axis=(1, 2)
    )

    row_counts = joint.sum(axis=2)

    col_counts = joint.sum(axis=1)

    rank_x = (
        np.cumsum(row_counts, axis=1)
        - 0.5 * row_counts
    )

    rank_y = (
        np.cumsum(col_counts, axis=1)
        - 0.5 * col_counts
    )

    rank_x -= count[:, None] / 2.0

    rank_y -= count[:, None] / 2.0

    covariance = np.einsum(
        "bij,bi,bj->b",
        joint,
        rank_x,
        rank_y,
        optimize=True,
    )

    var_x = (
        row_counts * rank_x**2
    ).sum(axis=1)

    var_y = (
        col_counts * rank_y**2
    ).sum(axis=1)

    denominator = np.sqrt(
        var_x * var_y
    )

    result = np.full(
        len(count), np.nan,
        dtype=np.float64,
    )

    valid = (
        (count > 1)
        & (denominator > 0)
    )

    result[valid] = (
        covariance[valid]
        / denominator[valid]
    )

    return result


def prepare_comparison(x, y):

    n = x.shape[0]

    ux, ix = np.unique(
        x.ravel(),
        return_inverse=True,
    )

    uy, iy = np.unique(
        y.ravel(),
        return_inverse=True,
    )

    kx = len(ux)
    ky = len(uy)

    joint_index = ix * ky + iy

    image_index = np.repeat(
        np.arange(n), 21
    )

    counts = sparse.csr_matrix(
        (
            np.ones(
                n * 21,
                dtype=np.float64,
            ),
            (joint_index, image_index),
        ),
        shape=(kx * ky, n),
    )

    ceiling_x = np.isclose(
        ux, 1.0,
        rtol=0.0,
        atol=1e-8,
    )

    ceiling_y = np.isclose(
        uy, 1.0,
        rtol=0.0,
        atol=1e-8,
    )

    non_ceiling_mask = ~(
        ceiling_x[:, None]
        & ceiling_y[None, :]
    )

    point_joint = np.asarray(
        counts.sum(axis=1)
    ).reshape(1, kx, ky)

    rho = correlation_from_joint(
        point_joint
    )[0]

    rho_nc = correlation_from_joint(
        point_joint,
        non_ceiling_mask,
    )[0]

    # Independent implementation verification against SciPy.
    scipy_rho = float(
        spearmanr(
            x.ravel(), y.ravel()
        ).statistic
    )

    ceiling_a = np.isclose(
        x, 1.0,
        rtol=0.0,
        atol=1e-8,
    )

    ceiling_b = np.isclose(
        y, 1.0,
        rtol=0.0,
        atol=1e-8,
    )

    joint_ceiling = (
        ceiling_a & ceiling_b
    )

    non_ceiling = ~joint_ceiling

    scipy_rho_nc = float(
        spearmanr(
            x[non_ceiling],
            y[non_ceiling],
        ).statistic
    )

    require(
        np.isfinite(rho)
        and np.isfinite(rho_nc),
        "Undefined primary correlation",
    )

    require(
        abs(rho - scipy_rho) < 1e-10,
        "Weighted Spearman validation failed",
    )

    require(
        abs(rho_nc - scipy_rho_nc) < 1e-10,
        "Non-ceiling Spearman validation failed",
    )

    delta = x - y

    per_image_mad = np.abs(
        delta
    ).mean(axis=1)

    point = {
        "records": int(x.size),
        "non_ceiling_records":
            int(non_ceiling.sum()),
        "spearman": float(rho),
        "spearman_non_ceiling":
            float(rho_nc),
        "pearson": float(
            pearsonr(
                x.ravel(), y.ravel()
            ).statistic
        ),
        "mad": float(
            np.abs(delta).mean()
        ),
        "rmse": float(
            np.sqrt(
                np.mean(delta**2)
            )
        ),
        "mean_seed_a": float(x.mean()),
        "mean_seed_b": float(y.mean()),
        "mean_difference": float(delta.mean()),
        "joint_ceiling_fraction": float(
            joint_ceiling.mean()
        ),
        "ceiling_disagreement_fraction": float(
            np.logical_xor(
                ceiling_a, ceiling_b
            ).mean()
        ),
        "unique_qcv_seed_a": int(kx),
        "unique_qcv_seed_b": int(ky),
    }

    return {
        "counts": counts,
        "kx": kx,
        "ky": ky,
        "non_ceiling_mask":
            non_ceiling_mask,
        "per_image_mad":
            per_image_mad,
        "point": point,
    }


# ============================================================
# Cluster bootstrap.
#
# Each image's 21 class-pair records remain together.
# Shared image weights across all ten seed comparisons.
# ============================================================

def bootstrap_group(prepared, n, rng):

    boot_all = np.empty(
        (N_BOOTSTRAP, 10),
        dtype=np.float64,
    )

    boot_nc = np.empty_like(
        boot_all
    )

    boot_mad = np.empty_like(
        boot_all
    )

    probabilities = np.full(
        n, 1.0 / n
    )

    for start in range(
        0, N_BOOTSTRAP, BOOTSTRAP_BATCH
    ):

        stop = min(
            start + BOOTSTRAP_BATCH,
            N_BOOTSTRAP,
        )

        batch = stop - start

        weights = rng.multinomial(
            n,
            probabilities,
            size=batch,
        ).T.astype(np.float64)

        for j, item in enumerate(prepared):

            joint = (
                item["counts"] @ weights
            ).T.reshape(
                batch,
                item["kx"],
                item["ky"],
            )

            boot_all[start:stop, j] = (
                correlation_from_joint(
                    joint
                )
            )

            boot_nc[start:stop, j] = (
                correlation_from_joint(
                    joint,
                    item["non_ceiling_mask"],
                )
            )

            boot_mad[start:stop, j] = (
                item["per_image_mad"] @ weights
            ) / n

    require(
        np.isfinite(boot_all).all(),
        "Nonfinite primary bootstrap result",
    )

    require(
        np.isfinite(boot_nc).all(),
        "Nonfinite non-ceiling bootstrap result",
    )

    require(
        np.isfinite(boot_mad).all(),
        "Nonfinite MAD bootstrap result",
    )

    return boot_all, boot_nc, boot_mad


def percentile_interval(values):

    alpha = (1.0 - CI_LEVEL) / 2.0

    lo, hi = np.quantile(
        values,
        [alpha, 1.0 - alpha],
    )

    return float(lo), float(hi)


def add_ci(record, name, values):

    lo, hi = percentile_interval(
        values
    )

    record[f"{name}_ci_low"] = lo

    record[f"{name}_ci_high"] = hi


# ============================================================
# Main analysis.
# ============================================================

def main():

    require(
        not OUT.exists(),
        f"Output already exists: {OUT}",
    )

    groups = preflight()

    OUT.mkdir(exist_ok=False)

    protocol = {
        "status": "ANALYSIS_PROTOCOL_FIXED",
        "primary_metric": "spearman",
        "non_ceiling_rule":
            "at least one qCV below one",
        "ceiling_atol": 1e-8,
        "ceiling_rtol": 0.0,
        "seeds": list(SEEDS),
        "seed_pairs": [
            list(p) for p in SEED_PAIRS
        ],
        "bootstrap_replicates": N_BOOTSTRAP,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_cluster": "image_path",
        "shared_weights_within_cell": True,
        "rank_recalculated_per_replicate": True,
        "confidence_level": CI_LEVEL,
        "interval_method": "percentile",
        "target_labels_used": False,
        "input_manifest_sha256": sha(MANIFEST),
        "script_sha256": sha(Path(__file__)),
    }

    write_json(
        OUT / "ANALYSIS_PROTOCOL_V1.json",
        protocol,
    )

    pair_rows = []

    cell_rows = []

    seed_rows = []

    bootstrap_arrays = {}

    group_rngs = np.random.SeedSequence(
        BOOTSTRAP_SEED
    ).spawn(len(groups))

    for group_index, key in enumerate(
        sorted(groups)
    ):

        config, target = key

        start = time.monotonic()

        print(
            f"\nCELL {group_index+1}/15: "
            f"{config}->{target}",
            flush=True,
        )

        matrices, identity = load_group(
            groups[key]
        )

        n = len(identity)

        prepared = []

        current_pairs = []

        for seed_a, seed_b in SEED_PAIRS:

            item = prepare_comparison(
                matrices[seed_a],
                matrices[seed_b],
            )

            prepared.append(item)

            row = {
                "config": config,
                "target": target,
                "images": n,
                "seed_a": seed_a,
                "seed_b": seed_b,
                **item["point"],
            }

            current_pairs.append(row)

        rng = np.random.default_rng(
            group_rngs[group_index]
        )

        ba, bn, bm = bootstrap_group(
            prepared, n, rng
        )

        for j, row in enumerate(
            current_pairs
        ):

            add_ci(
                row, "spearman", ba[:, j]
            )

            add_ci(
                row,
                "spearman_non_ceiling",
                bn[:, j],
            )

            add_ci(
                row, "mad", bm[:, j]
            )

            pair_rows.append(row)

        frame = pd.DataFrame(
            current_pairs
        )

        stacked = np.stack([
            matrices[s] for s in SEEDS
        ])

        seed_means = stacked.mean(
            axis=(1, 2)
        )

        record_sd = stacked.std(
            axis=0, ddof=1
        )

        for j, seed in enumerate(SEEDS):

            seed_rows.append({
                "config": config,
                "target": target,
                "seed": seed,
                "images": n,
                "mean_qcv": float(
                    seed_means[j]
                ),
                "ceiling_fraction": float(
                    np.isclose(
                        stacked[j],
                        1.0,
                        rtol=0.0,
                        atol=1e-8,
                    ).mean()
                ),
            })

        cell = {
            "config": config,
            "target": target,
            "images": n,
            "seed_pairs": 10,
            "qcv_seed_mean": float(
                seed_means.mean()
            ),
            "qcv_seed_sd": float(
                seed_means.std(ddof=1)
            ),
            "qcv_seed_min": float(
                seed_means.min()
            ),
            "qcv_seed_max": float(
                seed_means.max()
            ),
            "mean_record_seed_sd": float(
                record_sd.mean()
            ),
            "median_record_seed_sd": float(
                np.median(record_sd)
            ),
            "p90_record_seed_sd": float(
                np.quantile(record_sd, 0.90)
            ),
        }

        for metric in (
            "spearman",
            "spearman_non_ceiling",
            "pearson",
            "mad",
            "rmse",
            "joint_ceiling_fraction",
            "ceiling_disagreement_fraction",
        ):

            values = frame[
                metric
            ].to_numpy()

            cell[f"{metric}_mean"] = float(
                values.mean()
            )

            cell[f"{metric}_sd"] = float(
                values.std(ddof=1)
            )

            cell[f"{metric}_min"] = float(
                values.min()
            )

            cell[f"{metric}_max"] = float(
                values.max()
            )

        add_ci(
            cell,
            "spearman_mean",
            ba.mean(axis=1),
        )

        add_ci(
            cell,
            "spearman_non_ceiling_mean",
            bn.mean(axis=1),
        )

        add_ci(
            cell,
            "mad_mean",
            bm.mean(axis=1),
        )

        cell_rows.append(cell)

        prefix = f"{config}__{target}"

        bootstrap_arrays[
            prefix + "__spearman"
        ] = ba

        bootstrap_arrays[
            prefix + "__spearman_non_ceiling"
        ] = bn

        bootstrap_arrays[
            prefix + "__mad"
        ] = bm

        print(
            f"Spearman: "
            f"{cell['spearman_mean']:.6f} "
            f"[{cell['spearman_mean_ci_low']:.6f}, "
            f"{cell['spearman_mean_ci_high']:.6f}]",
            flush=True,
        )

        print(
            f"Non-ceiling Spearman: "
            f"{cell['spearman_non_ceiling_mean']:.6f}",
            flush=True,
        )

        print(
            f"MAD: {cell['mad_mean']:.6f}",
            flush=True,
        )

        print(
            f"Mean record-level seed SD: "
            f"{cell['mean_record_seed_sd']:.6f}",
            flush=True,
        )

        print(
            f"CELL COMPLETE: "
            f"{(time.monotonic()-start)/60:.2f} min",
            flush=True,
        )

    pairs = pd.DataFrame(pair_rows)

    cells = pd.DataFrame(cell_rows)

    seeds = pd.DataFrame(seed_rows)

    require(
        len(pairs) == 150,
        "Incomplete seed-pair population",
    )

    require(
        len(cells) == 15,
        "Incomplete cell population",
    )

    require(
        len(seeds) == 75,
        "Incomplete seed-level population",
    )

    pairs.to_csv(
        OUT / "QCV150_SEED_PAIR_STATISTICS_V1.csv",
        index=False,
    )

    cells.to_csv(
        OUT / "QCV15_CELL_STATISTICS_V1.csv",
        index=False,
    )

    seeds.to_csv(
        OUT / "QCV75_SEED_LEVEL_STATISTICS_V1.csv",
        index=False,
    )

    np.savez_compressed(
        OUT / "BOOTSTRAP_REPLICATES_V1.npz",
        **bootstrap_arrays,
    )

    config_rows = []

    for config, frame in cells.groupby(
        "config"
    ):

        require(
            len(frame) == 3,
            "Unexpected config target count",
        )

        config_rows.append({
            "config": config,
            "targets": 3,
            "spearman_mean":
                float(
                    frame[
                        "spearman_mean"
                    ].mean()
                ),
            "spearman_min_target":
                float(
                    frame[
                        "spearman_mean"
                    ].min()
                ),
            "spearman_non_ceiling_mean":
                float(
                    frame[
                        "spearman_non_ceiling_mean"
                    ].mean()
                ),
            "mad_mean":
                float(
                    frame["mad_mean"].mean()
                ),
            "mean_record_seed_sd":
                float(
                    frame[
                        "mean_record_seed_sd"
                    ].mean()
                ),
        })

    configs = pd.DataFrame(config_rows)

    configs.to_csv(
        OUT / "QCV5_CONFIG_STATISTICS_V1.csv",
        index=False,
    )

    columns = [
        "config",
        "target",
        "qcv_seed_mean",
        "qcv_seed_sd",
        "spearman_mean",
        "spearman_mean_ci_low",
        "spearman_mean_ci_high",
        "spearman_non_ceiling_mean",
        "mad_mean",
        "mean_record_seed_sd",
    ]

    print(
        "\n========== CELL RESULTS ==========",
        flush=True,
    )

    print(
        cells[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        ),
        flush=True,
    )

    print(
        "\n========== CONFIG RESULTS ==========",
        flush=True,
    )

    print(
        configs.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        ),
        flush=True,
    )

    outputs = sorted([
        p for p in OUT.iterdir()
        if p.is_file()
    ])

    summary = {
        "status":
            "ALL150_CROSS_SEED_COMPARISONS_VERIFIED",
        "cells": 15,
        "seed_pair_comparisons": 150,
        "seed_level_cells": 75,
        "bootstrap_replicates_per_cell":
            N_BOOTSTRAP,
        "bootstrap_seed":
            BOOTSTRAP_SEED,
        "equal_cell_mean_spearman":
            float(
                cells["spearman_mean"].mean()
            ),
        "equal_cell_mean_non_ceiling_spearman":
            float(
                cells[
                    "spearman_non_ceiling_mean"
                ].mean()
            ),
        "equal_cell_mean_mad":
            float(
                cells["mad_mean"].mean()
            ),
        "minimum_cell_mean_spearman":
            float(
                cells["spearman_mean"].min()
            ),
        "maximum_cell_mean_spearman":
            float(
                cells["spearman_mean"].max()
            ),
        "artifacts": [
            {
                "path": str(p),
                "sha256": sha(p),
                "size_bytes": p.stat().st_size,
            }
            for p in outputs
        ],
    }

    write_json(
        OUT / "CROSS_SEED_STATISTICAL_SUMMARY_V1.json",
        summary,
    )

    print(
        "\nALL150_CROSS_SEED_COMPARISONS_VERIFIED",
        flush=True,
    )


if __name__ == "__main__":

    main()
