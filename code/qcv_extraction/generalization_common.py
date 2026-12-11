from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageFile

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


ImageFile.LOAD_TRUNCATED_IMAGES = True


CLASS_NAMES = [
    "neutral",
    "happy",
    "sad",
    "surprise",
    "fear",
    "disgust",
    "angry",
]

MANIFESTS = {
    "affectnet7": Path(
        "${HOME}/Datasets/FER_locked/AffectNet/val_7class.csv"
    ),
    "rafdb": Path(
        "${HOME}/Datasets/FER_locked/RAFDB/"
        "protocol_benchmark_v1/test.csv"
    ),
    "fer2013": Path(
        "${HOME}/Datasets/FER_locked/"
        "FER2013_CANONICAL_v1/protocol_v1/test.csv"
    ),
    "expw": Path(
        "${HOME}/Datasets/FER_locked/ExpW/"
        "protocol_benchmark_v2/test.csv"
    ),
}

AFFECTNET_IMAGE_ROOT = Path(
    "${HOME}/Datasets/FER_RAW/"
    "AffectNet_raw/Manually_Annotated_Images"
)

TARGET_ORDER = [
    "affectnet7",
    "rafdb",
    "fer2013",
    "expw",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def make_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def resolve_image_path(row, dataset_name, manifest_path):
    """
    Resolve paths according to the locked FER dataset contracts.

    AffectNet:
        manifest path relative to Manually_Annotated_Images

    RAF-DB:
        manifest `path` relative to
        FER_locked/RAFDB/DATASET

    FER2013:
        manifest `path` relative to
        FER_locked/FER2013_CANONICAL_v1

    ExpW-v2:
        use manifest `current_absolute_path`
    """

    if dataset_name == "affectnet7":
        raw = str(row["path"]).strip()
        p = Path(raw)

        if p.is_absolute() and p.exists():
            return p

        candidate = (
            AFFECTNET_IMAGE_ROOT / p
        )

        if candidate.exists():
            return candidate

        raise FileNotFoundError(
            f"AffectNet image missing: {candidate}"
        )

    if dataset_name == "rafdb":
        root = Path(
            "${HOME}/Datasets/FER_locked/"
            "RAFDB/DATASET"
        )

        raw = str(row["path"]).strip()

        candidate = root / raw

        if candidate.exists():
            return candidate

        raise FileNotFoundError(
            "\nRAF-DB locked image missing.\n"
            f"root={root}\n"
            f"path={raw}\n"
            f"candidate={candidate}"
        )

    if dataset_name == "fer2013":
        root = Path(
            "${HOME}/Datasets/FER_locked/"
            "FER2013_CANONICAL_v1"
        )

        raw = str(row["path"]).strip()
        p = Path(raw)

        if p.is_absolute() and p.exists():
            return p

        candidate = root / p

        if candidate.exists():
            return candidate

        raise FileNotFoundError(
            "\nFER2013 locked image missing.\n"
            f"root={root}\n"
            f"path={raw}\n"
            f"candidate={candidate}"
        )

    if dataset_name == "expw":
        raw = str(
            row["current_absolute_path"]
        ).strip()

        candidate = Path(raw)

        if candidate.exists():
            return candidate

        raise FileNotFoundError(
            "\nExpW-v2 locked image missing.\n"
            f"path={candidate}"
        )

    raise KeyError(
        f"Unknown dataset: {dataset_name}"
    )


class LockedManifestDataset(Dataset):
    def __init__(self, dataset_name):
        self.dataset_name = dataset_name
        self.manifest_path = MANIFESTS[dataset_name]

        if not self.manifest_path.exists():
            raise FileNotFoundError(self.manifest_path)

        self.df = pd.read_csv(self.manifest_path)

        if "label" not in self.df.columns:
            raise RuntimeError(
                f"No unified label column in {self.manifest_path}"
            )

        self.labels = self.df["label"].astype(int).tolist()

        unique = sorted(set(self.labels))

        if unique != list(range(7)):
            raise RuntimeError(
                f"{dataset_name}: unexpected labels {unique}"
            )

        self.paths = [
            resolve_image_path(
                row,
                dataset_name,
                self.manifest_path,
            )
            for _, row in self.df.iterrows()
        ]

        self.transform = make_transform()

        print(
            f"{dataset_name}: "
            f"{len(self.paths)} samples | "
            f"manifest={self.manifest_path}"
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        path = self.paths[index]

        with Image.open(path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)

        return (
            tensor,
            int(self.labels[index]),
            str(path),
        )


def make_loader(dataset_name, batch_size, workers):
    dataset = LockedManifestDataset(dataset_name)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=(workers > 0),
    )

    return dataset, loader


def standard_ece(probabilities, labels, bins=15):
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    correct = (prediction == labels).astype(np.float64)

    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0

    for index in range(bins):
        low = edges[index]
        high = edges[index + 1]

        if index == 0:
            mask = (
                (confidence >= low)
                & (confidence <= high)
            )
        else:
            mask = (
                (confidence > low)
                & (confidence <= high)
            )

        if not mask.any():
            continue

        result += (
            mask.mean()
            * abs(
                correct[mask].mean()
                - confidence[mask].mean()
            )
        )

    return float(result)


def adaptive_ece(probabilities, labels, bins=15):
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    correct = (prediction == labels).astype(np.float64)

    order = np.argsort(confidence)
    groups = np.array_split(order, bins)

    result = 0.0
    n = len(labels)

    for group in groups:
        if len(group) == 0:
            continue

        result += (
            len(group) / n
            * abs(
                correct[group].mean()
                - confidence[group].mean()
            )
        )

    return float(result)


def risk_coverage(probabilities, labels):
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)

    correct = (prediction == labels).astype(np.float64)
    errors = 1.0 - correct

    order = np.argsort(-confidence)

    errors = errors[order]
    confidence_sorted = confidence[order]

    cumulative_errors = np.cumsum(errors)

    k = np.arange(1, len(labels) + 1)

    coverage = k / len(labels)
    risk = cumulative_errors / k
    accuracy = 1.0 - risk

    table = pd.DataFrame({
        "coverage": coverage,
        "risk": risk,
        "accuracy": accuracy,
        "confidence_threshold": confidence_sorted,
    })

    aurc = float(risk.mean())

    return table, aurc


def save_results(
    *,
    output_dir,
    model_name,
    train_domain,
    eval_domain,
    checkpoint,
    provenance,
    probabilities,
    labels,
    paths,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)

    accuracy = accuracy_score(
        labels,
        predictions,
    )

    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro",
        labels=list(range(7)),
        zero_division=0,
    )

    weighted_f1 = f1_score(
        labels,
        predictions,
        average="weighted",
        labels=list(range(7)),
        zero_division=0,
    )

    balanced_accuracy = balanced_accuracy_score(
        labels,
        predictions,
    )

    p = np.clip(
        probabilities,
        1e-12,
        1.0,
    )

    nll = float(
        -np.log(
            p[
                np.arange(len(labels)),
                labels,
            ]
        ).mean()
    )

    one_hot = np.eye(7)[labels]

    brier = float(
        np.mean(
            np.sum(
                (probabilities - one_hot) ** 2,
                axis=1,
            )
        )
    )

    ece = standard_ece(
        probabilities,
        labels,
    )

    aece = adaptive_ece(
        probabilities,
        labels,
    )

    cm = confusion_matrix(
        labels,
        predictions,
        labels=list(range(7)),
    )

    cm_normalized = cm.astype(np.float64)

    denominator = cm_normalized.sum(
        axis=1,
        keepdims=True,
    )

    cm_normalized = np.divide(
        cm_normalized,
        denominator,
        out=np.zeros_like(cm_normalized),
        where=denominator != 0,
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=list(range(7)),
            zero_division=0,
        )
    )

    risk_table, aurc = risk_coverage(
        probabilities,
        labels,
    )

    coverage_metrics = {}

    conf = probabilities.max(axis=1)
    pred = probabilities.argmax(axis=1)
    correct = pred == labels

    order = np.argsort(-conf)

    for coverage in [
        1.0,
        0.9,
        0.8,
        0.7,
        0.6,
        0.5,
    ]:
        n_keep = max(
            1,
            int(np.ceil(
                coverage * len(labels)
            )),
        )

        kept = order[:n_keep]

        coverage_metrics[
            f"accuracy_at_{int(coverage*100)}pct_coverage"
        ] = float(
            correct[kept].mean()
        )

    metrics = {
        "model": model_name,
        "train_domain": train_domain,
        "eval_domain": eval_domain,
        "sample_count": int(len(labels)),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "balanced_accuracy": float(
            balanced_accuracy
        ),
        "nll": nll,
        "brier_score": brier,
        "ece": ece,
        "adaptive_ece": aece,
        "aurc": aurc,
        **coverage_metrics,
    }

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metrics,
            f,
            indent=2,
            sort_keys=True,
        )

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        output_dir / "confusion_matrix_raw.csv"
    )

    pd.DataFrame(
        cm_normalized,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        output_dir
        / "confusion_matrix_normalized.csv"
    )

    per_class = pd.DataFrame({
        "class_id": list(range(7)),
        "class_name": CLASS_NAMES,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    })

    per_class.to_csv(
        output_dir / "per_class_metrics.csv",
        index=False,
    )

    prediction_df = pd.DataFrame({
        "path": paths,
        "target": labels,
        "target_name": [
            CLASS_NAMES[x]
            for x in labels
        ],
        "prediction": predictions,
        "prediction_name": [
            CLASS_NAMES[x]
            for x in predictions
        ],
        "confidence": confidence,
        "correct": (
            predictions == labels
        ).astype(int),
    })

    for class_id, class_name in enumerate(
        CLASS_NAMES
    ):
        prediction_df[
            f"prob_{class_id}_{class_name}"
        ] = probabilities[:, class_id]

    prediction_df.to_csv(
        output_dir / "predictions.csv",
        index=False,
    )

    np.save(
        output_dir / "probabilities.npy",
        probabilities,
    )

    risk_table.to_csv(
        output_dir / "risk_coverage.csv",
        index=False,
    )

    checkpoint = Path(checkpoint)

    metadata = {
        "model": model_name,
        "train_domain": train_domain,
        "eval_domain": eval_domain,
        "checkpoint": str(
            checkpoint.resolve()
        ),
        "checkpoint_sha256": (
            sha256_file(checkpoint)
        ),
        "checkpoint_provenance": provenance,
        "manifest": str(
            MANIFESTS[eval_domain]
        ),
        "manifest_sha256": (
            sha256_file(
                MANIFESTS[eval_domain]
            )
        ),
        "class_names": CLASS_NAMES,
        "normalization": {
            "size": [224, 224],
            "mean": [
                0.485,
                0.456,
                0.406,
            ],
            "std": [
                0.229,
                0.224,
                0.225,
            ],
        },
        "timestamp": (
            datetime.now().isoformat()
        ),
    }

    with open(
        output_dir / "run_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
            sort_keys=True,
        )

    print()
    print("=" * 90)
    print(
        f"{model_name} | "
        f"train={train_domain} | "
        f"eval={eval_domain}"
    )
    print("=" * 90)

    for key in [
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "balanced_accuracy",
        "nll",
        "brier_score",
        "ece",
        "adaptive_ece",
        "aurc",
    ]:
        print(
            f"{key:24s}: "
            f"{metrics[key]:.8f}"
        )

    print(
        "saved:",
        output_dir,
    )

    return metrics


def evaluate_model(
    *,
    forward_logits,
    model_name,
    train_domain,
    eval_domain,
    checkpoint,
    provenance,
    output_dir,
    device,
    batch_size,
    workers,
):
    _, loader = make_loader(
        eval_domain,
        batch_size,
        workers,
    )

    all_probabilities = []
    all_labels = []
    all_paths = []

    with torch.inference_mode():
        for batch_index, (
            images,
            labels,
            paths,
        ) in enumerate(
            loader,
            start=1,
        ):
            images = images.to(
                device,
                non_blocking=True,
            )

            logits = forward_logits(
                images
            )

            if logits.ndim != 2:
                raise RuntimeError(
                    "Unexpected logits shape: "
                    f"{tuple(logits.shape)}"
                )

            if logits.shape[1] != 7:
                raise RuntimeError(
                    "Expected 7 logits, got "
                    f"{logits.shape[1]}"
                )

            probabilities = (
                torch.softmax(
                    logits,
                    dim=1,
                )
                .detach()
                .cpu()
                .numpy()
            )

            all_probabilities.append(
                probabilities
            )

            all_labels.append(
                labels.numpy()
            )

            all_paths.extend(
                list(paths)
            )

            if (
                batch_index == 1
                or batch_index % 25 == 0
            ):
                print(
                    f"{eval_domain}: "
                    f"batch {batch_index}/"
                    f"{len(loader)}"
                )

    probabilities = np.concatenate(
        all_probabilities,
        axis=0,
    )

    labels = np.concatenate(
        all_labels,
        axis=0,
    )

    return save_results(
        output_dir=output_dir,
        model_name=model_name,
        train_domain=train_domain,
        eval_domain=eval_domain,
        checkpoint=checkpoint,
        provenance=provenance,
        probabilities=probabilities,
        labels=labels,
        paths=all_paths,
    )
