from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


DAY3 = Path(
    "${HOME}/FER_2026_ANALYSIS/"
    "day3_generalization/scripts"
)

sys.path.insert(
    0,
    str(DAY3),
)

from generalization_common import (
    CLASS_NAMES,
    MANIFESTS,
    TARGET_ORDER,
    make_loader,
)


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def extract_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        return checkpoint

    for key in [
        "model_state_dict",
        "state_dict",
        "model",
        "model_state",
        "net",
        "network",
        "weights",
    ]:
        value = checkpoint.get(key)

        if isinstance(value, dict):
            tensor_count = sum(
                torch.is_tensor(x)
                for x in value.values()
            )

            if tensor_count >= max(
                1,
                int(0.8 * len(value)),
            ):
                return value

    if (
        checkpoint
        and all(
            torch.is_tensor(v)
            for v in checkpoint.values()
        )
    ):
        return checkpoint

    raise RuntimeError(
        "Unable to find state_dict."
    )


def clean_state_dict(state):
    result = {}

    for key, value in state.items():
        if key.startswith("module."):
            key = key[7:]

        result[key] = value

    return result


def find_final_class_linear(
    model,
    num_classes=7,
):
    candidates = []

    for name, module in model.named_modules():
        if (
            isinstance(module, nn.Linear)
            and module.out_features
            == num_classes
        ):
            candidates.append(
                (
                    name,
                    module,
                )
            )

    if not candidates:
        raise RuntimeError(
            "No Linear(out_features=7) found."
        )

    print()
    print("Candidate final 7-class linear layers:")

    for name, module in candidates:
        print(
            f"  {name}: "
            f"{module.in_features} -> "
            f"{module.out_features}"
        )

    preferred = [
        x
        for x in candidates
        if any(
            token in x[0].lower()
            for token in [
                "classifier",
                "head",
            ]
        )
    ]

    pool = (
        preferred
        if preferred
        else candidates
    )

    max_in = max(
        module.in_features
        for _, module in pool
    )

    winners = [
        x
        for x in pool
        if x[1].in_features == max_in
    ]

    if len(winners) != 1:
        raise RuntimeError(
            "Ambiguous final classifier. "
            f"Candidates={[(n,m.in_features) for n,m in winners]}"
        )

    name, module = winners[0]

    print(
        "Selected penultimate hook:",
        name,
    )

    print(
        "Embedding dimension:",
        module.in_features,
    )

    return name, module


class PenultimateHook:
    def __init__(
        self,
        module,
    ):
        self.value = None

        self.handle = (
            module.register_forward_pre_hook(
                self._hook
            )
        )

    def _hook(
        self,
        module,
        inputs,
    ):
        if not inputs:
            raise RuntimeError(
                "Final classifier received no input."
            )

        x = inputs[0]

        if not torch.is_tensor(x):
            raise RuntimeError(
                "Classifier input is not tensor."
            )

        if x.ndim != 2:
            raise RuntimeError(
                "Expected [B,D] classifier input, "
                f"got {tuple(x.shape)}"
            )

        self.value = (
            x.detach()
        )

    def pop(self):
        if self.value is None:
            raise RuntimeError(
                "Penultimate hook did not fire."
            )

        x = self.value
        self.value = None

        return x

    def close(self):
        self.handle.remove()


def save_target(
    *,
    output_dir,
    model_name,
    train_domain,
    eval_domain,
    checkpoint,
    provenance,
    embeddings,
    logits,
    labels,
    paths,
):
    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    logits = np.asarray(
        logits,
        dtype=np.float32,
    )

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    if embeddings.ndim != 2:
        raise RuntimeError(
            f"Bad embedding shape: {embeddings.shape}"
        )

    if logits.shape != (
        len(labels),
        7,
    ):
        raise RuntimeError(
            f"Bad logits shape: {logits.shape}"
        )

    logits_shifted = (
        logits
        - logits.max(
            axis=1,
            keepdims=True,
        )
    )

    exp = np.exp(
        logits_shifted
    )

    probabilities = (
        exp
        / exp.sum(
            axis=1,
            keepdims=True,
        )
    )

    predictions = (
        probabilities.argmax(
            axis=1
        )
    )

    confidence = (
        probabilities.max(
            axis=1
        )
    )

    row = np.arange(
        len(labels)
    )

    true_probability = (
        probabilities[
            row,
            labels,
        ]
    )

    true_logits = logits[
        row,
        labels,
    ]

    masked = logits.copy()

    masked[
        row,
        labels,
    ] = -np.inf

    max_other = (
        masked.max(
            axis=1
        )
    )

    true_margin = (
        true_logits
        - max_other
    )

    nll = -np.log(
        np.clip(
            true_probability,
            1e-12,
            1.0,
        )
    )

    correct = (
        predictions == labels
    ).astype(
        np.int64
    )

    accuracy = float(
        correct.mean()
    )

    np.save(
        output_dir / "embeddings.npy",
        embeddings,
    )

    np.save(
        output_dir / "logits.npy",
        logits,
    )

    sample_table = pd.DataFrame({
        "path": paths,
        "label": labels,
        "class_name": [
            CLASS_NAMES[x]
            for x in labels
        ],
        "prediction": predictions,
        "prediction_name": [
            CLASS_NAMES[x]
            for x in predictions
        ],
        "confidence": confidence,
        "true_probability": (
            true_probability
        ),
        "true_margin": true_margin,
        "nll": nll,
        "correct": correct,
    })

    sample_table.to_csv(
        output_dir
        / "sample_metrics.csv",
        index=False,
    )

    checkpoint = Path(
        checkpoint
    )

    metadata = {
        "model": model_name,
        "train_domain": train_domain,
        "eval_domain": eval_domain,
        "samples": int(
            len(labels)
        ),
        "embedding_dimension": int(
            embeddings.shape[1]
        ),
        "accuracy": accuracy,
        "checkpoint": str(
            checkpoint.resolve()
        ),
        "checkpoint_sha256": (
            sha256_file(
                checkpoint
            )
        ),
        "checkpoint_provenance": (
            provenance
        ),
        "manifest": str(
            MANIFESTS[
                eval_domain
            ]
        ),
        "manifest_sha256": (
            sha256_file(
                MANIFESTS[
                    eval_domain
                ]
            )
        ),
        "canonical_classes": (
            CLASS_NAMES
        ),
    }

    with open(
        output_dir
        / "run_metadata.json",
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
        model_name,
        "| train=",
        train_domain,
        "| eval=",
        eval_domain,
    )
    print("=" * 90)
    print(
        "samples:",
        len(labels),
    )
    print(
        "embedding dimension:",
        embeddings.shape[1],
    )
    print(
        "accuracy:",
        f"{accuracy:.8f}",
    )
    print(
        "saved:",
        output_dir,
    )

    return accuracy


def extract_four_domains(
    *,
    forward_with_embedding,
    model_name,
    train_domain,
    checkpoint,
    provenance,
    output_root,
    device,
    batch_size,
    workers,
    expected_source_accuracy,
    source_tolerance=0.003,
):
    targets = list(
        TARGET_ORDER
    )

    if train_domain in targets:
        targets.remove(
            train_domain
        )
        targets.insert(
            0,
            train_domain,
        )

    for target in targets:
        output_dir = (
            Path(output_root)
            / model_name
            / f"train_{train_domain}"
            / f"eval_{target}"
        )

        metadata_file = (
            output_dir
            / "run_metadata.json"
        )

        if (
            metadata_file.exists()
            and (
                output_dir
                / "embeddings.npy"
            ).exists()
        ):
            print(
                "SKIP existing:",
                output_dir,
            )

            if target == train_domain:
                with open(
                    metadata_file,
                    encoding="utf-8",
                ) as f:
                    meta = json.load(f)

                accuracy = float(
                    meta["accuracy"]
                )

                if (
                    abs(
                        accuracy
                        - expected_source_accuracy
                    )
                    > source_tolerance
                ):
                    raise RuntimeError(
                        "Existing source-domain "
                        "equivalence failed."
                    )

            continue

        _, loader = make_loader(
            target,
            batch_size,
            workers,
        )

        embeddings_all = []
        logits_all = []
        labels_all = []
        paths_all = []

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

                logits, embeddings = (
                    forward_with_embedding(
                        images
                    )
                )

                if logits.ndim != 2:
                    raise RuntimeError(
                        f"Bad logits: "
                        f"{tuple(logits.shape)}"
                    )

                if embeddings.ndim != 2:
                    raise RuntimeError(
                        f"Bad embeddings: "
                        f"{tuple(embeddings.shape)}"
                    )

                embeddings_all.append(
                    embeddings
                    .cpu()
                    .numpy()
                )

                logits_all.append(
                    logits
                    .cpu()
                    .numpy()
                )

                labels_all.append(
                    labels.numpy()
                )

                paths_all.extend(
                    list(paths)
                )

                if (
                    batch_index == 1
                    or batch_index % 25
                    == 0
                ):
                    print(
                        target,
                        f"batch {batch_index}/"
                        f"{len(loader)}",
                    )

        embeddings = np.concatenate(
            embeddings_all,
            axis=0,
        )

        logits = np.concatenate(
            logits_all,
            axis=0,
        )

        labels = np.concatenate(
            labels_all,
            axis=0,
        )

        accuracy = save_target(
            output_dir=output_dir,
            model_name=model_name,
            train_domain=train_domain,
            eval_domain=target,
            checkpoint=checkpoint,
            provenance=provenance,
            embeddings=embeddings,
            logits=logits,
            labels=labels,
            paths=paths_all,
        )

        if target == train_domain:
            if (
                abs(
                    accuracy
                    - expected_source_accuracy
                )
                > source_tolerance
            ):
                raise RuntimeError(
                    "\nSOURCE-DOMAIN EQUIVALENCE FAILED\n"
                    f"model={model_name}\n"
                    f"source={train_domain}\n"
                    f"obtained={accuracy:.8f}\n"
                    f"expected={expected_source_accuracy:.8f}"
                )

            print(
                "SOURCE-DOMAIN "
                "EQUIVALENCE: PASS"
            )
