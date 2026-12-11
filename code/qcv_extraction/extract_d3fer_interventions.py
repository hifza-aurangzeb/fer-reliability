from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torchvision import models


HERE = Path(
    "${HOME}/FER_2026_ANALYSIS/"
    "day5_architecture_validation/scripts"
)

sys.path.insert(
    0,
    str(HERE),
)


# =============================================================================
# FER 2026 STAGE-1: force local shadow helper
# =============================================================================
import sys as _stage1_sys
from pathlib import Path as _Stage1Path

_stage1_shadow_dir = str(
    _Stage1Path(
        __file__
    ).resolve().parent
)

while (
    _stage1_shadow_dir
    in _stage1_sys.path
):
    _stage1_sys.path.remove(
        _stage1_shadow_dir
    )

_stage1_sys.path.insert(
    0,
    _stage1_shadow_dir,
)

from intervention_common import (
    INTERVENTIONS,
    make_loader,
    save_intervention,
)


def build_key_model():
    backbone = models.resnet18(
        weights=None
    )

    encoder = nn.Sequential(
        *list(
            backbone.children()
        )[:-1]
    )

    classifier = nn.Linear(
        backbone.fc.in_features,
        7,
    )

    return (
        encoder,
        classifier,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    parser.add_argument(
        "--train-domain",
        required=True,
        choices=[
            "affectnet7",
            "rafdb",
        ],
    )

    parser.add_argument(
        "--eval-domain",
        required=True,
        choices=[
            "affectnet7",
            "rafdb",
            "fer2013",
            "expw",
        ],
    )

    parser.add_argument(
        "--output-root",
        required=True,
    )

    parser.add_argument(
        "--provenance",
        required=True,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    checkpoint = Path(
        args.checkpoint
    )

    payload = torch.load(
        checkpoint,
        map_location="cpu",
    )

    encoder, classifier = (
        build_key_model()
    )

    print(
        "encoder:",
        encoder.load_state_dict(
            payload[
                "encoder_K"
            ],
            strict=True,
        ),
    )

    print(
        "classifier:",
        classifier.load_state_dict(
            payload[
                "classifier_K"
            ],
            strict=True,
        ),
    )

    device = torch.device(
        "cuda"
    )

    encoder = (
        encoder.to(
            device
        ).eval()
    )

    classifier = (
        classifier.to(
            device
        ).eval()
    )

    for (
        kind,
        severity,
        value,
    ) in INTERVENTIONS:

        name = (
            f"{kind}_s{severity}"
        )

        out = (
            Path(
                args.output_root
            )
            / "D3FER"
            / f"train_{args.train_domain}"
                / f"eval_{args.eval_domain}"
            / name
        )

        if (
            out
            / "run_metadata.json"
        ).exists():
            print(
                "SKIP existing:",
                out,
            )
            continue

        _, loader = make_loader(
            args.eval_domain,
            kind,
            severity,
            value,
            args.batch_size,
            args.workers,
        )

        embs = []
        logits_all = []
        labels_all = []
        paths_all = []

        with torch.inference_mode():
            for images, labels, paths in loader:
                images = images.to(
                    device,
                    non_blocking=True,
                )

                features = encoder(
                    images
                )

                embedding = (
                    torch.flatten(
                        features,
                        1,
                    )
                )

                logits = classifier(
                    embedding
                )

                embs.append(
                    embedding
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

        save_intervention(
            output_dir=out,
            model="D3FER",
            train_domain=
                args.train_domain,
            kind=kind,
            severity=severity,
            value=value,
            checkpoint=checkpoint,
            provenance=
                args.provenance,
            embeddings=
                np.concatenate(
                    embs,
                    axis=0,
                ),
            logits=
                np.concatenate(
                    logits_all,
                    axis=0,
                ),
            labels=
                np.concatenate(
                    labels_all,
                    axis=0,
                ),
            paths=paths_all,
        )


if __name__ == "__main__":
    main()
