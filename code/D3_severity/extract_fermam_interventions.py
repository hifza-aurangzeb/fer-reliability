from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(
    "${HOME}/FERMam_REPRO_2026/"
    "source_harmonized/FERMam-main"
)

DAY4 = Path(
    "${HOME}/FER_2026_ANALYSIS/"
    "day4_ccdea/scripts"
)

HERE = Path(
    "${HOME}/FER_2026_ANALYSIS/"
    "day5_architecture_validation/scripts"
)

sys.path.insert(
    0,
    str(DAY4),
)

sys.path.insert(
    0,
    str(HERE),
)

sys.path.insert(
    0,
    str(ROOT),
)

from ccdea_common import (
    PenultimateHook,
    clean_state_dict,
    extract_state_dict,
    find_final_class_linear,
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

from models.emotion_hyp import (
    pyramid_trans_expr,
)


RAF_TO_CANONICAL = [
    4,
    3,
    5,
    6,
    2,
    1,
    0,
]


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
        default=64,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=2,
    )

    args = parser.parse_args()

    os.chdir(
        ROOT
    )

    checkpoint = Path(
        args.checkpoint
    )

    device = torch.device(
        "cuda"
    )

    model = pyramid_trans_expr(
        img_size=224,
        num_classes=7,
        type="large",
    )

    payload = torch.load(
        checkpoint,
        map_location="cpu",
    )

    state = clean_state_dict(
        extract_state_dict(
            payload
        )
    )

    print(
        "load:",
        model.load_state_dict(
            state,
            strict=True,
        ),
    )

    model = (
        model.to(
            device
        ).eval()
    )

    _, classifier = (
        find_final_class_linear(
            model,
            num_classes=7,
        )
    )

    hook = PenultimateHook(
        classifier
    )

    try:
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
                / "FERMam"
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

                    output = model(
                        images
                    )

                    if isinstance(
                        output,
                        (tuple, list),
                    ):
                        output = output[0]

                    embedding = (
                        hook.pop()
                    )

                    if (
                        args.train_domain
                        == "rafdb"
                    ):
                        output = output[
                            :,
                            RAF_TO_CANONICAL,
                        ]

                    embs.append(
                        embedding
                        .cpu()
                        .numpy()
                    )

                    logits_all.append(
                        output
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
                model="FERMam",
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

    finally:
        hook.close()


if __name__ == "__main__":
    main()
