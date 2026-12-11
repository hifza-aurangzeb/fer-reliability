import os
import hashlib
import io
import math

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


CONDITIONS = [
    ("clean", 0, None),

    ("gaussian_blur", 1, 1.0),
    ("gaussian_blur", 2, 2.0),
    ("gaussian_blur", 3, 4.0),

    ("gaussian_noise", 1, 0.03),
    ("gaussian_noise", 2, 0.07),
    ("gaussian_noise", 3, 0.12),

    ("brightness", 1, 0.70),
    ("brightness", 2, 0.50),
    ("brightness", 3, 0.30),

    ("jpeg", 1, 70),
    ("jpeg", 2, 40),
    ("jpeg", 3, 15),

    ("random_occlusion", 1, 0.10),
    ("random_occlusion", 2, 0.20),
    ("random_occlusion", 3, 0.30),

    ("center_occlusion", 1, 0.10),
    ("center_occlusion", 2, 0.20),
    ("center_occlusion", 3, 0.30),
]


def condition_name(kind, severity):
    if kind == "clean":
        return "clean"

    return f"{kind}_s{severity}"


def _ensure_pil(image):
    if isinstance(image, Image.Image):
        return image.convert("RGB")

    array = np.asarray(image)

    if array.dtype != np.uint8:
        array = np.clip(
            array,
            0,
            255,
        ).astype(np.uint8)

    return Image.fromarray(
        array
    ).convert("RGB")


def _seed_from_image(image, kind, severity):
    arr = np.asarray(
        image,
        dtype=np.uint8,
    )

    h = hashlib.sha256()

    h.update(
        arr.tobytes()
    )

    h.update(
        kind.encode("utf-8")
    )

    h.update(
        str(severity).encode("utf-8")
    )

    return int.from_bytes(
        h.digest()[:8],
        byteorder="little",
        signed=False,
    )


def _mean_fill(arr):
    mean = arr.reshape(
        -1,
        3,
    ).mean(
        axis=0
    )

    return np.round(
        mean
    ).astype(
        np.uint8
    )



# =============================================================================
# FER 2026 STAGE-1 DRAW-AWARE SEED EXTENSION
# =============================================================================
#
# The original Day-5 implementation hashes:
#
#   resized RGB bytes + corruption kind + severity
#
# and therefore intentionally produces one fixed stochastic realization
# per image/condition.
#
# Stage 1 preserves that exact basis and adds:
#
#   namespace + draw index
#
# only when FER_STAGE1_DRAW_INDEX is present.
#
# The original Day-5 source file is NOT modified.
# =============================================================================

_STAGE1_SEED_NAMESPACE = (
    "FER2026_CV_STAGE1_V1"
)


def _seed_from_image(
    image,
    kind,
    severity,
):
    arr = np.asarray(
        image,
        dtype=np.uint8,
    )

    h = hashlib.sha256()

    h.update(
        arr.tobytes()
    )

    h.update(
        kind.encode("utf-8")
    )

    h.update(
        str(severity).encode("utf-8")
    )

    draw_raw = os.environ.get(
        "FER_STAGE1_DRAW_INDEX"
    )

    if draw_raw is not None:
        draw_index = int(
            draw_raw
        )

        if not (
            0
            <= draw_index
            < 16
        ):
            raise RuntimeError(
                "FER_STAGE1_DRAW_INDEX "
                "must be in [0, 15], got "
                f"{draw_index}."
            )

        h.update(
            _STAGE1_SEED_NAMESPACE
            .encode("utf-8")
        )

        h.update(
            str(draw_index)
            .encode("utf-8")
        )

    return int.from_bytes(
        h.digest()[:8],
        byteorder="little",
        signed=False,
    )

class ApplyCorruption:
    def __init__(
        self,
        kind,
        severity,
        value,
    ):
        self.kind = kind
        self.severity = severity
        self.value = value

    def __call__(self, image):
        image = _ensure_pil(
            image
        )

        if self.kind == "clean":
            return image

        if self.kind == "gaussian_blur":
            return image.filter(
                ImageFilter.GaussianBlur(
                    radius=float(
                        self.value
                    )
                )
            )

        if self.kind == "brightness":
            return ImageEnhance.Brightness(
                image
            ).enhance(
                float(
                    self.value
                )
            )

        if self.kind == "jpeg":
            buffer = io.BytesIO()

            image.save(
                buffer,
                format="JPEG",
                quality=int(
                    self.value
                ),
                subsampling=0,
            )

            buffer.seek(0)

            decoded = Image.open(
                buffer
            ).convert(
                "RGB"
            ).copy()

            buffer.close()

            return decoded

        arr = np.asarray(
            image,
            dtype=np.uint8,
        ).copy()

        h, w, _ = arr.shape

        seed = _seed_from_image(
            image,
            self.kind,
            self.severity,
        )

        rng = np.random.default_rng(
            seed
        )

        if self.kind == "gaussian_noise":
            sigma = (
                float(self.value)
                * 255.0
            )

            noise = rng.normal(
                0.0,
                sigma,
                size=arr.shape,
            )

            arr = np.clip(
                arr.astype(
                    np.float32
                ) + noise,
                0.0,
                255.0,
            ).astype(
                np.uint8
            )

            return Image.fromarray(
                arr,
                mode="RGB",
            )

        if self.kind in {
            "random_occlusion",
            "center_occlusion",
        }:
            area_fraction = float(
                self.value
            )

            side = int(
                round(
                    math.sqrt(
                        area_fraction
                    )
                    * min(h, w)
                )
            )

            side = max(
                1,
                min(
                    side,
                    h,
                    w,
                ),
            )

            if self.kind == "center_occlusion":
                top = (
                    h - side
                ) // 2

                left = (
                    w - side
                ) // 2

            else:
                top = int(
                    rng.integers(
                        0,
                        h - side + 1,
                    )
                )

                left = int(
                    rng.integers(
                        0,
                        w - side + 1,
                    )
                )

            fill = _mean_fill(
                arr
            )

            arr[
                top:top + side,
                left:left + side,
                :,
            ] = fill

            return Image.fromarray(
                arr,
                mode="RGB",
            )

        raise ValueError(
            f"Unknown corruption: "
            f"{self.kind}"
        )
