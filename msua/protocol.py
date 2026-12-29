"""Fixed-scale MSUA with the same ResNet-50 surrogate for both input modes."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

PATCHES = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)
FIRST_UPDATE = 2  # Zero-based stage index, not a patch size.
STEPS = 25
EPSILON = 0.25
STEP_SIZE = 0.01
GUIDANCE = 4.0
TOP_K = 900
TOP_P = 0.95
IMAGE_SIZE = 256
SOURCE_SIZE = 299  # Native ImageNet-Compatible PNGs.
NUM_CLASSES = 1000

MODES = ("I2I", "L2I")

# The first filename in each tuple is the recommended flat release layout.
# Alternate names support unmodified torchvision downloads and local mirrors.
FILES = {
    "vae": ("vae_ch160v4096z32.pth",),
    "var": ("var_d30.pth",),
    "RN50": ("resnet50.pth", "resnet50-0676ba61.pth"),
}
# These identify the exact serialized files used for the reference runs.
# A file saved again by PyTorch may have a different digest with identical tensors.
REFERENCE_SHA256 = {
    "vae": "7c3ec27ae28a3f87055e83211ea8cc8558bd1985d7b51742d074fb4c2fcf186c",
    "var": "7b11551dd4d794c7d6ed10b3d2822d42efe609a86128171b646e543dd2633b56",
    "RN50": "8e9626f0721160cc2c887b22504a86569e9cb80e232021363d259a5968e49e81",
}

# Floating state after loading the reference RN50 into torchvision in FP32.
RN50_EVAL_SHA256 = "720e72d468a6edf8b81503ab6041d2d3c26d3ec7fa97bbfe9a9ac006b967d482"


@dataclass(frozen=True)
class Sample:
    index: int  # One-based image number, also used to derive the L2I seed.
    target: int  # Zero-based ImageNet class for both conditioning and the loss.


def class_index(value: int, base: int) -> int:
    if not base <= value < base + NUM_CLASSES:
        raise ValueError(f"expected a label in {base}..{base + NUM_CLASSES - 1}, got {value}")
    return value - base


def read_labels(path: Path, base: int) -> list[int]:
    """Use file order, never lexicographic image order (1, 10, 100, ...)."""
    labels = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            labels.append(class_index(int(line.strip()), base))
        except ValueError as exc:
            raise ValueError(f"{path}, line {line_no}: {exc}") from exc
    if not labels:
        raise ValueError(f"no labels in {path}")
    return labels


def select_samples(labels: list[int], start: int, count: int | None) -> list[Sample]:
    """Slice after assigning absolute sample IDs so resumed runs use the same seeds."""
    end = len(labels) if count is None else start + count - 1
    if not 1 <= start <= end <= len(labels):
        raise ValueError(f"requested rows {start}..{end}, available rows 1..{len(labels)}")
    return [Sample(i, labels[i - 1]) for i in range(start, end + 1)]


def find_weights(root: Path, *, need_var: bool) -> dict[str, Path]:
    """Only L2I requires the autoregressive transformer."""
    names = ("vae", "RN50", "var") if need_var else ("vae", "RN50")
    found = {}
    missing = []
    for name in names:
        for directory in (root, root / "torchvision_download_cache" / "checkpoints"):
            for filename in FILES[name]:
                if (directory / filename).is_file():
                    found[name] = directory / filename
                    break
            if name in found:
                break
        if name not in found:
            if name == "RN50":
                # Defer the download until all other inputs have been validated.
                found[name] = root / FILES[name][0]
            else:
                missing.append(str(root / FILES[name][0]))
    if missing:
        raise FileNotFoundError("missing checkpoint(s): " + ", ".join(missing))
    return found
