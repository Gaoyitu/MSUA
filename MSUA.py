"""Generate I2I or L2I samples with MSUA. Run python MSUA.py --help for options."""
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path

from msua.protocol import (
    IMAGE_SIZE,
    MODES,
    REFERENCE_SHA256,
    RN50_EVAL_SHA256,
    SOURCE_SIZE,
    Sample,
    class_index,
    find_weights,
    read_labels,
    select_samples,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python MSUA.py",
        description="Generate MSUA images using ResNet-50 (RN-50) as the surrogate.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", type=str.upper, choices=[*MODES, "BOTH"], required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--labels", type=Path, default=Path("data/labels.txt"), help="one class per line"
    )
    source.add_argument("--label", type=int, help="single class for L2I, using --label-base")
    parser.add_argument(
        "--label-base", type=int, choices=(0, 1), default=1, help="class numbering"
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=Path("data/images256"),
        help="ImageNet-Compatible PNG folder (299x299 or 256x256)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("weights"),
        help="checkpoint folder. Missing RN-50 weights are downloaded here",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="output root")
    parser.add_argument("--start", type=int, default=1, help="first sample number (one-based)")
    parser.add_argument(
        "--count", type=int, help="number of samples, default all remaining or one with --label"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="L2I seed offset added to the sample number"
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument(
        "--deterministic", action="store_true", help="request deterministic PyTorch kernels"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate inputs and compare file hashes without generation",
    )
    args = parser.parse_args(argv)
    if args.start < 1 or (args.count is not None and args.count < 1):
        parser.error("--start and --count must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.label is not None and args.mode != "L2I":
        parser.error("--label is for L2I only. Use --labels for I2I or BOTH")
    return args


def samples_for(args) -> list[Sample]:
    if args.label is not None:
        target = class_index(args.label, args.label_base)
        return [Sample(i, target) for i in range(args.start, args.start + (args.count or 1))]
    labels = read_labels(args.labels, args.label_base)
    return select_samples(labels, args.start, args.count)


def check_files(paths: dict[str, Path]) -> None:
    for key, path in paths.items():
        if key == "RN50" and not path.is_file():
            print(f"RN50 will be downloaded to {path} on the first generation run.")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        actual = digest.hexdigest()
        status = "match" if actual == REFERENCE_SHA256[key] else "WARNING: different file"
        if key == "RN50" and actual != REFERENCE_SHA256[key]:
            # The reference RN50 was saved under a custom filename. A fresh
            # torchvision download may serialize the same tensors differently.
            from msua.runtime import evaluation_digest, load_rn50

            signature = evaluation_digest(load_rn50(path))
            if signature == RN50_EVAL_SHA256:
                status = "matching FP32 eval tensors, different file"
            else:
                status = "WARNING: different FP32 eval tensors"
        print(f"{key} [{status}] {path}  sha256={actual}", flush=True)


def validate_images(directory: Path, samples: list[Sample]) -> None:
    from PIL import Image

    for sample in samples:
        path = directory / f"{sample.index}.png"
        with Image.open(path) as image:
            if image.format != "PNG" or image.size not in (
                (IMAGE_SIZE, IMAGE_SIZE),
                (SOURCE_SIZE, SOURCE_SIZE),
            ):
                raise ValueError(f"{path} must be a 299x299 or 256x256 PNG")
            image.verify()


def destination(root: Path, mode: str, sample: Sample) -> Path:
    return root / mode / "RN50" / f"{sample.index}.png"


def generate(args, modes, samples, paths) -> None:
    # cuBLAS reads this before its first CUDA operation.
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from msua import generation, runtime

    if args.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    selected = args.device
    if selected == "auto":
        selected = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(selected)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("use auto, cpu, cuda or cuda:N")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Install a matching PyTorch build or pass --device cpu"
        )
    print(
        f"Device {device} | deterministic={torch.are_deterministic_algorithms_enabled()}",
        flush=True,
    )
    if not paths["RN50"].is_file():
        from msua.download import download

        paths["RN50"] = download(paths["RN50"].name, args.weights)
    vae = runtime.load_backbone("vae", paths["vae"], device)
    # The two modes share the same frozen classifier and native input size.
    classifier = runtime.load_surrogate(paths["RN50"], device)
    for mode in modes:
        var = runtime.load_backbone("var", paths["var"], device) if mode == "L2I" else None
        for n, sample in enumerate(samples, 1):
            label = torch.tensor([sample.target], dtype=torch.long, device=device)
            if mode == "I2I":
                image = runtime.read_image(args.images / f"{sample.index}.png").to(device)
                rgb = generation.i2i(image, label, vae, classifier)
            else:
                rgb = generation.l2i(label, vae, var, classifier, args.seed + sample.index)
            path = destination(args.out, mode, sample)
            runtime.save_png(rgb, mode, path)
            print(f"[{n}/{len(samples)}] {path}", flush=True)
        del var


def main(argv=None):
    args = parse_args(argv)
    modes = MODES if args.mode == "BOTH" else (args.mode,)
    samples = samples_for(args)
    if "L2I" in modes and args.seed + samples[-1].index >= 2**64:
        raise ValueError(
            "L2I seed offset plus sample number must fit an unsigned 64-bit integer"
        )
    paths = find_weights(args.weights, need_var="L2I" in modes)
    if "I2I" in modes:
        validate_images(args.images, samples)
    for mode in modes:
        print(
            f"{mode}/RN50 | input {IMAGE_SIZE}x{IMAGE_SIZE} | samples {samples[0].index}..{samples[-1].index}"
        )
    if args.check:
        check_files(paths)
        print("Input check finished. No images generated.")
        return

    # Detect collisions before loading models or producing any partial run.
    for mode in modes:
        for sample in samples:
            path = destination(args.out, mode, sample)
            if path.exists():
                raise FileExistsError(
                    f"output exists: {path}. Choose a new --out or adjust --start"
                )
    generate(args, modes, samples, paths)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, FloatingPointError) as exc:
        raise SystemExit(f"MSUA: {exc}") from exc
