"""Download one named checkpoint. Existing files are reused.

    python -m msua.download resnet50.pth --weights weights
    python -m msua.download vae_ch160v4096z32.pth
    python -m msua.download var_d30.pth
"""

import argparse
from pathlib import Path

from .protocol import FILES, REFERENCE_SHA256

VAR_BASE = "https://huggingface.co/FoundationVision/var/resolve/main/"
FILENAMES = {filename: key for key, names in FILES.items() for filename in names}


def download(filename: str, directory: Path) -> Path:
    """Fetch exactly one of the supported files into the requested weights folder."""
    if filename not in FILENAMES:
        raise ValueError(f"unknown checkpoint: {filename}")
    target = directory / filename
    if target.is_file():
        return target
    if target.exists():
        raise FileExistsError(f"checkpoint path is not a file: {target}")

    from torch.hub import download_url_to_file

    key = FILENAMES[filename]
    if key == "RN50":
        from torchvision.models import ResNet50_Weights

        # Pin the ImageNet V1 weights. The torchvision default can change.
        url = ResNet50_Weights.IMAGENET1K_V1.url
        prefix = "0676ba61"
    else:
        url = VAR_BASE + filename
        prefix = REFERENCE_SHA256[key]

    directory.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} to {target}", flush=True)
    # The hub helper verifies the digest before moving the partial file into place.
    download_url_to_file(url, str(target), hash_prefix=prefix)
    return target


def main():
    parser = argparse.ArgumentParser(description="Download one MSUA checkpoint by filename.")
    parser.add_argument("filename", choices=sorted(FILENAMES))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    args = parser.parse_args()
    print(download(args.filename, args.weights))


if __name__ == "__main__":
    main()
