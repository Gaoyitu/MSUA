"""Model loading, input conversion and the two PNG export conventions."""

import hashlib
from pathlib import Path
from zipfile import is_zipfile

from PIL import Image
import torch
from torch import Tensor, nn
from torchvision.models import resnet50
from torchvision.transforms.functional import to_tensor

from .backbones.var import VAR
from .backbones.vqvae import VQVAE
from .generation import RN50Surrogate
from .protocol import IMAGE_SIZE, SOURCE_SIZE


def load_state(path: Path) -> dict:
    # Memory-map modern torch.save archives, including the large VAR checkpoint.
    # Old torchvision checkpoints may use the pre-zip serialization format.
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=is_zipfile(path))
    if not isinstance(state, dict):
        raise ValueError(f"{path} must contain a PyTorch state dictionary")
    for key in ("state_dict", "model_state_dict", "model", "net"):
        if isinstance(state.get(key), dict):
            state = state[key]
            break
    if state and all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    return state


def evaluation_digest(model: nn.Module) -> str:
    """Canonical digest of the floating parameters and buffers used by RN50 in eval mode."""
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        # BatchNorm's integer training counters do not participate in inference.
        if tensor.is_floating_point():
            array = tensor.detach().cpu().numpy().astype("<f4", copy=False)
            digest.update(f"{key} {array.shape}\n".encode())
            digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def load_rn50(path: Path) -> nn.Module:
    """Build the frozen ImageNet ResNet-50 without downloading weights."""
    model = resnet50(weights=None)
    model.load_state_dict(load_state(path), strict=True)
    return model.requires_grad_(False).eval()


def load_backbone(name: str, path: Path, device: torch.device) -> nn.Module:
    # Avoid initializing a second full copy of the 2B-parameter transformer.
    # assign=True materializes every parameter from a strictly matched checkpoint.
    constructor = {"vae": VQVAE, "var": VAR}[name]
    with torch.device("meta"):
        model = constructor()
    model.load_state_dict(load_state(path), strict=True, assign=True)
    return model.requires_grad_(False).eval().to(device)


def load_surrogate(path: Path, device: torch.device) -> RN50Surrogate:
    return RN50Surrogate(load_rn50(path)).eval().to(device)


def read_image(path: Path) -> Tensor:
    with Image.open(path) as image:
        rgb_image = image.convert("RGB")
        if image.size == (SOURCE_SIZE, SOURCE_SIZE):
            # This reproduces the 256x256 inputs used in the original experiments.
            rgb_image = rgb_image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
        elif image.size != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"{path} must be 299x299 or 256x256, got {image.size}")
        rgb = to_tensor(rgb_image).unsqueeze(0)
    return rgb.mul(2).sub_(1)


def as_image(rgb: Tensor, mode: str) -> Image.Image:
    """Return one RGB image. I2I truncates and L2I rounds to the nearest byte."""
    if rgb.shape != (1, 3, IMAGE_SIZE, IMAGE_SIZE) or not torch.isfinite(rgb).all():
        raise ValueError("invalid image tensor, expected finite 1x3x256x256")
    values = rgb[0].detach().cpu().mul(255)
    if mode == "L2I":
        values.add_(0.5)  # torchvision.utils.save_image uses round-half-up.
    pixels = values.clamp_(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
    return Image.fromarray(pixels)


def save_png(rgb: Tensor, mode: str, path: Path) -> None:
    image = as_image(rgb, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against two jobs racing for the same path.
    with path.open("xb") as file:
        image.save(file, format="PNG")
