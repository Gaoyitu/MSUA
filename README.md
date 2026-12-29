# MSUA


## Models and data

Install the dependencies with `python -m pip install -r requirements.txt` (Python 3.11). Place the required [VAR](https://github.com/FoundationVision/VAR) checkpoints in `weights/`.

- **VQ-VAE** · [vae_ch160v4096z32.pth](https://huggingface.co/FoundationVision/var/resolve/main/vae_ch160v4096z32.pth) for I2I and L2I
- **VAR-d30** · [var_d30.pth](https://huggingface.co/FoundationVision/var/resolve/main/var_d30.pth) for L2I only

The experiments use the **1,000 images in the ImageNet-Compatible Dataset**. Place the extracted `imagenet-compatible/` directory in the project root. Keep `images/1.png` through `images/1000.png` and the corresponding one-based labels in `labels.txt`.

## Generation examples

These examples use **RN-50** as the surrogate. Missing RN-50 weights are [downloaded automatically](msua/download.py).

**Image to image (I2I)**

```bash
python MSUA.py --mode I2I --images imagenet-compatible/images --labels imagenet-compatible/labels.txt --deterministic
```

**Label to image (L2I)**

```bash
python MSUA.py --mode L2I --labels imagenet-compatible/labels.txt --deterministic
```
