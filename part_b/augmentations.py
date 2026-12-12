"""Augmentations and corruptions, applied on the GPU (or MPS / CPU) to whole batches.

lec5 built torchvision transforms that ran on one PIL image at a time. Here the DataModule
hands out uint8 batches and everything below works on a whole batch at once. Part B adds the
SimCLR view augmentations of lec4/lec5 (crop, colour jitter, grayscale, blur) plus cutout, in the
same batched form: Colab has 2 CPU cores, and two augmented views per image per step would make
per-image CPU transforms the bottleneck.

Images arrive from the DataModule as uint8 [B, 3, 64, 64]. Everything here works on float
images in [0, 1]; `normalize` is applied last, right before the encoder.

Four groups:
  * contrastive_view()  : one random SimCLR view of each image (Part B)
  * corrupt()           : q(x~ | x) for the denoising autoencoder (training-time corruption)
  * augment_finetune()  : light augmentation for supervised fine-tuning (crop + flip)
  * test_corruption()   : ImageNet-C style test-time shifts for the robustness test (A4 bonus)
"""
import torch
import torch.nn.functional as F

from datamodule import MEAN, STD


def to_float(x_uint8):
    return x_uint8.float().div_(255.0)


def normalize(x01):
    mean = torch.tensor(MEAN, device=x01.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x01.device).view(1, 3, 1, 1)
    return (x01 - mean) / std


def denormalize(xn):
    mean = torch.tensor(MEAN, device=xn.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=xn.device).view(1, 3, 1, 1)
    return (xn * std + mean).clamp(0, 1)


# --------------------------------------------------------------------------------------
# DAE corruption q(x~ | x)
# --------------------------------------------------------------------------------------
CORRUPTIONS = ("none", "gaussian", "mask", "salt_pepper")


def corrupt(x01, kind, level, patch=8):
    """Corrupt a batch of [0, 1] images. `level` means:

    gaussian    : std of additive N(0, level^2) pixel noise (Vincent et al., 2008/2010)
    mask        : fraction of patch x patch blocks set to 0 (block masking; a pixel-level mask
                  at 64x64 is trivially in-painted from neighbours, blocks force context use)
    salt_pepper : fraction of pixels set to 0 or 1 with equal probability
    none        : identity (vanilla autoencoder, the plain counterpart)
    """
    if kind == "none" or level <= 0:
        return x01
    if kind == "gaussian":
        return (x01 + level * torch.randn_like(x01)).clamp(0, 1)
    if kind == "mask":
        b, _, h, w = x01.shape
        keep = (torch.rand(b, 1, h // patch, w // patch, device=x01.device) >= level).float()
        keep = F.interpolate(keep, scale_factor=patch, mode="nearest")
        return x01 * keep
    if kind == "salt_pepper":
        b, _, h, w = x01.shape
        u = torch.rand(b, 1, h, w, device=x01.device)  # same pixel location in all channels
        salt = (u < level / 2).float()
        pepper = ((u >= level / 2) & (u < level)).float()
        return x01 * (1 - salt - pepper) + salt
    raise ValueError(f"Unknown corruption {kind!r}. Choose from {CORRUPTIONS}")


# --------------------------------------------------------------------------------------
# Fine-tuning augmentation
# --------------------------------------------------------------------------------------
def augment_finetune(x01, pad=4):
    """Random crop with reflect padding + horizontal flip, independently per image."""
    b, _, h, w = x01.shape
    padded = F.pad(x01, (pad, pad, pad, pad), mode="reflect")
    dx = torch.randint(0, 2 * pad + 1, (b,), device=x01.device)
    dy = torch.randint(0, 2 * pad + 1, (b,), device=x01.device)
    rows = (dy.view(b, 1) + torch.arange(h, device=x01.device).view(1, h))  # [B, H]
    cols = (dx.view(b, 1) + torch.arange(w, device=x01.device).view(1, w))  # [B, W]
    bidx = torch.arange(b, device=x01.device).view(b, 1, 1)
    out = padded.permute(0, 2, 3, 1)[bidx, rows.view(b, h, 1), cols.view(b, 1, w)]  # [B, H, W, C]
    out = out.permute(0, 3, 1, 2)
    flip = torch.rand(b, device=x01.device) < 0.5
    out[flip] = out[flip].flip(-1)
    return out.contiguous()


# --------------------------------------------------------------------------------------
# Test-time corruptions (robustness bonus)
# --------------------------------------------------------------------------------------
TEST_CORRUPTIONS = ("gaussian_noise", "salt_pepper", "occlusion", "blur", "contrast", "brightness")
# severity 1..5, in the spirit of ImageNet-C (Hendrycks & Dietterich, 2019)
_SEVERITY = {
    "gaussian_noise": [0.04, 0.08, 0.12, 0.18, 0.26],  # noise std
    "salt_pepper": [0.01, 0.03, 0.06, 0.10, 0.17],     # fraction of pixels
    "occlusion": [0.1, 0.2, 0.3, 0.4, 0.5],            # fraction of 8x8 blocks dropped
    "blur": [0.5, 0.8, 1.1, 1.5, 2.0],                 # gaussian sigma (pixels)
    "contrast": [0.75, 0.6, 0.45, 0.3, 0.2],           # contrast factor
    "brightness": [0.1, 0.2, 0.3, 0.4, 0.5],           # additive brightness
}


def _gaussian_blur(x01, sigma):
    radius = max(1, int(round(3 * sigma)))
    t = torch.arange(-radius, radius + 1, device=x01.device, dtype=x01.dtype)
    k = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    c = x01.shape[1]
    x = F.pad(x01, (radius, radius, radius, radius), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return x


def test_corruption(x01, kind, severity, generator=None):
    """Apply one test-time corruption at severity 1..5 (0 = clean)."""
    if severity == 0:
        return x01
    s = _SEVERITY[kind][severity - 1]
    if kind == "gaussian_noise":
        noise = torch.randn(x01.shape, generator=generator, device="cpu").to(x01.device)
        return (x01 + s * noise).clamp(0, 1)
    if kind == "salt_pepper":
        return corrupt(x01, "salt_pepper", s)
    if kind == "occlusion":
        return corrupt(x01, "mask", s)
    if kind == "blur":
        return _gaussian_blur(x01, s).clamp(0, 1)
    if kind == "contrast":
        mean = x01.mean(dim=(1, 2, 3), keepdim=True)
        return ((x01 - mean) * s + mean).clamp(0, 1)
    if kind == "brightness":
        return (x01 + s).clamp(0, 1)
    raise ValueError(f"Unknown test corruption {kind!r}. Choose from {TEST_CORRUPTIONS}")


# --------------------------------------------------------------------------------------
# Contrastive views (Part B). Two calls on the same batch give the two views of SimCLR.
# --------------------------------------------------------------------------------------
# The candidate pool of the B2 ablation. A recipe is a list of these names. They are always
# applied in this order, whatever the order of the list: geometry first, then colour, then
# filters, then occlusion, as in SimCLR.
VIEW_AUGMENTATIONS = ("crop", "color", "gray", "blur", "cutout")
# SimCLR's recipe for ImageNet (Chen et al., 2020, Appendix A): crop + flip always, colour jitter
# with p=0.8, grayscale with p=0.2, Gaussian blur with p=0.5. Cutout is not part of it.
SIMCLR_DEFAULT = ["crop", "color", "gray", "blur"]
SIMCLR_PROBS = {"crop": 1.0, "color": 0.8, "gray": 0.2, "blur": 0.5, "cutout": 0.5}


def _apply_where(mask, new, old):
    """Per-image choice: new where mask is True. mask is [B]."""
    return torch.where(mask.view(-1, 1, 1, 1), new, old)


def _gray(x01):
    """ITU-R 601 luma, the same weights torchvision uses. [B, 3, H, W] -> [B, 1, H, W]."""
    return (0.299 * x01[:, 0:1] + 0.587 * x01[:, 1:2] + 0.114 * x01[:, 2:3])


def random_resized_crop(x01, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3)):
    """RandomResizedCrop + RandomHorizontalFlip, per image, as SimCLR does.

    Each image gets a crop covering `scale` of its area with aspect ratio in `ratio`, resized
    back to 64x64. affine_grid + grid_sample does it for the whole batch at once (bilinear).
    The flip is a negative x scale in the same affine map.
    """
    b, dev = x01.shape[0], x01.device
    area = torch.empty(b, device=dev).uniform_(*scale)
    log_r = torch.empty(b, device=dev).uniform_(torch.log(torch.tensor(ratio[0])).item(),
                                                torch.log(torch.tensor(ratio[1])).item())
    r = torch.exp(log_r)
    w = torch.sqrt(area * r).clamp(max=1.0)  # crop width as a fraction of the image width
    h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(b, device=dev) * 2 - 1) * (1 - w)  # crop centre in [-1, 1] coordinates
    cy = (torch.rand(b, device=dev) * 2 - 1) * (1 - h)
    flip = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 2] = w * flip, cx
    theta[:, 1, 1], theta[:, 1, 2] = h, cy
    grid = F.affine_grid(theta, list(x01.shape), align_corners=False)
    return F.grid_sample(x01, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def _rgb_to_yiq(x):
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    return torch.stack([0.299 * r + 0.587 * g + 0.114 * b,
                        0.596 * r - 0.274 * g - 0.322 * b,
                        0.211 * r - 0.523 * g + 0.312 * b], dim=1)


def _yiq_to_rgb(x):
    y, i, q = x[:, 0], x[:, 1], x[:, 2]
    return torch.stack([y + 0.956 * i + 0.621 * q,
                        y - 0.272 * i - 0.647 * q,
                        y - 1.106 * i + 1.703 * q], dim=1)


def color_jitter(x01, s=1.0, p=0.8):
    """SimCLR colour distortion with strength s: brightness, contrast, saturation 0.8s, hue 0.2s.

    Factors are drawn per image. The hue shift rotates the colour plane of YIQ space, a fast
    batched stand-in for torchvision's HSV hue shift. torchvision picks a random order of the
    four steps per call; we keep one fixed order, which changes the distribution only slightly.
    """
    b, dev = x01.shape[0], x01.device
    u = lambda lo, hi: torch.empty(b, 1, 1, 1, device=dev).uniform_(lo, hi)  # noqa: E731
    out = (x01 * u(1 - 0.8 * s, 1 + 0.8 * s)).clamp(0, 1)  # brightness
    mean = _gray(out).mean(dim=(1, 2, 3), keepdim=True)
    out = ((out - mean) * u(1 - 0.8 * s, 1 + 0.8 * s) + mean).clamp(0, 1)  # contrast
    gray = _gray(out)
    out = ((out - gray) * u(1 - 0.8 * s, 1 + 0.8 * s) + gray).clamp(0, 1)  # saturation
    angle = u(-0.2 * s, 0.2 * s).view(b, 1, 1) * 2 * torch.pi  # hue: a fraction of a full turn
    yiq = _rgb_to_yiq(out)
    i = yiq[:, 1] * torch.cos(angle) - yiq[:, 2] * torch.sin(angle)
    q = yiq[:, 1] * torch.sin(angle) + yiq[:, 2] * torch.cos(angle)
    out = _yiq_to_rgb(torch.stack([yiq[:, 0], i, q], dim=1)).clamp(0, 1)
    return _apply_where(torch.rand(b, device=dev) < p, out, x01)


def random_grayscale(x01, p=0.2):
    return _apply_where(torch.rand(x01.shape[0], device=x01.device) < p, _gray(x01).expand_as(x01), x01)


def random_blur(x01, p=0.5, sigma=(0.1, 2.0), kernel=7):
    """Gaussian blur with a per-image sigma. SimCLR uses a kernel of 10% of the image side:
    6.4 px here, rounded to the odd size 7. One grouped convolution blurs every image with its
    own kernel."""
    b, c, h, w = x01.shape
    dev, r = x01.device, kernel // 2
    s = torch.empty(b, 1, device=dev).uniform_(*sigma)
    t = torch.arange(-r, r + 1, device=dev, dtype=x01.dtype).view(1, -1)
    k = torch.exp(-(t ** 2) / (2 * s ** 2))
    k = (k / k.sum(dim=1, keepdim=True)).repeat_interleave(c, dim=0)  # [B*C, K]
    x = F.pad(x01, (r, r, r, r), mode="reflect").reshape(1, b * c, h + 2 * r, w + 2 * r)
    x = F.conv2d(x, k.view(b * c, 1, 1, -1), groups=b * c)
    x = F.conv2d(x, k.view(b * c, 1, -1, 1), groups=b * c)
    return _apply_where(torch.rand(b, device=dev) < p, x.view(b, c, h, w), x01)


def cutout(x01, p=0.5, size=(16, 32)):
    """Cutout (DeVries & Taylor, 2017): one square of side 16-32 px set to the dataset mean colour,
    at a random place (it may stick out of the image). The mean colour becomes 0 after normalize,
    so the encoder sees "no information" there."""
    b, _, h, w = x01.shape
    dev = x01.device
    side = torch.randint(size[0], size[1] + 1, (b, 1, 1), device=dev)
    cy = torch.randint(0, h, (b, 1, 1), device=dev)
    cx = torch.randint(0, w, (b, 1, 1), device=dev)
    rows = torch.arange(h, device=dev).view(1, h, 1)
    cols = torch.arange(w, device=dev).view(1, 1, w)
    box = ((rows - cy).abs() * 2 < side) & ((cols - cx).abs() * 2 < side)  # [B, H, W]
    box = box & (torch.rand(b, 1, 1, device=dev) < p)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    return torch.where(box.unsqueeze(1), mean, x01)


def contrastive_view(x01, recipe, probs=None):
    """One random view of every image in the batch, for a recipe like ["crop", "color"].

    probs: {name: probability}. The ablation applies every chosen augmentation always
    (probability 1), so each cell of the heatmap measures the augmentation itself.
    The SimCLR default recipe uses SimCLR's probabilities (SIMCLR_PROBS).
    """
    probs = {**SIMCLR_PROBS, **(probs or {})}
    unknown = set(recipe) - set(VIEW_AUGMENTATIONS)
    if unknown:
        raise ValueError(f"Unknown augmentations {sorted(unknown)}. Choose from {VIEW_AUGMENTATIONS}")
    x = x01
    if "crop" in recipe:
        x = random_resized_crop(x)  # always applied when chosen: it also carries the flip
    if "color" in recipe:
        x = color_jitter(x, p=probs["color"])
    if "gray" in recipe:
        x = random_grayscale(x, p=probs["gray"])
    if "blur" in recipe:
        x = random_blur(x, p=probs["blur"])
    if "cutout" in recipe:
        x = cutout(x, p=probs["cutout"])
    return x
