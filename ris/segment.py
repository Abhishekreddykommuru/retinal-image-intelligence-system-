"""Lesion segmentation data and full-resolution inference.

Why crops: an IDRiD photo is 4288x2848. Shrinking it to fit a network (e.g. 512x512)
divides each side by ~8, so a 5-pixel microaneurysm becomes smaller than one pixel
and disappears. We therefore train on 512x512 crops cut from the full-resolution
photo, and at test time slide a 512x512 window over the whole photo with overlap,
averaging the overlapping predictions.
"""
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .idrid import LESIONS
from .preprocess import clahe_rgb, fov_mask, read_mask, read_rgb

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class SegImage:
    """One photo, its FOV and its lesion masks packed as bits (MA=1, HE=2, EX=4, SE=8)."""

    def __init__(self, rec: dict, scale: float = 1.0, clahe: bool = False):
        self.id = rec["id"]
        rgb = read_rgb(rec["path"])
        if scale != 1.0:
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        self.fov = fov_mask(rgb)
        self.rgb = clahe_rgb(rgb) if clahe else rgb
        bits = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for i, k in enumerate(LESIONS):
            m = read_mask(rec["masks"][k], rgb.shape[:2])
            bits |= (m.astype(np.uint8) << i)
        self.bits = bits
        # Pixel coordinates of each lesion type (subsampled), used to centre training crops.
        rng = np.random.default_rng(0)
        self.lesion_px = {}
        for i, k in enumerate(LESIONS):
            ys, xs = np.nonzero(bits & (1 << i))
            if len(ys):
                sel = rng.choice(len(ys), size=min(len(ys), 20000), replace=False)
                self.lesion_px[k] = np.stack([ys[sel], xs[sel]], 1)

    def masks(self) -> np.ndarray:
        """(4, H, W) bool."""
        return np.stack([(self.bits >> i) & 1 for i in range(len(LESIONS))]).astype(bool)


class CropDataset(Dataset):
    """Random 512x512 training crops. With probability p_lesion the crop is centred
    near a lesion pixel of a randomly chosen lesion type present in the image
    (this oversamples rare, tiny lesions); otherwise it is a random crop inside the retina."""

    def __init__(self, images, crops_per_epoch: int = 1000, size: int = 512, p_lesion: float = 0.7, seed: int = 0):
        self.images, self.n, self.size, self.p_lesion = images, crops_per_epoch, size, p_lesion
        self.seed = seed
        self.fov_px = []
        for im in images:
            ys, xs = np.nonzero(im.fov[::8, ::8])
            self.fov_px.append(np.stack([ys * 8, xs * 8], 1))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(None)
        j = int(rng.integers(len(self.images)))
        im = self.images[j]
        h, w = im.bits.shape
        if rng.random() < self.p_lesion and im.lesion_px:
            k = list(im.lesion_px)[int(rng.integers(len(im.lesion_px)))]
            cy, cx = im.lesion_px[k][int(rng.integers(len(im.lesion_px[k])))]
            cy += int(rng.integers(-self.size // 3, self.size // 3))
            cx += int(rng.integers(-self.size // 3, self.size // 3))
        else:
            cy, cx = self.fov_px[j][int(rng.integers(len(self.fov_px[j])))]
        s = self.size
        y0 = int(np.clip(cy - s // 2, 0, max(0, h - s)))
        x0 = int(np.clip(cx - s // 2, 0, max(0, w - s)))
        img = im.rgb[y0:y0 + s, x0:x0 + s]
        bits = im.bits[y0:y0 + s, x0:x0 + s]
        # geometric augmentation (same for image and mask)
        k = int(rng.integers(4))
        img, bits = np.rot90(img, k), np.rot90(bits, k)
        if rng.random() < 0.5:
            img, bits = img[:, ::-1], bits[:, ::-1]
        # photometric augmentation (image only)
        img = img.astype(np.float32)
        img = img * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15)
        img = 255.0 * (np.clip(img, 0, 255) / 255.0) ** rng.uniform(0.85, 1.15)
        img = np.clip(img, 0, 255).astype(np.uint8)
        masks = np.stack([(bits >> b) & 1 for b in range(len(LESIONS))]).astype(np.float32)
        return to_tensor(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(masks))


@torch.no_grad()
def sliding_window(model, rgb: np.ndarray, device, tile: int = 512, overlap: int = 128,
                   batch: int = 8, amp: bool = True, flip_tta: bool = False) -> np.ndarray:
    """Full-resolution prediction: (4, H, W) float32 probabilities."""
    h, w = rgb.shape[:2]
    stride = tile - overlap
    ph, pw = max(h, tile), max(w, tile)
    pad = np.zeros((ph, pw, 3), dtype=np.uint8)
    pad[:h, :w] = rgb
    ys = list(range(0, ph - tile + 1, stride))
    xs = list(range(0, pw - tile + 1, stride))
    if ys[-1] != ph - tile:
        ys.append(ph - tile)
    if xs[-1] != pw - tile:
        xs.append(pw - tile)
    coords = [(y, x) for y in ys for x in xs]
    # weight tile centres more than edges to hide seams
    r = np.minimum(np.arange(tile) + 1, np.arange(tile)[::-1] + 1).astype(np.float32)
    wgt = np.minimum.outer(np.minimum(r, overlap), np.minimum(r, overlap))
    acc = np.zeros((4, ph, pw), dtype=np.float32)
    norm = np.zeros((ph, pw), dtype=np.float32)
    model.eval()
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]
        x = torch.stack([to_tensor(pad[y:y + tile, xx:xx + tile]) for y, xx in cs]).to(device)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            p = torch.sigmoid(model(x).float())
            if flip_tta:
                p = 0.5 * (p + torch.sigmoid(model(torch.flip(x, dims=(3,))).float()).flip(3))
        p = p.cpu().numpy()
        for (y, xx), pi in zip(cs, p):
            acc[:, y:y + tile, xx:xx + tile] += pi * wgt
            norm[y:y + tile, xx:xx + tile] += wgt
    return (acc / np.maximum(norm, 1e-6))[:, :h, :w]
