from pathlib import Path
from PIL import Image

import random
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


# =========================
# SpecAugment (Tensor üstünde)
# =========================
class RandomTimeMask:
    """Zaman ekseninde maskeleme (width yönünde dikey bant)."""
    def __init__(self, max_width_frac=0.18, p=0.6, fill=0.0):
        self.max_width_frac = max_width_frac
        self.p = p
        self.fill = fill

    def __call__(self, x: torch.Tensor):
        # x: (C,H,W)
        if random.random() > self.p:
            return x
        C, H, W = x.shape
        max_w = max(1, int(W * self.max_width_frac))
        w = random.randint(1, max_w)
        x0 = random.randint(0, max(0, W - w))
        x[:, :, x0:x0 + w] = self.fill
        return x


class RandomFreqMask:
    """Frekans ekseninde maskeleme (height yönünde yatay bant)."""
    def __init__(self, max_height_frac=0.18, p=0.6, fill=0.0):
        self.max_height_frac = max_height_frac
        self.p = p
        self.fill = fill

    def __call__(self, x: torch.Tensor):
        # x: (C,H,W)
        if random.random() > self.p:
            return x
        C, H, W = x.shape
        max_h = max(1, int(H * self.max_height_frac))
        h = random.randint(1, max_h)
        y0 = random.randint(0, max(0, H - h))
        x[:, y0:y0 + h, :] = self.fill
        return x


class MicroDopplerDataset(Dataset):
    """
    Beklenen klasör yapısı:

    gorseller/
      healthy/
        <bin_folder>/
          md_0.png
          md_1.png
          ...
      scoliosis/
        <bin_folder>/
          md_0.png
          md_1.png
          ...

    - Sadece 'md_*.png' alınır.
    """

    def __init__(self, root_dir="gorseller", image_name="micro_doppler.png", augment=True, img_size=256):
        self.root_dir = Path(root_dir)
        self.image_name = image_name
        self.samples = []  # (img_path, label)

        # =========================
        # TRANSFORM
        # =========================
        if augment:
            # MD için "safe" augment:
            # - küçük affine (zaman kaydırma çok az)
            # - blur çok az
            # - SpecAugment mask
            # - random erasing düşük
            self.transform = T.Compose([
                T.Resize((img_size, img_size)),

                T.RandomAffine(
                    degrees=4,
                    translate=(0.03, 0.0),   # zaman ekseninde çok az kaydır
                    scale=(0.92, 1.08),
                    shear=0
                ),

                T.ToTensor(),

                # Hafif blur: sensör gürültüsünü taklit eder, sinyali öldürmez
                T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.15),

                # SpecAugment
                RandomTimeMask(max_width_frac=0.16, p=0.60, fill=0.0),
                RandomFreqMask(max_height_frac=0.16, p=0.60, fill=0.0),

                # Erasing düşük olsun (çok olursa bant yapısını bozar)
                T.RandomErasing(p=0.12, scale=(0.02, 0.08), ratio=(0.3, 3.0), value=0.0),

                # Normalize: [0,1] -> [-1,1]
                T.Normalize([0.5], [0.5]),
            ])
        else:
            self.transform = T.Compose([
                T.Resize((img_size, img_size)),
                T.ToTensor(),
                T.Normalize([0.5], [0.5]),
            ])

        self._collect_samples()

    def _collect_samples(self):
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Root klasörü yok: {self.root_dir.resolve()}")

        class_map = {"healthy": 0, "scoliosis": 1}

        for class_name, label in class_map.items():
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                continue

            for p in class_dir.rglob("*.png"):
                if p.name.startswith("md_"):
                    self.samples.append((p, label))

        if len(self.samples) == 0:
            raise RuntimeError(
                "Hiç micro-doppler görseli bulunamadı.\n"
                "Beklenen: gorseller/healthy/**/md_*.png ve gorseller/scoliosis/**/md_*.png"
            )

        # stabil order + duplicate engelle
        uniq = {}
        for p, y in self.samples:
            uniq[str(p)] = (p, y)
        self.samples = [uniq[k] for k in sorted(uniq.keys())]

        print(f"[INFO] MicroDopplerDataset: {len(self.samples)} adet md_*.png bulundu. augment={True if 'RandomAffine' in str(self.transform) else False}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("L")  # grayscale
        x = self.transform(img)
        y = torch.tensor(label, dtype=torch.long)
        return x, y
