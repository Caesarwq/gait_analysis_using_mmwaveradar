# train_md_cnn.py
# ------------------------------------------------------------
# Micro-Doppler CNN training (bin-based stratified split)
# - CMD args: --root --test_root --threshold
# - Final report: threshold metrics + FP/FN path dump (val)
# - Optional: test evaluation (argmax + threshold) if --test_root given
# ------------------------------------------------------------

import argparse
import random
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from pathlib import Path
from collections import Counter

from md_dataset import MicroDopplerDataset
from md_cnn import MicroDopplerCNN


# =====================
# DEFAULT AYARLAR
# =====================
ROOT = "gorseller_trainval_seed42"   # CMD ile override: --root
BATCH_SIZE = 8
EPOCHS = 80
VAL_RATIO = 0.30
SEED = 42
NUM_CLASSES = 2

PATIENCE = 12
MIN_DELTA = 1e-3
WEIGHT_DECAY = 1e-4

# model / train tweaks
PRETRAINED = True
FREEZE_BACKBONE = True
UNFREEZE_EPOCH = 8
LR_BACKBONE = 1e-4
LR_HEAD = 5e-4
GRAD_CLIP = 1.0

USE_SAMPLER = True
USE_FOCAL = True
FOCAL_GAMMA = 1.5

# AMP
USE_AMP = True

DEFAULT_THRESHOLD = 0.45
# =====================


# =====================
# SAFE PRINT (Windows cp1254 vs unicode)
# =====================
def safe_print(*args, **kwargs):
    """
    Windows console encoding bazen emoji vb. unicode karakterleri basamaz.
    Bu fonksiyon olasi UnicodeEncodeError durumunda ascii degrade eder.
    """
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        msg = " ".join(str(a) for a in args)
        msg = msg.encode("ascii", "ignore").decode("ascii", "ignore")
        print(msg, **kwargs)


# =====================
# FOCAL LOSS
# =====================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        if alpha is not None:
            if isinstance(alpha, torch.Tensor):
                self.register_buffer("alpha", alpha.float())
            else:
                self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = None
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, target):
        log_probs = F.log_softmax(logits, dim=1)                  # (B, C)
        probs = torch.exp(log_probs)                              # (B, C)

        ce_loss = F.nll_loss(log_probs, target, reduction="none") # (B,)
        pt = probs.gather(1, target.unsqueeze(1)).squeeze(1)       # (B,)

        focal_weight = (1 - pt) ** self.gamma
        if self.alpha is not None:
            at = self.alpha[target]
            focal_weight = focal_weight * at

        loss = focal_weight * ce_loss
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


# =====================
# UTILITY
# =====================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_group_id_from_path(img_path, root="gorseller"):
    """
    img_path: .../gorseller/healthy/busra 16/md_0.png
    return: "healthy/busra 16"
    """
    p = Path(img_path)
    bin_folder = p.parent.name
    label_folder = p.parent.parent.name
    return f"{label_folder}/{bin_folder}"


def stratified_group_split(samples, val_ratio=0.3, seed=42, root="gorseller"):
    """
    Bin bazli split: ayni bin train/val karismaz.
    Stratified: healthy/scoliosis binleri ayrica oranlanir.
    """
    rng = random.Random(seed)

    groups = {}
    for i, (img_path, y) in enumerate(samples):
        gid = get_group_id_from_path(img_path, root=root)
        if gid not in groups:
            groups[gid] = {"label": y, "indices": []}
        groups[gid]["indices"].append(i)

    g0 = [gid for gid, info in groups.items() if info["label"] == 0]
    g1 = [gid for gid, info in groups.items() if info["label"] == 1]

    rng.shuffle(g0)
    rng.shuffle(g1)

    n_val0 = max(1, int(len(g0) * val_ratio))
    n_val1 = max(1, int(len(g1) * val_ratio))

    val_groups = set(g0[:n_val0] + g1[:n_val1])

    train_idx, val_idx = [], []
    for gid, info in groups.items():
        if gid in val_groups:
            val_idx.extend(info["indices"])
        else:
            train_idx.extend(info["indices"])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    train_g = set(get_group_id_from_path(samples[i][0], root=root) for i in train_idx)
    val_g   = set(get_group_id_from_path(samples[i][0], root=root) for i in val_idx)
    overlap = train_g & val_g
    assert len(overlap) == 0, f"[ERROR] Group overlap detected: {list(overlap)[:5]}"

    return train_idx, val_idx


def count_unique_bins(samples, indices, root="gorseller"):
    return len(set(get_group_id_from_path(samples[i][0], root=root) for i in indices))


def confusion_metrics(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    eps = 1e-9
    ps = tp / (tp + fp + eps)
    rs = tp / (tp + fn + eps)
    f1s = 2 * ps * rs / (ps + rs + eps)

    ph = tn / (tn + fn + eps)
    rh = tn / (tn + fp + eps)
    f1h = 2 * ph * rh / (ph + rh + eps)

    macro_f1 = (f1s + f1h) / 2.0
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)

    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "acc": acc,
        "precision_scoliosis": ps,
        "recall_scoliosis": rs,
        "f1_scoliosis": f1s,
        "precision_healthy": ph,
        "recall_healthy": rh,
        "f1_healthy": f1h,
        "macro_f1": macro_f1
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds_all, labels_all = [], []
    correct, total = 0, 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        preds = torch.argmax(logits, dim=1)

        preds_all.append(preds.cpu().numpy())
        labels_all.append(y.cpu().numpy())

        correct += (preds == y).sum().item()
        total += y.size(0)

    preds_all = np.concatenate(preds_all) if preds_all else np.array([])
    labels_all = np.concatenate(labels_all) if labels_all else np.array([])
    acc = 100.0 * correct / total if total > 0 else 0.0
    return acc, labels_all, preds_all


@torch.no_grad()
def evaluate_with_threshold(model, loader, device, threshold=0.5):
    model.eval()
    preds_all, labels_all = [], []
    correct, total = 0, 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        scol_prob = probs[:, 1]
        preds = (scol_prob >= threshold).long()

        preds_all.append(preds.cpu().numpy())
        labels_all.append(y.cpu().numpy())

        correct += (preds == y).sum().item()
        total += y.size(0)

    preds_all = np.concatenate(preds_all) if preds_all else np.array([])
    labels_all = np.concatenate(labels_all) if labels_all else np.array([])
    acc = 100.0 * correct / total if total > 0 else 0.0
    return acc, labels_all, preds_all


@torch.no_grad()
def collect_probs_with_paths(model, dataset_val, indices_val, device, batch_size=32):
    model.eval()

    paths = [str(dataset_val.samples[i][0]) for i in indices_val]
    ys = np.array([dataset_val.samples[i][1] for i in indices_val], dtype=np.int64)

    probs_all = []
    for start in range(0, len(indices_val), batch_size):
        batch_ids = indices_val[start:start + batch_size]
        xs = []
        for i in batch_ids:
            x, _ = dataset_val[i]  # augment=False
            xs.append(x)
        x_batch = torch.stack(xs, dim=0).to(device)
        logits = model(x_batch)
        p = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        probs_all.append(p)

    probs = np.concatenate(probs_all, axis=0) if probs_all else np.array([], dtype=np.float32)
    probs = probs.astype(np.float32)
    return paths, ys, probs


def dump_fp_fn(paths, y_true, y_pred, root_for_bin="gorseller", max_items=120):
    fp = [p for p, yt, yp in zip(paths, y_true, y_pred) if yt == 0 and yp == 1]
    fn = [p for p, yt, yp in zip(paths, y_true, y_pred) if yt == 1 and yp == 0]

    safe_print("\n=== FP/FN Path Dump ===")
    safe_print(f"FP count (healthy -> scoliosis): {len(fp)}")
    for i, p in enumerate(fp[:max_items], 1):
        safe_print(f"  FP[{i}] {p}")

    safe_print(f"FN count (scoliosis -> healthy): {len(fn)}")
    for i, p in enumerate(fn[:max_items], 1):
        safe_print(f"  FN[{i}] {p}")

    def bin_id(pth: str):
        return get_group_id_from_path(Path(pth), root=root_for_bin)

    fp_bins = Counter(bin_id(p) for p in fp)
    fn_bins = Counter(bin_id(p) for p in fn)

    safe_print("\n--- FP bins (top 20) ---")
    for b, c in fp_bins.most_common(20):
        safe_print(f"  {b}: {c}")

    safe_print("\n--- FN bins (top 20) ---")
    for b, c in fn_bins.most_common(20):
        safe_print(f"  {b}: {c}")


def make_weighted_sampler(labels_np: np.ndarray):
    counts = np.bincount(labels_np, minlength=2).astype(np.float32)
    w = 1.0 / (counts + 1e-9)
    sample_w = w[labels_np]
    sample_w = torch.tensor(sample_w, dtype=torch.double)
    return WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True), counts


def get_class_weights_from_counts(counts: np.ndarray):
    total = counts.sum()
    w0 = total / (counts[0] + 1e-9)
    w1 = total / (counts[1] + 1e-9)
    w = np.array([w0, w1], dtype=np.float32)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


# =====================
# MAIN
# =====================
def main():
    global ROOT

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=ROOT, help="Train/Val dataset root")
    parser.add_argument("--test_root", type=str, default="", help="Test dataset root (optional)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="Final report threshold: p(scoliosis)>=T => scoliosis")
    args = parser.parse_args()

    ROOT = args.root
    TEST_ROOT = args.test_root.strip()
    THRESH = float(args.threshold)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    safe_print("Device:", device)
    safe_print("ROOT:", ROOT)
    safe_print("TEST_ROOT:", TEST_ROOT if TEST_ROOT else "(skip)")
    safe_print("THRESH:", THRESH)

    set_seed(SEED)

    # Train dataset (augment=True)
    full_dataset = MicroDopplerDataset(ROOT, augment=True)
    n_total = len(full_dataset)
    safe_print(f"{ROOT} icinde {n_total} ornek bulundu.")
    if n_total < 10:
        safe_print("[ERROR] Dataset cok kucuk.")
        return

    labels = [y for _, y in full_dataset.samples]
    count0 = labels.count(0)
    count1 = labels.count(1)
    safe_print(f"Class counts -> healthy(0): {count0}, scoliosis(1): {count1}, total: {n_total}")

    # BIN BAZLI split
    train_idx, val_idx = stratified_group_split(
        full_dataset.samples,
        val_ratio=VAL_RATIO,
        seed=SEED,
        root=ROOT
    )

    safe_print(
        "Unique bins -> train:",
        count_unique_bins(full_dataset.samples, train_idx, root=ROOT),
        "| val:",
        count_unique_bins(full_dataset.samples, val_idx, root=ROOT)
    )

    # Val'de augment olmasin
    full_dataset_val = MicroDopplerDataset(ROOT, augment=False)

    # ordering ayni mi kontrol (val_idx mapping icin kritik)
    assert len(full_dataset.samples) == len(full_dataset_val.samples), "[ERROR] train/val sample sayisi farkli!"
    for i in range(min(50, len(full_dataset.samples))):
        if str(full_dataset.samples[i][0]) != str(full_dataset_val.samples[i][0]):
            safe_print("[WARN] train ve val dataset ordering farkli olabilir. val_idx mapping bozulabilir.")
            safe_print(" train:", full_dataset.samples[i][0])
            safe_print(" val  :", full_dataset_val.samples[i][0])
            break

    train_ds = Subset(full_dataset, train_idx)
    val_ds = Subset(full_dataset_val, val_idx)
    safe_print(f"Split -> train: {len(train_ds)}, val: {len(val_ds)}")

    # Sampler (imbalance)
    train_labels_np = np.array([full_dataset.samples[i][1] for i in train_idx], dtype=np.int64)
    sampler = None
    if USE_SAMPLER:
        sampler, counts = make_weighted_sampler(train_labels_np)
        safe_print(f"[INFO] WeightedRandomSampler enabled. train_counts={counts}")
    else:
        counts = np.bincount(train_labels_np, minlength=2).astype(np.float32)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=0
    )
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Model
    model = MicroDopplerCNN(
        num_classes=NUM_CLASSES,
        pretrained=PRETRAINED,
        freeze_backbone=FREEZE_BACKBONE
    ).to(device)

    # Loss weights (auto)
    class_weights = get_class_weights_from_counts(counts).to(device)

    if USE_FOCAL:
        criterion = FocalLoss(alpha=class_weights, gamma=FOCAL_GAMMA)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)

    safe_print("\nClass Weights:", class_weights.detach().cpu().numpy())

    # Optimizer (backbone/head LR)
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if "backbone" in name and (not name.startswith("backbone.fc.")):
            backbone_params.append(param)
        else:
            head_params.append(param)

    from torch.optim import AdamW
    if len(backbone_params) == 0 or len(head_params) == 0:
        safe_print("[WARN] backbone/head ayirimi bos, tek LR.")
        optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=WEIGHT_DECAY)
    else:
        optimizer = AdamW(
            [
                {"params": backbone_params, "lr": LR_BACKBONE},
                {"params": head_params, "lr": LR_HEAD},
            ],
            weight_decay=WEIGHT_DECAY
        )

    # Scheduler: warmup + cosine
    warmup_epochs = 5

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / float(warmup_epochs)
        t = (epoch - warmup_epochs) / max(1, (EPOCHS - warmup_epochs))
        return 0.5 * (1.0 + np.cos(np.pi * t))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # AMP (new API)
    scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and device == "cuda"))

    best_macro_f1 = -1.0
    best_epoch = -1
    patience_left = PATIENCE

    for epoch in range(EPOCHS):
        model.train()

        # Unfreeze backbone zamani
        if FREEZE_BACKBONE and epoch == UNFREEZE_EPOCH:
            safe_print(f"[INFO] Unfreezing backbone at epoch {epoch+1}")
            model.unfreeze_backbone()

        total_loss = 0.0
        correct_train = 0
        total_train = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)

            if scaler.is_enabled():
                with torch.amp.autocast("cuda", enabled=True):
                    logits = model(x)
                    loss = criterion(logits, y)

                scaler.scale(loss).backward()

                if GRAD_CLIP is not None and GRAD_CLIP > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                if GRAD_CLIP is not None and GRAD_CLIP > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct_train += (preds == y).sum().item()
            total_train += y.size(0)

        scheduler.step()

        train_acc = 100.0 * correct_train / total_train if total_train > 0 else 0.0
        val_acc, y_true, y_pred = evaluate(model, val_loader, device)
        m = confusion_metrics(y_true, y_pred)

        current_lrs = [g["lr"] for g in optimizer.param_groups]

        safe_print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"LR: {[f'{lr:.2e}' for lr in current_lrs]} | "
            f"Loss: {total_loss:.3f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Acc: {val_acc:.2f}% | "
            f"Macro-F1: {m['macro_f1']:.3f} | "
            f"F1_scol: {m['f1_scoliosis']:.3f} | "
            f"Rec_scol: {m['recall_scoliosis']:.3f}"
        )

        if m["macro_f1"] > best_macro_f1 + MIN_DELTA:
            best_macro_f1 = m["macro_f1"]
            best_epoch = epoch + 1
            patience_left = PATIENCE
            torch.save(model.state_dict(), "micro_doppler_cnn_best.pt")
            safe_print(f"[INFO] Best model saved (Epoch {best_epoch}, Macro-F1: {best_macro_f1:.3f})")
        else:
            patience_left -= 1
            if patience_left <= 0:
                safe_print("[INFO] Early stopping (macro-F1 no improvement)")
                break

    torch.save(model.state_dict(), "micro_doppler_cnn_last.pt")
    safe_print("Saved: micro_doppler_cnn_last.pt")
    safe_print("Best : micro_doppler_cnn_best.pt")

    # =====================
    # BEST MODEL RAPOR (argmax + threshold + FP/FN dump)
    # =====================
    best_model = MicroDopplerCNN(
        num_classes=NUM_CLASSES,
        pretrained=False,
        freeze_backbone=False
    ).to(device)

    try:
        state = torch.load("micro_doppler_cnn_best.pt", map_location=device, weights_only=True)
    except TypeError:
        state = torch.load("micro_doppler_cnn_best.pt", map_location=device)

    best_model.load_state_dict(state)
    best_model.eval()

    # VAL argmax
    val_acc, y_true, y_pred = evaluate(best_model, val_loader, device)
    m = confusion_metrics(y_true, y_pred)

    safe_print("\n=== BEST MODEL Validation Summary (argmax) ===")
    safe_print(f"Best Epoch: {best_epoch}")
    safe_print(f"Val Acc: {val_acc:.2f}%")
    safe_print(f"Confusion Matrix (1=scoliosis): TP={m['tp']} TN={m['tn']} FP={m['fp']} FN={m['fn']}")
    safe_print(f"Macro-F1          : {m['macro_f1']:.3f}")
    safe_print(f"Precision(scol)   : {m['precision_scoliosis']:.3f}")
    safe_print(f"Recall(scol)      : {m['recall_scoliosis']:.3f}")
    safe_print(f"F1(scol)          : {m['f1_scoliosis']:.3f}")
    safe_print(f"Precision(healthy): {m['precision_healthy']:.3f}")
    safe_print(f"Recall(healthy)   : {m['recall_healthy']:.3f}")
    safe_print(f"F1(healthy)       : {m['f1_healthy']:.3f}")

    # VAL threshold
    val_acc_t, y_true_t, y_pred_t = evaluate_with_threshold(best_model, val_loader, device, threshold=THRESH)
    mt = confusion_metrics(y_true_t, y_pred_t)

    safe_print(f"\n=== FINAL Validation Summary (threshold={THRESH:.2f}) ===")
    safe_print(f"Val Acc: {val_acc_t:.2f}%")
    safe_print(f"Confusion Matrix (1=scoliosis): TP={mt['tp']} TN={mt['tn']} FP={mt['fp']} FN={mt['fn']}")
    safe_print(f"Macro-F1          : {mt['macro_f1']:.3f}")
    safe_print(f"Precision(scol)   : {mt['precision_scoliosis']:.3f}")
    safe_print(f"Recall(scol)      : {mt['recall_scoliosis']:.3f}")
    safe_print(f"F1(scol)          : {mt['f1_scoliosis']:.3f}")
    safe_print(f"Precision(healthy): {mt['precision_healthy']:.3f}")
    safe_print(f"Recall(healthy)   : {mt['recall_healthy']:.3f}")
    safe_print(f"F1(healthy)       : {mt['f1_healthy']:.3f}")

    # FP/FN dump (VAL)
    paths, ys, pscol = collect_probs_with_paths(best_model, full_dataset_val, val_idx, device, batch_size=32)
    y_pred_thr = (pscol >= THRESH).astype(np.int64)
    dump_fp_fn(paths, ys, y_pred_thr, root_for_bin=ROOT, max_items=200)

    # Threshold sweep (VAL)
    safe_print("\n=== Threshold Sweep (VAL) (p(scoliosis) >= T) ===")
    for t in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        acc_t2, y_true2, y_pred2 = evaluate_with_threshold(best_model, val_loader, device, threshold=t)
        mt2 = confusion_metrics(y_true2, y_pred2)
        safe_print(
            f"T = {t:.2f} | "
            f"Acc: {acc_t2:.2f}% | "
            f"Macro-F1: {mt2['macro_f1']:.3f} | "
            f"Rec_scol: {mt2['recall_scoliosis']:.3f} | "
            f"Prec_scol: {mt2['precision_scoliosis']:.3f}"
        )

    # =====================
    # TEST EVALUATION (optional)
    # =====================
    if TEST_ROOT:
        try:
            test_ds = MicroDopplerDataset(TEST_ROOT, augment=False)
            test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

            test_acc, yt, yp = evaluate(best_model, test_loader, device)
            mt_test = confusion_metrics(yt, yp)

            safe_print("\n=== TEST Summary (argmax) ===")
            safe_print(f"Test Root: {TEST_ROOT}")
            safe_print(f"Test Acc: {test_acc:.2f}%")
            safe_print(f"Confusion Matrix (1=scoliosis): TP={mt_test['tp']} TN={mt_test['tn']} FP={mt_test['fp']} FN={mt_test['fn']}")
            safe_print(f"Macro-F1: {mt_test['macro_f1']:.3f}")
            safe_print(f"F1(scol): {mt_test['f1_scoliosis']:.3f} | Recall(scol): {mt_test['recall_scoliosis']:.3f} | Prec(scol): {mt_test['precision_scoliosis']:.3f}")

            test_acc_t, yt2, yp2 = evaluate_with_threshold(best_model, test_loader, device, threshold=THRESH)
            mt_test2 = confusion_metrics(yt2, yp2)

            safe_print(f"\n=== TEST Summary (threshold={THRESH:.2f}) ===")
            safe_print(f"Test Root: {TEST_ROOT}")
            safe_print(f"Test Acc: {test_acc_t:.2f}%")
            safe_print(f"Confusion Matrix (1=scoliosis): TP={mt_test2['tp']} TN={mt_test2['tn']} FP={mt_test2['fp']} FN={mt_test2['fn']}")
            safe_print(f"Macro-F1: {mt_test2['macro_f1']:.3f}")
            safe_print(f"F1(scol): {mt_test2['f1_scoliosis']:.3f} | Recall(scol): {mt_test2['recall_scoliosis']:.3f} | Prec(scol): {mt_test2['precision_scoliosis']:.3f}")

        except Exception as e:
            safe_print("[WARN] Test evaluation skipped:", e)
    else:
        safe_print("\n[INFO] Test evaluation skipped (no --test_root).")


if __name__ == "__main__":
    main()
