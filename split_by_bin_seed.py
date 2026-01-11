import argparse
import os
import shutil
from pathlib import Path
import random
import csv

def list_bins(src_root: Path):
    """
    src_root/
      healthy/<bin>/*.png
      scoliosis/<bin>/*.png

    return:
      bins = [(label_name, bin_name, bin_path)]
    """
    bins = []
    for label_name in ["healthy", "scoliosis"]:
        label_dir = src_root / label_name
        if not label_dir.exists():
            continue
        for bin_dir in sorted([p for p in label_dir.iterdir() if p.is_dir()]):
            bins.append((label_name, bin_dir.name, bin_dir))
    return bins

def count_md_images(bin_dir: Path):
    return len(list(bin_dir.glob("md_*.png")))

import os
import stat
import time
import shutil

def _handle_remove_readonly(func, path, exc_info):
    """
    shutil.rmtree onerror callback:
    - Readonly attribute varsa kaldırıp tekrar dene.
    """
    try:
        os.chmod(path, stat.S_IWRITE)
    except Exception:
        pass
    try:
        func(path)
    except Exception:
        pass

def safe_rmtree(p, retries=8, delay=0.25):
    """
    Windows'ta OneDrive/Explorer/AV kilidi yüzünden rmtree bazen WinError 5 verir.
    Retry + readonly fix ile daha stabil siler.
    """
    if not p:
        return
    if not os.path.exists(p):
        return

    last_err = None
    for i in range(retries):
        try:
            shutil.rmtree(p, onerror=_handle_remove_readonly)
            return
        except PermissionError as e:
            last_err = e
            time.sleep(delay * (i + 1))  # progressive backoff
        except OSError as e:
            # bazen WinError 145 (dir not empty) gibi şeyler olur -> retry
            last_err = e
            time.sleep(delay * (i + 1))

    # Son bir deneme: isim değiştir -> sonra sil
    try:
        tmp = p + f"__DELETING_{int(time.time())}"
        os.rename(p, tmp)
        shutil.rmtree(tmp, onerror=_handle_remove_readonly)
        return
    except Exception as e:
        last_err = e

    raise last_err


def copy_bin(bin_src: Path, bin_dst: Path, only_md=True):
    bin_dst.mkdir(parents=True, exist_ok=True)
    # sadece md_*.png kopyala (RD/AD varsa taşımayalım)
    if only_md:
        for f in bin_src.glob("md_*.png"):
            shutil.copy2(f, bin_dst / f.name)
    else:
        for f in bin_src.glob("*"):
            if f.is_file():
                shutil.copy2(f, bin_dst / f.name)

def stratified_split_bins(bins, test_ratio=0.2, seed=42):
    """
    bins: [(label_name, bin_name, bin_path)]
    Stratified by label_name (healthy/scoliosis), group unit = bin.

    return:
      trainval_bins, test_bins
    """
    rng = random.Random(seed)

    by_label = {"healthy": [], "scoliosis": []}
    for item in bins:
        by_label[item[0]].append(item)

    # shuffle each label separately
    for k in by_label:
        rng.shuffle(by_label[k])

    test_bins = []
    trainval_bins = []
    for label, lst in by_label.items():
        if len(lst) == 0:
            continue
        n_test = int(round(len(lst) * test_ratio))
        n_test = max(1, n_test) if len(lst) > 1 else 0  # tek bin varsa test yapma
        # güvenlik: test çok büyümesin
        n_test = min(n_test, len(lst) - 1) if len(lst) > 1 else 0

        test_part = lst[:n_test]
        train_part = lst[n_test:]

        test_bins.extend(test_part)
        trainval_bins.extend(train_part)

    # karıştır (opsiyonel ama rapor/manifest için ok)
    rng.shuffle(test_bins)
    rng.shuffle(trainval_bins)
    return trainval_bins, test_bins

def write_manifest_csv(out_csv: Path, rows):
    """
    rows: list of dict
    """
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    keys = ["split", "label", "bin_name", "src_path", "dst_path", "md_count"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})

def main():
    ap = argparse.ArgumentParser(
        description="BIN-bazli, stratified trainval/test split (kopyalama) - Micro-Doppler PNG dataset"
    )
    ap.add_argument("--src", type=str, default="gorseller", help="Kaynak dataset root")
    ap.add_argument("--out_base", type=str, default=".", help="Cikti root (klasorler buraya yazilir)")
    ap.add_argument("--seed", type=int, default=42, help="Rastgelelik seed")
    ap.add_argument("--test_ratio", type=float, default=0.2, help="Test BIN orani (0-1)")
    ap.add_argument("--only_md", action="store_true", help="Sadece md_*.png kopyala (onerilir)")
    ap.add_argument("--overwrite", action="store_true", help="Ayni cikti klasorleri varsa silip yeniden olustur")
    args = ap.parse_args()

    src_root = Path(args.src)
    out_base = Path(args.out_base)

    if not src_root.exists():
        raise FileNotFoundError(f"[HATA] src bulunamadi: {src_root.resolve()}")

    # output folders
    trainval_root = out_base / f"gorseller_trainval_seed{args.seed}"
    test_root     = out_base / f"gorseller_test_seed{args.seed}"
    manifest_csv  = out_base / f"split_manifest_seed{args.seed}.csv"

    if args.overwrite:
        safe_rmtree(trainval_root)
        safe_rmtree(test_root)

    # list bins
    bins = list_bins(src_root)
    if len(bins) == 0:
        raise RuntimeError("[HATA] hic bin bulunamadi. Beklenen: gorseller/healthy/* ve gorseller/scoliosis/*")

    # stratified split
    trainval_bins, test_bins = stratified_split_bins(bins, test_ratio=args.test_ratio, seed=args.seed)

    # summary
    def summarize(lst):
        h = sum(1 for x in lst if x[0] == "healthy")
        s = sum(1 for x in lst if x[0] == "scoliosis")
        return h, s, len(lst)

    h_tr, s_tr, n_tr = summarize(trainval_bins)
    h_te, s_te, n_te = summarize(test_bins)

    print("========================================")
    print("SRC:", src_root.resolve())
    print("SEED:", args.seed, "| test_ratio:", args.test_ratio)
    print("TRAINVAL bins:", n_tr, f"(healthy={h_tr}, scoliosis={s_tr})")
    print("TEST bins    :", n_te, f"(healthy={h_te}, scoliosis={s_te})")
    print("OUT TRAINVAL :", trainval_root.resolve())
    print("OUT TEST     :", test_root.resolve())
    print("MANIFEST     :", manifest_csv.resolve())
    print("========================================")

    trainval_root.mkdir(parents=True, exist_ok=True)
    test_root.mkdir(parents=True, exist_ok=True)

    manifest_rows = []

    # copy trainval
    for label, bin_name, bin_path in trainval_bins:
        dst = trainval_root / label / bin_name
        md_count = count_md_images(bin_path)
        copy_bin(bin_path, dst, only_md=args.only_md)
        manifest_rows.append({
            "split": "trainval",
            "label": label,
            "bin_name": bin_name,
            "src_path": str(bin_path),
            "dst_path": str(dst),
            "md_count": md_count
        })

    # copy test
    for label, bin_name, bin_path in test_bins:
        dst = test_root / label / bin_name
        md_count = count_md_images(bin_path)
        copy_bin(bin_path, dst, only_md=args.only_md)
        manifest_rows.append({
            "split": "test",
            "label": label,
            "bin_name": bin_name,
            "src_path": str(bin_path),
            "dst_path": str(dst),
            "md_count": md_count
        })

    write_manifest_csv(manifest_csv, manifest_rows)

    # Sanity checks: overlap yok mu?
    tr_ids = set(f"{x[0]}/{x[1]}" for x in trainval_bins)
    te_ids = set(f"{x[0]}/{x[1]}" for x in test_bins)
    overlap = tr_ids & te_ids
    print("[CHECK] overlap bins:", len(overlap))
    if len(overlap) > 0:
        print("[WARN] overlap found (should be 0). Example:", list(overlap)[:5])

    print("[OK] Split + copy bitti.")

if __name__ == "__main__":
    main()
