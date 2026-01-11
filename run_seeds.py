import argparse
import subprocess
import sys
import re
import csv
from pathlib import Path

def run_cmd(cmd, cwd=None):
    print("\n>>> RUN:", " ".join(cmd))
    p = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    print(p.stdout)
    return p.returncode, p.stdout

def parse_test_metrics(log_text: str):
    """
    Senin train çıktın şu formatta:
    === TEST Summary (threshold=0.45) ===
    Test Acc: 91.67%
    Confusion Matrix ... TP=11 TN=33 FP=0 FN=4
    Macro-F1: 0.895
    F1(scol): 0.846 | Recall(scol): 0.733 | Prec(scol): 1.000

    Bunları çekiyoruz.
    """
    out = {}

    # threshold satırı (son görüneni al)
    m = None
    for mm in re.finditer(r"=== TEST Summary \(threshold=([0-9.]+)\) ===", log_text):
        m = mm
    if not m:
        return None  # test yok / parse edemedik
    out["threshold"] = float(m.group(1))

    # Test Acc
    m2 = re.search(r"Test Acc:\s*([0-9.]+)%", log_text[m.start():])
    if m2:
        out["test_acc"] = float(m2.group(1))

    # Confusion
    m3 = re.search(r"TP=(\d+)\s+TN=(\d+)\s+FP=(\d+)\s+FN=(\d+)", log_text[m.start():])
    if m3:
        out["TP"] = int(m3.group(1))
        out["TN"] = int(m3.group(2))
        out["FP"] = int(m3.group(3))
        out["FN"] = int(m3.group(4))

    # Macro-F1
    m4 = re.search(r"Macro-F1:\s*([0-9.]+)", log_text[m.start():])
    if m4:
        out["macro_f1"] = float(m4.group(1))

    # F1/Recall/Prec scol
    m5 = re.search(r"F1\(scol\):\s*([0-9.]+)\s*\|\s*Recall\(scol\):\s*([0-9.]+)\s*\|\s*Prec\(scol\):\s*([0-9.]+)", log_text[m.start():])
    if m5:
        out["f1_scol"] = float(m5.group(1))
        out["rec_scol"] = float(m5.group(2))
        out["prec_scol"] = float(m5.group(3))

    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="11,23,37,42,99",
                    help="comma-separated seeds, e.g. 11,23,37,42,99")
    ap.add_argument("--src", type=str, default="gorseller", help="original dataset root")
    ap.add_argument("--test_ratio", type=float, default=0.20)
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--python", type=str, default=sys.executable, help="python exe")
    ap.add_argument("--split_script", type=str, default="split_by_bin_seed.py")
    ap.add_argument("--train_script", type=str, default="train_md_cnn.py")
    ap.add_argument("--out_csv", type=str, default="results_seeds.csv")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    out_csv = Path(args.out_csv)

    rows = []
    for seed in seeds:
        # 1) split
        split_cmd = [
            args.python, args.split_script,
            "--src", args.src,
            "--seed", str(seed),
            "--test_ratio", str(args.test_ratio),
            "--only_md",
        ]
        if args.overwrite:
            split_cmd.append("--overwrite")

        rc, log1 = run_cmd(split_cmd)
        if rc != 0:
            print(f"[FAIL] split seed={seed}")
            rows.append({"seed": seed, "status": "split_fail"})
            continue

        trainval_root = f"gorseller_trainval_seed{seed}"
        test_root = f"gorseller_test_seed{seed}"

        # 2) train + test
        train_cmd = [
            args.python, args.train_script,
            "--root", trainval_root,
            "--test_root", test_root,
            "--threshold", str(args.threshold)
        ]
        rc2, log2 = run_cmd(train_cmd)
        if rc2 != 0:
            print(f"[FAIL] train seed={seed}")
            rows.append({"seed": seed, "status": "train_fail"})
            continue

        metrics = parse_test_metrics(log2)
        if not metrics:
            rows.append({"seed": seed, "status": "no_test_metrics"})
            continue

        row = {"seed": seed, "status": "ok"}
        row.update(metrics)
        rows.append(row)

    # write csv
    keys = set()
    for r in rows:
        keys |= set(r.keys())
    keys = ["seed", "status"] + sorted([k for k in keys if k not in ("seed", "status")])

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})

    print("\n[OK] wrote:", out_csv.resolve())

if __name__ == "__main__":
    main()
