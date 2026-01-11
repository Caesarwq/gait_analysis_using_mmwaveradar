# -*- coding: utf-8 -*-
"""
gait_predict_from_csv.py
- rf_gait_model.pkl modelini yükler
- (varsa) gait_features_new.csv, yoksa gait_features.csv dosyasından tahmin üretir
- Sonucu gait_predictions.csv olarak yazar
Kullanım:
  1) python gait_supervised.py  (modeli kaydeder)
  2) python gait_predict_from_csv.py
"""

from pathlib import Path
import pandas as pd
import joblib

MODEL_PATH = Path("rf_gait_model.pkl")
CANDIDATES = [Path("gait_features_new.csv"), Path("gait_features.csv")]
OUT_CSV    = Path("gait_predictions.csv")

FEATURE_COLS = [
    "f_peak_hz","harmonic_ratio","doppler_mean_bin",
    "doppler_var_bin","doppler_asym","entropy_mean","entropy_std",
]

if __name__ == "__main__":
    if not MODEL_PATH.exists():
        raise SystemExit("[HATA] rf_gait_model.pkl yok. Önce 'python gait_supervised.py' çalıştırın.")

    # Hangi özellik CSV'si mevcutsa onu kullan
    in_csv = None
    for p in CANDIDATES:
        if p.exists():
            in_csv = p
            break
    if in_csv is None:
        raise SystemExit("[HATA] gait_features.csv bulunamadı. Önce 'python gait_pipeline.py' çalıştırın.")

    df = pd.read_csv(in_csv)
    if df.empty:
        raise SystemExit(f"[HATA] {in_csv} boş görünüyor.")

    # Modeli yükle ve tahmin et
    clf = joblib.load(MODEL_PATH)
    X = df[FEATURE_COLS].values
    pred  = clf.predict(X)
    proba = clf.predict_proba(X)[:, 1]  # 1 = hasta olasılığı

    out = df[["file"]].copy()
    out["pred_label"] = pred
    out["prob_hasta"] = proba
    out.to_csv(OUT_CSV, index=False, encoding="utf-8")
    print(f"[OK] Tahminler yazıldı: {OUT_CSV}  (girdi: {in_csv})")
