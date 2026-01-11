# -*- coding: utf-8 -*-
"""
gait_anomaly.py
- gait_features.csv üzerinde IsolationForest ile anomali skoru hesaplar
- Sonuç: gait_anomaly_results.csv
"""

from pathlib import Path
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURES_CSV = Path("gait_features.csv")
OUT_CSV = Path("gait_anomaly_results.csv")

FEATURE_COLS = [
    "f_peak_hz","harmonic_ratio","doppler_mean_bin",
    "doppler_var_bin","doppler_asym","entropy_mean","entropy_std",
]

if __name__ == "__main__":
    if not FEATURES_CSV.exists():
        raise SystemExit("[HATA] gait_features.csv yok. Önce 'python gait_pipeline.py' çalıştırın.")

    df = pd.read_csv(FEATURES_CSV)
    if df.empty:
        raise SystemExit("[HATA] gait_features.csv boş görünüyor.")

    X = df[FEATURE_COLS].values
    iso = IsolationForest(n_estimators=200, contamination=0.15, random_state=42)
    iso.fit(X)
    score = -iso.decision_function(X)           # daha büyük = daha anormal
    pred  = (iso.predict(X) == -1).astype(int)  # -1 anomali

    out = df[["file"]].copy()
    out["anomaly_score"] = score
    out["predicted_label"] = pred
    out.sort_values("anomaly_score", ascending=False, inplace=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8")
    print(f"[OK] {OUT_CSV} yazıldı. İlk 5:")
    print(out.head(5))
