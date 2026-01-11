# -*- coding: utf-8 -*-
"""
gait_supervised.py
Senin gait_pipeline.py'nin ürettiği 'gait_features.csv' ile
(0=sağlıklı, 1=hasta) RandomForest eğit + test.

Etiket kuralı:
  true_label = 1  (dosya adında 'ebrar' veya 'sağlıksız'/'sagliksiz' varsa)
             = 0  (aksi halde)

Ayrıca yeni .bin'leri test etmek için:
  radar_veri_yeni/ klasörünü senin pipeline ile işleyip
  'gait_features_new.csv' üretir, sonra tahminleri 'gait_predictions_new.csv' yazar.
"""

from pathlib import Path
import contextlib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# ===================== DOSYA ADLARI =====================
FEATURES_CSV = Path("gait_features.csv")          # pipeline çıktısı
MODEL_PATH   = Path("rf_gait_model.pkl")          # model kaydı
NEW_BIN_DIR  = Path("radar_veri_yeni")            # yeni .bin'ler (varsa)
NEW_FEATS    = Path("gait_features_new.csv")      # yeni .bin feature çıktısı
NEW_PREDCSV  = Path("gait_predictions_new.csv")   # yeni .bin tahmin çıktısı
# =======================================================

FEATURE_COLS = [
    "f_peak_hz",
    "harmonic_ratio",
    "doppler_mean_bin",
    "doppler_var_bin",
    "doppler_asym",
    "entropy_mean",
    "entropy_std",
]

def make_labels(df: pd.DataFrame) -> pd.DataFrame:
    name = df["file"].astype(str).str.lower()
    is_ebrar = name.str.contains("ebrar", regex=False)
    is_sag   = name.str.contains("sağlıksız", regex=False) | name.str.contains("sagliksiz", regex=False)
    df = df.copy()
    df["true_label"] = (is_ebrar | is_sag).astype(int)
    # Analiz için (eğitimde kullanılmıyor):
    df["view"] = name.str.contains("yan", regex=False).map({True: "side", False: "frontal_or_other"})
    return df

def train_and_eval(df: pd.DataFrame):
    X = df[FEATURE_COLS].values
    y = df["true_label"].values
    files = df["file"].values

    X_tr, X_te, y_tr, y_te, f_tr, f_te = train_test_split(
        X, y, files, test_size=0.30, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=300, random_state=42)
    clf.fit(X_tr, y_tr)

    y_pr = clf.predict(X_te)

    print("\n=== Sınıflandırma Raporu (Test) ===")
    print(classification_report(y_te, y_pr, target_names=["Saglikli","Hasta"]))
    print("=== Confusion Matrix (Test) ===")
    print(confusion_matrix(y_te, y_pr))

    joblib.dump(clf, MODEL_PATH)
    print(f"[OK] Model kaydedildi: {MODEL_PATH}")

    pd.DataFrame({"file": f_te, "true_label": y_te, "pred_label": y_pr}) \
      .to_csv("gait_supervised_test_results.csv", index=False, encoding="utf-8")
    print("[OK] Test sonuçları: gait_supervised_test_results.csv")
    return clf

def run_pipeline_for_new_bins():
    """
    Senin gait_pipeline.py'ni import edip RADAR_DIR ve OUT_FEATURE_CSV'yi
    geçici olarak 'radar_veri_yeni' ve 'gait_features_new.csv' yaparak main() çağırır.
    Böylece kod kopyalamadan pipeline ile yeni .bin'lerden feature üretmiş oluruz.
    """
    if not NEW_BIN_DIR.exists():
        print("[INFO] 'radar_veri_yeni/' bulunamadı; yeni veri işlenmeyecek.")
        return False

    try:
        import importlib
        gp = importlib.import_module("gait_pipeline")  # senin dosyan
    except Exception as e:
        print(f"[UYARI] gait_pipeline import edilemedi: {e}")
        return False

    # Orijinal değerleri sakla
    with contextlib.ExitStack() as stack:
        # Geçici olarak global değişkenleri değiştir
        orig_radar_dir = getattr(gp, "RADAR_DIR", None)
        orig_out_csv   = getattr(gp, "OUT_FEATURE_CSV", None)

        try:
            gp.RADAR_DIR = NEW_BIN_DIR                 # :contentReference[oaicite:2]{index=2}
            gp.OUT_FEATURE_CSV = NEW_FEATS             # :contentReference[oaicite:3]{index=3}
            gp.main()                                   # mevcut pipeline main'i  (MD + CSV üretir) :contentReference[oaicite:4]{index=4}
        finally:
            # Eski değerleri geri koy
            if orig_radar_dir is not None:
                gp.RADAR_DIR = orig_radar_dir
            if orig_out_csv is not None:
                gp.OUT_FEATURE_CSV = orig_out_csv

    return NEW_FEATS.exists()

def predict_new_bins(clf):
    """
    Eğer radar_veri_yeni/ varsa:
      - pipeline ile gait_features_new.csv üret
      - modeli kullanarak tahmin yap ve gait_predictions_new.csv yaz
    """
    if not run_pipeline_for_new_bins():
        return

    df_new = pd.read_csv(NEW_FEATS)
    if df_new.empty:
        print("[INFO] Yeni feature bulunamadı.")
        return

    Xn = df_new[FEATURE_COLS].values
    pred = clf.predict(Xn)
    proba = clf.predict_proba(Xn)[:, 1]

    out = df_new[["file"]].copy()
    out["pred_label"] = pred
    out["prob_hasta"] = proba
    out.to_csv(NEW_PREDCSV, index=False, encoding="utf-8")
    print(f"[OK] Yeni tahminler: {NEW_PREDCSV}")

if __name__ == "__main__":
    # 1) pipeline çıktısını oku ve etiketle
    df = pd.read_csv(FEATURES_CSV)
    df = make_labels(df)

    # 2) eğit + test
    clf = train_and_eval(df)

    # 3) (opsiyonel) yeni .bin'ler için tahmin
    predict_new_bins(clf)
