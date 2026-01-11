import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ================= KULLANICI AYARLARI =================

# .bin dosyalarının olduğu klasör (gait_pipeline.py ile aynı klasördeki "radar_veri")
RADAR_DIR = Path("radar_veri")

# Çıktılar
OUT_MD_IMG_DIR = Path("gorseller")
OUT_FEATURE_CSV = Path("gait_features.csv")

# Radar parametreleri
NUM_RX = 4
NUM_TX = 2              # 2 TX açık dedin
NUM_ADC_SAMPLES = 256
NUM_FRAMES_PER_FILE = 640
FRAME_PERIOD_MS = 40.0  # mmWave Studio'daki Periodicity(ms)
FRAME_RATE_HZ = 1000.0 / FRAME_PERIOD_MS

# ======================================================

# mmwave modülü, gait_pipeline.py ile AYNI klasördeki "mmwave" klasöründen gelecek
from mmwave.dataloader import DCA1000
import mmwave.dsp as dsp


def load_adc_cube(bin_path: Path):
    """
    .bin -> (num_frames, num_chirps, NUM_RX, NUM_ADC_SAMPLES) complex küp
    """
    raw = np.fromfile(bin_path, dtype=np.uint16) 
    total_ints = raw.size

    # Bu kaydın frame başına kaç int16 içerdiğini dosya boyutundan bul
    ints_per_frame = total_ints // NUM_FRAMES_PER_FILE
    if ints_per_frame * NUM_FRAMES_PER_FILE != total_ints:
        print(f"[UYARI] {bin_path.name}: tam bölünmüyor, artan kısmı atıyorum.")
        total_ints = ints_per_frame * NUM_FRAMES_PER_FILE
        raw = raw[:total_ints]

    # organize() için: len(frame) = 2 * num_chirps * NUM_RX * NUM_ADC_SAMPLES
    denom = 2 * NUM_RX * NUM_ADC_SAMPLES
    if ints_per_frame % denom != 0:
        raise ValueError(
            f"{bin_path.name}: ints_per_frame={ints_per_frame}, "
            f"2*RX*samples={denom} ile tam bölünmüyor, parametreler uyuşmuyor."
        )
    num_chirps = ints_per_frame // denom
    print(f"{bin_path.name}: frames={NUM_FRAMES_PER_FILE}, chirps/frame={num_chirps}")

    raw_frames = raw.reshape(NUM_FRAMES_PER_FILE, ints_per_frame)

    adc_cube = np.empty(
        (NUM_FRAMES_PER_FILE, num_chirps, NUM_RX, NUM_ADC_SAMPLES),
        dtype=np.complex64,
    )

    for i in range(NUM_FRAMES_PER_FILE):
        adc_cube[i] = DCA1000.organize(
            raw_frames[i],
            num_chirps=num_chirps,
            num_rx=NUM_RX,
            num_samples=NUM_ADC_SAMPLES,
        )


    return adc_cube, num_chirps

def compute_range_doppler(frame, num_chirps):
    """
    frame: (num_chirps, RX, samples)
    dönen: RD_map (range_bins, doppler_bins)
    """
    # Range FFT
    range_fft = dsp.range_processing(
        frame,
        window_type_1d='hann',
        axis=-1
    )

    # Doppler FFT + antenna combining
    RD_map, _ = dsp.doppler_processing(
        range_fft,
        num_tx_antennas=NUM_TX,
        clutter_removal_enabled=True,
        interleaved=True,
        window_type_2d='hann',
        accumulate=True,  # antenleri topla = RD çıkar
    )

    return RD_map

def compute_angle_doppler(frame, num_chirps):
    """
    frame: (num_chirps, RX, samples)
    dönen: (range_bins, doppler_bins, angle_bins)
    """
    # 1) RANGE FFT
    range_fft = dsp.range_processing(frame, axis=-1)

    # 2) DOPPLER FFT (antenleri AYRI bırakıyoruz)
    det_matrix, azimuth_fft = dsp.doppler_processing(
        range_fft,
        num_tx_antennas=NUM_TX,
        interleaved=True,
        clutter_removal_enabled=False,
        window_type_2d='hann',
        accumulate=False
    )

    # azimuth_fft shape = (range_bins, doppler_bins, virtual_antennas)
    range_bins, doppler_bins, virt_ant = azimuth_fft.shape

    # 3) AoA için FFT → angle spectrum
    # angle_bins = virt_ant kadar FFT çözünürlüğü
    angle_bins = virt_ant

    AD_map = np.zeros((range_bins, doppler_bins, angle_bins))

    for r in range(range_bins):
        for d in range(doppler_bins):
            antenna_vector = azimuth_fft[r, d, :]   # shape: (4,)
            angle_spectrum = np.abs(
                np.fft.fftshift(
                    np.fft.fft(antenna_vector, n=angle_bins)
                )
            )
            AD_map[r, d, :] = angle_spectrum

    return AD_map




def compute_micro_doppler(adc_cube, num_chirps, range_gate=None, clutter_removal=True):
    """
    adc_cube: (frames, chirps, RX, samples)
    return: MD (frames, doppler_bins)
    """
    num_frames = adc_cube.shape[0]
    md_list = []

    for f in range(num_frames):
        frame = adc_cube[f]

        range_fft = dsp.range_processing(frame, window_type_1d=None, axis=-1)

        det_matrix, _ = dsp.doppler_processing(
            range_fft,
            num_tx_antennas=NUM_TX,
            clutter_removal_enabled=clutter_removal,  # <-- ON
            interleaved=True,
            window_type_2d=None,
            accumulate=True,
        )

        if range_gate is not None:
            r0, r1 = range_gate
            det_matrix = det_matrix[r0:r1]

        doppler_energy = det_matrix.sum(axis=0)
        md_list.append(doppler_energy)

    MD = np.stack(md_list, axis=0)
    MD = np.log1p(MD)
    MD = MD - MD.min()
    return MD



def gait_features_from_md(MD, frame_rate=FRAME_RATE_HZ):
    """
    MD: (T, V) micro-doppler matrisi
    """
    T, V = MD.shape

    # Zaman boyunca toplam enerji
    E_t = MD.sum(axis=1)
    E_t = E_t - E_t.mean()

    # Kadans (step frequency)
    Ef = np.abs(np.fft.rfft(E_t))
    freqs = np.fft.rfftfreq(T, d=1.0 / frame_rate)

    # 0.4–3 Hz aralığında en güçlü tepeden kadans
    mask = (freqs >= 0.4) & (freqs <= 3.0)
    if not np.any(mask):
        f_peak = 0.0
        harmonic_ratio = 0.0
    else:
        Ef_band = Ef[mask]
        freqs_band = freqs[mask]
        idx_peak = np.argmax(Ef_band)
        f_peak = float(freqs_band[idx_peak])
        peak_val = Ef_band[idx_peak]
        Ef_band2 = Ef_band.copy()
        Ef_band2[idx_peak] = 0
        second_val = Ef_band2.max()
        harmonic_ratio = float(second_val / (peak_val + 1e-9))

    # Doppler ekseni (0 merkezli gibi davranalım)
    doppler_bins = np.arange(V) - V // 2
    doppler_energy = MD.mean(axis=0)
    doppler_energy = doppler_energy / (doppler_energy.sum() + 1e-9)

    mean_bin = float((doppler_bins * doppler_energy).sum())
    var_bin = float(((doppler_bins - mean_bin) ** 2 * doppler_energy).sum())

    pos_energy = doppler_energy[doppler_bins > 0].sum()
    neg_energy = doppler_energy[doppler_bins < 0].sum()
    asym = float((pos_energy - neg_energy) / (pos_energy + neg_energy + 1e-9))

    # Doppler entropisi (zaman boyunca)
    eps = 1e-9
    p = MD / (MD.sum(axis=1, keepdims=True) + eps)
    entropy_t = -(p * np.log(p + eps)).sum(axis=1)
    H_mean = float(entropy_t.mean())
    H_std = float(entropy_t.std())

    return {
        "f_peak_hz": f_peak,
        "harmonic_ratio": harmonic_ratio,
        "doppler_mean_bin": mean_bin,
        "doppler_var_bin": var_bin,
        "doppler_asym": asym,
        "entropy_mean": H_mean,
        "entropy_std": H_std,
    }


def save_rd_images(RD_tensor, out_dir):
    """
    RD_tensor: (frames, range, doppler)
    """
    os.makedirs(out_dir, exist_ok=True)

    # 1) Average RD
    RD_avg = RD_tensor.mean(axis=0)

    plt.figure(figsize=(8, 5))
    plt.imshow(RD_avg, aspect="auto", origin="lower")
    plt.title("Average Range-Doppler Map")
    plt.xlabel("Doppler Bins")
    plt.ylabel("Range Bins")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "RD_average.png"), dpi=150)
    plt.close()

    # 2) Mid frame RD
    mid = RD_tensor.shape[0] // 2
    plt.figure(figsize=(8, 5))
    plt.imshow(RD_tensor[mid], aspect="auto", origin="lower")
    plt.title(f"RD Map - Frame {mid}")
    plt.xlabel("Doppler Bins")
    plt.ylabel("Range Bins")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"RD_frame_{mid}.png"), dpi=150)
    plt.close()


def save_ad_images(AD_tensor, out_dir):
    """
    AD_tensor: (frames, range, doppler, angle)
    """
    os.makedirs(out_dir, exist_ok=True)

    frame_id = AD_tensor.shape[0] // 2
    AD_frame = AD_tensor[frame_id]  # (range, doppler, angle)

    # En enerjik range binini bul
    energy = AD_frame.sum(axis=(1,2))
    best_r = int(np.argmax(energy))

    AD_slice = AD_frame[best_r]  # (doppler, angle)

    plt.figure(figsize=(8,5))
    plt.imshow(AD_slice.T, aspect="auto", origin="lower")
    plt.title(f"Angle-Doppler Slice - Frame {frame_id} - Range {best_r}")
    plt.xlabel("Doppler Bins")
    plt.ylabel("Angle Bins")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"AD_slice_frame_{frame_id}.png"), dpi=150)
    plt.close()


def fix_length(MD, target_len):
    """
    MD: (T, Doppler)
    target_len: istenen frame sayısı
    """
    T, V = MD.shape

    if T == target_len:
        return MD

    if T > target_len:
        start = (T - target_len) // 2
        return MD[start:start + target_len]

    # T < target_len → pad
    pad_before = (target_len - T) // 2
    pad_after = target_len - T - pad_before

    return np.pad(
        MD,
        ((pad_before, pad_after), (0, 0)),
        mode="constant"
    )

def normalize_01(MD, eps=1e-9):
    MD = MD - MD.min()
    MD = MD / (MD.max() + eps)
    return MD


def split_md_equal_frames(MD, n_parts):
    T = MD.shape[0]
    if n_parts <= 1:
        return [MD]
    win = T // n_parts
    segments = []
    for i in range(n_parts):
        s = i * win
        e = (i + 1) * win if i < n_parts - 1 else T  # son parça kalan her şey
        segments.append(MD[s:e])
    return segments



def pick_window_sec(MD_T, frame_rate_hz, want_parts=2):
    """
    MD_T: MD'nin frame sayisi
    want_parts: 2 veya 3 (hedef parca sayisi)
    return: (duration_sec, window_sec)
    """
    duration_sec = MD_T / float(frame_rate_hz)
    window_sec = duration_sec / float(want_parts)
    return duration_sec, window_sec



def save_md_segments_clean(
    MD,
    out_dir,
    target_T=256,
    target_V=128,
    dc_width=3,
    prefix="md"
):
    out_dir.mkdir(parents=True, exist_ok=True)

    duration_sec = MD.shape[0] / float(FRAME_RATE_HZ)
    n_parts = choose_n_parts(duration_sec)

    segments = split_md_equal_frames(MD, n_parts=n_parts)

    print(f"[INFO] Split -> duration={duration_sec:.2f}s | n_parts={n_parts} | samples={len(segments)}")

    for i, seg in enumerate(segments):
        seg = crop_or_pad_doppler(seg, target_V=target_V)
        seg = dc_inpaint(seg, width=dc_width)
        seg = fix_length(seg, target_T)
        seg = normalize_01(seg)

        plt.figure(figsize=(6,4))
        plt.imshow(seg.T, aspect="auto", origin="lower")
        plt.axis("off")
        plt.tight_layout(pad=0)
        plt.savefig(out_dir / f"{prefix}_{i}.png", dpi=150)
        plt.close()



def dc_inpaint(MD, width=3):
    """
    DC bandini sifirlamak yerine komsulardan doldurur (inpaint).
    MD: (T, V)
    width: merkezin iki yaninda kac kolon etkilensin
    """
    x = MD.copy()
    T, V = x.shape
    c = V // 2

    l0 = max(0, c - width)
    r1 = min(V, c + width + 1)

    left_ref  = max(0, l0 - 1)
    right_ref = min(V - 1, r1)

    # her satir icin sol ve sag komsudan lineer doldurma
    for t in range(T):
        a = x[t, left_ref]
        b = x[t, right_ref]
        if r1 - l0 > 1:
            x[t, l0:r1] = np.linspace(a, b, r1 - l0)
        else:
            x[t, l0:r1] = (a + b) / 2.0

    return x


def crop_or_pad_doppler(MD, target_V=128):
    """
    Doppler eksenini merkeze gore crop/pad yapip sabit V yapar.
    """
    T, V = MD.shape
    c = V // 2
    half = target_V // 2

    start = c - half
    end   = start + target_V

    if start >= 0 and end <= V:
        return MD[:, start:end]

    # pad gerekiyorsa
    out = np.zeros((T, target_V), dtype=MD.dtype)
    src_s = max(0, start)
    src_e = min(V, end)

    dst_s = max(0, -start)
    dst_e = dst_s + (src_e - src_s)

    out[:, dst_s:dst_e] = MD[:, src_s:src_e]
    return out

def choose_n_parts(duration_sec):
    if duration_sec >= 18.0:
        return 3
    elif duration_sec >= 10.0:
        return 2
    else:
        return 1



def main():
    rows = []

    if not RADAR_DIR.exists():
        print(f"[HATA] radar_veri klasörü bulunamadı: {RADAR_DIR.resolve()}")
        return
    
    OUT_MD_IMG_DIR.mkdir(parents=True, exist_ok=True)


    for bin_path in RADAR_DIR.rglob("*.bin"):
        print(f"\n=== İşleniyor: {bin_path.name} ===")

        label = bin_path.parent.name.lower()   # 'healthy' veya 'scoliosis'

        
        img_dir = OUT_MD_IMG_DIR / label / bin_path.stem

        if (img_dir / "md_0.png").exists():
            print("... atlanıyor")
            continue


        adc_cube, num_chirps = load_adc_cube(bin_path)

        # === RANGE–DOPPLER ÇIKARMA ===
        RD_list = []
        for f in range(NUM_FRAMES_PER_FILE):
            RD_map = compute_range_doppler(adc_cube[f], num_chirps)
            RD_list.append(RD_map)

        RD_tensor = np.stack(RD_list, axis=0)  # (frames, range, doppler)

        # Kaydetmek istersen:
  #      np.save(img_dir / f"{bin_path.stem}_range_doppler.npy", RD_tensor)

        # === ANGLE–DOPPLER ÇIKARMA ===
        AD_list = []
        for f in range(NUM_FRAMES_PER_FILE):
            AD_map = compute_angle_doppler(adc_cube[f], num_chirps)
            AD_list.append(AD_map)

        AD_tensor = np.stack(AD_list, axis=0)  # (frames, range, doppler, angle)

        # Kaydetmek istersen:
 ##       np.save(img_dir / f"{bin_path.stem}_angle_doppler.npy", AD_tensor)


        # Şimdilik tüm range'i kullanıyoruz (istersen range_gate verebiliriz)
        MD = compute_micro_doppler(adc_cube, num_chirps, clutter_removal=True)

        img_dir = OUT_MD_IMG_DIR / label / bin_path.stem
        img_dir.mkdir(parents=True, exist_ok=True)

        save_md_segments_clean(
            MD,
            img_dir,
            target_T=256,
            target_V=128,
            dc_width=3
        )

        print(f"[DEBUG] MD_T={MD.shape[0]} | frame_rate={FRAME_RATE_HZ:.2f}Hz | duration={MD.shape[0]/FRAME_RATE_HZ:.2f}s")


#     save_md_image(MD, img_dir / "micro_doppler.png")
        save_rd_images(RD_tensor, img_dir)
        save_ad_images(AD_tensor, img_dir)

        # Feature
        feats = gait_features_from_md(MD)
        feats["file"] = bin_path.name
        rows.append(feats)

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(OUT_FEATURE_CSV, index=False, encoding="utf-8")
        print(f"\n[OK] Feature'lar kaydedildi: {OUT_FEATURE_CSV}")
        print(f"[OK] Micro-doppler görselleri: {OUT_MD_IMG_DIR}")
    else:
        print("[UYARI] radar_veri klasöründe .bin dosyası yok.")


if __name__ == "__main__":
    main()
