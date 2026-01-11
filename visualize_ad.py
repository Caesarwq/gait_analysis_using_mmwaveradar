import numpy as np
import matplotlib.pyplot as plt

AD = np.load("md_gorseller/busra_16_angle_doppler.npy")
# AD.shape = (640, 256, 128, 4)

print("AD tensor shape:", AD.shape)

frame_id = 300
AD_frame = AD[frame_id]  # (256, 128, 4)

# 1) Enerjisi en yüksek range binini bul
energy_per_range = AD_frame.sum(axis=(1, 2))
best_range = np.argmax(energy_per_range)
print("Peak range bin:", best_range)

# 2) Bu range için Angle-Doppler görüntüsü
AD_slice = AD_frame[best_range]  # (doppler, angle_bins)

plt.figure(figsize=(8, 5))
plt.imshow(AD_slice.T, aspect="auto", origin="lower")
plt.title(f"Angle-Doppler Map - Frame {frame_id} - Range {best_range}")
plt.xlabel("Doppler Bins")
plt.ylabel("Angle Bins (virtual antenna FFT)")
plt.colorbar()
plt.show()
