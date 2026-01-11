import numpy as np
import matplotlib.pyplot as plt

# RD dosyasını yükle
RD = np.load("md_gorseller/busra_16_range_doppler.npy")  
# RD.shape = (640, 256, 128)

print("RD tensor shape:", RD.shape)

# 1) Tek frame görüntüleme (örnek: frame 300)
frame_id = 300
plt.figure(figsize=(8, 5))
plt.imshow(RD[frame_id], aspect="auto", origin="lower")
plt.title(f"Range-Doppler Map - Frame {frame_id}")
plt.xlabel("Doppler Bins")
plt.ylabel("Range Bins")
plt.colorbar()
plt.show()

# 2) Ortalama RD (tüm yürüyüş boyunca)
RD_avg = RD.mean(axis=0)
plt.figure(figsize=(8, 5))
plt.imshow(RD_avg, aspect="auto", origin="lower")
plt.title("Average Range-Doppler Map")
plt.xlabel("Doppler Bins")
plt.ylabel("Range Bins")
plt.colorbar()
plt.show()
