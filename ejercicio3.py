import numpy as np
import matplotlib.pyplot as plt

# Parámetros
fs = 1000
T = 1
t = np.linspace(0, T, int(T * fs), endpoint=False)

x = np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * 200 * t)

X_fft = np.fft.fft(x)
frecuencias = np.fft.fftfreq(len(t), 1/fs)

X_fft_filtrada = X_fft.copy()

frecuencia_a_borrar = 50
margen = 2 

indices = np.where(np.abs(np.abs(frecuencias) - frecuencia_a_borrar) < margen)
X_fft_filtrada[indices] = 0

senal_filtrada = np.fft.ifft(X_fft_filtrada).real

n = len(t) // 2
f_pos = frecuencias[:n]
mag_original = np.abs(X_fft[:n]) * 2 / len(t)
mag_filtrada = np.abs(X_fft_filtrada[:n]) * 2 / len(t)

plt.figure(figsize=(10, 10))

plt.subplot(3,1,1)
plt.plot(t, x, label="Original", alpha=0.5)
plt.plot(t, senal_filtrada, label="Filtrada", color='blue')
plt.title("Señal en el tiempo")
plt.legend()
plt.grid(True)

plt.subplot(3,1,2)
plt.stem(f_pos, mag_original, basefmt=" ")
plt.title("Espectro original")
plt.xlim(0, 300)
plt.grid(True)

plt.subplot(3,1,3)
plt.stem(f_pos, mag_filtrada, basefmt=" ")
plt.title("Espectro filtrado (sin 50 Hz)")
plt.xlim(0, 300)
plt.grid(True)

plt.tight_layout()
plt.show()