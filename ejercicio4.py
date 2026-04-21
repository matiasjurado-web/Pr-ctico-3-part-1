import numpy as np
import matplotlib.pyplot as plt

# Frecuencia de muestreo (BAJA → provoca aliasing)
fs = 500  

# Tiempo
t = np.linspace(0, 1, fs, endpoint=False)

# Señal (250 Hz y 1000 Hz)
x = np.sin(2*np.pi*250*t) + np.sin(2*np.pi*1000*t)

# FFT
N = len(x)
X_fft = np.fft.fft(x)
frecuencias = np.fft.fftfreq(N, 1/fs)

# Parte positiva
n = N // 2
f_pos = frecuencias[:n]
magnitud = np.abs(X_fft[:n]) * 2 / N

# Gráficas
plt.figure(figsize=(10, 6))

# Tiempo
plt.subplot(2,1,1)
plt.plot(t, x)
plt.title("Señal en el tiempo (fs = 500 Hz)")
plt.grid(True)

# Frecuencia
plt.subplot(2,1,2)
plt.stem(f_pos, magnitud, basefmt=" ")
plt.title("Espectro de frecuencia (FFT)")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.xlim(0, 300)
plt.grid(True)

plt.tight_layout()
plt.show()