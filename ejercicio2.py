import numpy as np
import matplotlib.pyplot as plt

fs = 1000

t = np.linspace(0, 1, fs, endpoint=False)

# Señal con ruido (60 Hz)
x = np.sin(2*np.pi*60*t) + 0.5*np.random.randn(len(t))

N = len(x)
X_fft = np.fft.fft(x)
frecuencias = np.fft.fftfreq(N, 1/fs)

n_mitad = N // 2
f_positivas = frecuencias[:n_mitad]
magnitud = np.abs(X_fft[:n_mitad]) * 2 / N

plt.figure(figsize=(10, 8))

plt.subplot(2,1,1)
plt.plot(t, x, color='blue')
plt.title("Señal con ruido (60 Hz)")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(2,1,2)
plt.plot(f_positivas, magnitud, color='red')
plt.title("Espectro de Frecuencia (FFT)")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.xlim(0, 150)
plt.grid(True)

plt.tight_layout()
plt.show()
