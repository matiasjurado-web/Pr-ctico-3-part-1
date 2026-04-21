import numpy as np 
import matplotlib.pyplot as plt

fs = 1000 

t = np.linspace(0, 1, fs, endpoint=False)

# Señal del ejercicio (40 Hz)
x = np.sin(2*np.pi*40*t)

# FFT
N = len(x)
X_fft = np.fft.fft(x)
frecuencias = np.fft.fftfreq(N, 1/fs)

n_mitad = N // 2
f_positivas = frecuencias[:n_mitad]
magnitud = np.abs(X_fft[:n_mitad]) * 2 / N

# Gráficas
plt.figure(figsize=(10, 6))

plt.subplot(2,1,1)
plt.plot(t, x, color='blue')
plt.title("Señal en el tiempo (40 Hz)")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)

# FFT
plt.subplot(2,1,2)
plt.stem(f_positivas, magnitud, linefmt='green', markerfmt='go', basefmt=" ")
plt.title("Espectro de Frecuencia (FFT)")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.xlim(0, 100)  # para ver bien el pico en 40 Hz
plt.grid(True)

plt.tight_layout()
plt.show()
