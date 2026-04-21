import numpy as np
import matplotlib.pyplot as plt

# Frecuencia de muestreo
fs = 1000

# Tiempo
t = np.linspace(0, 1, fs, endpoint=False)

# Frecuencia aleatoria entre 50 y 200 Hz
f_desconocida = np.random.randint(50, 200)
print("Frecuencia real:", f_desconocida, "Hz")

# Señal
x = np.sin(2 * np.pi * f_desconocida * t)

# FFT
N = len(x)
X_fft = np.fft.fft(x)
frecuencias = np.fft.fftfreq(N, 1/fs)

# Parte positiva
n = N // 2
f_pos = frecuencias[:n]
magnitud = np.abs(X_fft[:n]) * 2 / N

# Encontrar frecuencia dominante
indice_max = np.argmax(magnitud)
frecuencia_dominante = f_pos[indice_max]

print("Frecuencia detectada por FFT:", frecuencia_dominante, "Hz")

# Gráficas
plt.figure(figsize=(10,6))

# Tiempo
plt.subplot(2,1,1)
plt.plot(t, x)
plt.title("Señal en el tiempo")
plt.grid(True)

# Frecuencia
plt.subplot(2,1,2)
plt.plot(f_pos, magnitud)
plt.title("Espectro de Frecuencia (FFT)")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.grid(True)

plt.tight_layout()
plt.show()