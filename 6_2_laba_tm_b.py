import numpy as np
import matplotlib.pyplot as plt

a = 0.05
w = 1
gamma = 1
M = 1

H = np.linspace(0, 2, 1000)       #H₀
w0 = gamma * H

D = (w0**2 - (1 + a**2)*w**2)**2 + (2*a*w*w0)**2

# Компоненты восприимчивости
x1 = gamma*M*w0*(w0**2 - (1+a**2)*w**2) / D
x2 = a*gamma*M*w*(w0**2 + (1+a**2)*w**2) / D

xa1 = gamma*M*w*(w0**2 - (1+a**2)*w**2) / D
xa2 = 2*a*gamma*M*w**2*w0 / D

plt.figure(figsize=(10, 6))

plt.plot(H, x1, label="χ'")
plt.plot(H, x2, label="χ''")
plt.plot(H, xa1, label="χa'")
plt.plot(H, xa2, label="χa''")

plt.xlabel("H₀/H_рез")
plt.ylabel("Восприимчивость")
plt.title("ФМР с учётом диссипации")

plt.grid()
plt.legend()
plt.show()