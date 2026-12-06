import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

M0 = 20.0
A = 2e-7
K0 = 2.5e4
alpha = 0.05
gamma = 1.76e7

HW = 2 * np.pi * alpha * M0

#функция для solve_ivp(ур Слончевского-Уокера)
def sys(t, y, H, K):
    phi, q = y
    d0 = np.sqrt(A / K)
    Q = K / (2 * np.pi * M0**2)

    dphi = (gamma * HW / (1 + alpha**2)) * (H / HW - np.sin(2*phi))
    dq = 4 * np.pi * gamma * M0 * d0 * np.sin(phi) * np.cos(phi) + alpha * dphi * d0 / np.sqrt(1 + np.sin(phi)**2 / Q)

    return [dphi, dq]

t_ns = np.linspace(0, 200, 2000)
t_sec = t_ns * 1e-9

print("Задание 2")
plt.figure(figsize=(12, 5))
H_list = [0.2*HW, 0.6*HW, 0.95*HW]
colors = ['b', 'g', 'r']

for i in range(3):             #цикл, который повторяется 3 раза
    H = H_list[i]
    sol = solve_ivp(sys, [0, t_sec[-1]], [0, 0], args=(H, K0), t_eval=t_sec)    #вместо 200 10^-9 пишем t_sec[-1]

    phi = sol.y[0]
    d0 = np.sqrt(A / K0)
    Q = K0 / (2 * np.pi * M0**2)
    dphi = (gamma * HW / (1 + alpha**2)) * (H / HW - np.sin(2*phi))
    V = 4 * np.pi * gamma * M0 * d0 * np.sin(phi) * np.cos(phi) + alpha * dphi * d0 / np.sqrt(1 + np.sin(phi)**2 / Q)

    plt.subplot(1, 2, 1)
    plt.plot(t_ns, V, color=colors[i], label=f'{H/HW:.2f} H_W')
    plt.subplot(1, 2, 2)
    plt.plot(t_ns, phi, color=colors[i], label=f'{H/HW:.2f} H_W')

plt.subplot(1, 2, 1)
plt.xlabel('Время, нс')
plt.ylabel('Скорость V, см/с')
plt.title('Скорость при H<H_W')
plt.grid(True)
plt.legend()

plt.subplot(1, 2, 2)
plt.xlabel('Время, нс')
plt.ylabel('Угол 𝜙, рад')
plt.title('Угол при H<H_W')
plt.axhline(0.5*np.arcsin(0.95), color='k', linestyle='--')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()

print("Задание 3")
plt.figure(figsize=(15, 4))
H_list2 = [1.5*HW, 3.0*HW]
colors2 = ['m', 'c']

for i in range(2):          #цикл, который повторяется 2 раза
    H = H_list2[i]
    sol = solve_ivp(sys, [0, t_sec[-1]], [0, 0], args=(H, K0), t_eval=t_sec)

    phi = sol.y[0]
    q = sol.y[1]
    d0 = np.sqrt(A / K0)
    Q = K0 / (2 * np.pi * M0**2)
    dphi = (gamma * HW / (1 + alpha**2)) * (H / HW - np.sin(2*phi))
    V = 4 * np.pi * gamma * M0 * d0 * np.sin(phi) * np.cos(phi) + alpha * dphi * d0 / np.sqrt(1 + np.sin(phi)**2 / Q)

    plt.subplot(1, 3, 1)
    plt.plot(t_ns, V, color=colors2[i], label=f'{H/HW:.1f} H_W')
    plt.subplot(1, 3, 2)
    plt.plot(t_ns, q, color=colors2[i], label=f'{H/HW:.1f} H_W')
    plt.subplot(1, 3, 3)
    plt.plot(t_ns, phi, color=colors2[i], label=f'{H/HW:.1f} H_W')

plt.subplot(1, 3, 1)
plt.xlabel('t, нс')
plt.ylabel('V, см/с')
plt.title('Скорость')
plt.grid(True)
plt.legend()

plt.subplot(1, 3, 2)
plt.xlabel('t, нс')
plt.ylabel('q, см')
plt.title('Координата')
plt.grid(True)
plt.legend()

plt.subplot(1, 3, 3)
plt.xlabel('t, нс')
plt.ylabel('𝜙, рад')
plt.title('Угол')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()

print("Задание 4")

def calc_avg_velocity(H, K):
    t_ns, phi, q, V = run_simulation(H, K, t_max_ns=150)   # время в нс переводим обратно в сек для расчета V
    t_s = t_ns * 1e-9

    idx_start = int(len(q) * 0.8)
    return (q[-1] - q[idx_start]) / (t_s[-1] - t_s[idx_start])

#Q > 1
H_arr = np.linspace(0.1, 3.5*H_W, 30)
V_avg_base = [calc_avg_velocity(h, K_base) for h in H_arr]

# 2. Расчет для материала с малой анизотропией (Q < 1)
K_low = 2.0e3
H_arr_low = np.linspace(0.1, 1.5*H_W, 30)
V_avg_low = [calc_avg_velocity(h, K_low) for h in H_arr_low]

#аналитическая кривая по формуле 3
H_norm = H_arr / H_W
V_theory = []
for h_n in H_norm:
    if h_n <= 1:
        V_theory.append(h_n * (np.pi/2))
    else:
        term = h_n + np.sqrt(h_n**2 - 1)
        V_theory.append(2*np.pi*M0*gamma*np.sqrt(A/K_base) * (alpha**2/(1+alpha**2)) * (h_n + (1/alpha**2)/term)) #3

V_W_norm = 6105.0

plt.figure(figsize=(10, 6))
plt.plot(H_arr / H_W, np.array(V_avg_base) / V_W_norm, 'bo-', label='Численный (Q = 10)')
plt.plot(H_arr / H_W, np.array(V_theory) / V_W_norm, 'b--', label='Аналит.кривая по (3)')
plt.plot(H_arr_low / H_W, np.array(V_avg_low) / V_W_norm, 'rs-', label='Численный (K=2*10^3, Q < 1)')

plt.xlabel('H / H_W')
plt.ylabel('Средняя скорость V / V_W')
plt.title('Зависимость средней скорости от поля')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
