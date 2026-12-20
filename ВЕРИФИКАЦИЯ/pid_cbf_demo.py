#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ЧИСЛОВОЕ ДЕМО ЧАСТИ VI КАНОНА PID: барьерная функция (CBF) удерживает
состояние в допустимой области при возмущающем номинальном управлении.
Система: x' = u. Номинал тянет в опасную зону; CBF-ограничитель
u >= -alpha(h(x)), alpha(h)=gamma*h, обеспечивает h(x)=x-x_min >= 0.
Канон честно предупреждает (Приложение 1, §21): CBF не гарантия от всех
отказов — здесь показан именно штатный случай прямой инвариантности.
"""
import matplotlib.font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf')
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['Noto Sans SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

x_min, gamma, dt, T = 0.10, 4.0, 0.005, 8.0
n = int(T / dt)

def run(u_nom):
    xs, h = np.empty(n), np.empty(n)
    x = 0.12
    for k in range(n):
        h[k] = x - x_min
        if u_nom is None:                       # без ограничителя
            u = -0.6
        else:                                   # CBF: u >= -gamma*h
            u = max(u_nom, -gamma * h[k])
        x = x + dt * u
        xs[k] = x
    return xs, h

xs_free, h_free = run(None)                     # без ограничения — уходит за границу
xs_cbf, h_cbf = run(-0.6)                       # с CBF-ограничителем

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
tt = np.arange(n) * dt

ax[0].plot(tt, xs_free, lw=1.6, color='#c0392b', label='без ограничителя')
ax[0].axhline(x_min, color='k', ls='--', lw=1, label='граница $x_{min}$')
ax[0].plot(tt, xs_cbf, lw=1.8, color='#1a7f37', label='с CBF-ограничителем')
ax[0].set_xlabel('время, с'); ax[0].set_ylabel('состояние x')
ax[0].set_title('Удержание в допустимой области')
ax[0].legend(loc='lower right', fontsize=9); ax[0].grid(alpha=0.3)

ax[1].plot(tt, h_free, lw=1.6, color='#c0392b', label='h(x) без ограничителя')
ax[1].plot(tt, h_cbf, lw=1.8, color='#1a7f37', label="h(x) с CBF")
ax[1].axhline(0, color='k', ls='--', lw=1)
ax[1].set_xlabel('время, с'); ax[1].set_ylabel('барьер h(x) = x − x_min')
ax[1].set_title('Барьерная функция h(x) ≥ 0')
ax[1].legend(loc='upper right', fontsize=9); ax[1].grid(alpha=0.3)

out = 'cbf_demo.png'
fig.savefig(out, dpi=140)

print("БЕЗ ОГРАНИЧИТЕЛЯ: min h(x) = %.4f (граница нарушена: %s)"
      % (h_free.min(), h_free.min() < 0))
print("С CBF:            min h(x) = %.6f (граница нарушена: %s)"
      % (h_cbf.min(), h_cbf.min() < 0))
assert h_cbf.min() >= 0, "CBF не удержал состояние — провал"
assert h_free.min() < 0, "номинал не нарушил границу — демо не показательно"
print("ДЕМО ИСПОЛНЕНО: прямая инвариантность допустимой области подтверждена числом.")
