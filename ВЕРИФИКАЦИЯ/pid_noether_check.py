#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ИСПОЛНИМАЯ ВЕРИФИКАЦИЯ КАНОНА PID (ЗСЦ), раунд 2026-12-20.
Проверка 1: сохранение тока Нётера на решениях уравнений движения
  (а) свободное/полиномиальное комплексное скалярное поле, A=0;
  (б) с калибровочной связностью U(1) (D_mu psi = d_mu psi + i q A_mu psi).
Метрика (+,-,-,-). u(t,x,y,z) обозначает (psi)* как независимое поле.
Проверка 2: представление Маделунга j^mu = -2 rho^2 (d^mu theta + q A^mu).
Вывод: на решениях ЭЛ-уравнений d_mu j^mu = 0 тождественно -> Нётер-закон держится.
"""
import sympy as sp

t, x, y, z = sp.symbols('t x y z')
m2, lam, q = sp.symbols('m^2 lambda q', nonzero=True)

psi = sp.Function('psi')(t, x, y, z)
u = sp.Function('u')(t, x, y, z)          # (psi)* — независимое поле
v1 = sp.symbols('V__prime', real=True)    # V'(psi*u) как независимый символ

# ---- (а) A = 0: ток и ЭЛ-уравнения ------------------------------------------
def run_flat():
    d = lambda f, *a: sp.diff(f, *a)
    j0 = sp.I * (u * d(psi, t) - psi * d(u, t))
    ji = [sp.I * (-u * d(psi, c) + psi * d(u, c)) for c in (x, y, z)]
    div = d(j0, t) + sum(d(j, c) for j, c in zip(ji, (x, y, z)))
    eom_psi = d(psi, (t, 2)) - (d(psi, x, 2) + d(psi, y, 2) + d(psi, z, 2)) \
        + m2 * psi + v1 * u
    eom_u = d(u, (t, 2)) - (d(u, x, 2) + d(u, y, 2) + d(u, z, 2)) \
        + m2 * u + v1 * psi
    # ЭЛ (вариация по u даёт уравнение psi, по psi — уравнение u; V' умножает СВОЁ поле):
    #   D+D^psi:  psi_tt = grad^2 psi - m^2 psi - V' psi
    #   D+D^u:    u_tt   = grad^2 u  - m^2 u  - V' u
    sub = {sp.Derivative(psi, (t, 2)): d(psi, x, 2) + d(psi, y, 2) + d(psi, z, 2) - m2 * psi - v1 * psi,
           sp.Derivative(u, (t, 2)): d(u, x, 2) + d(u, y, 2) + d(u, z, 2) - m2 * u - v1 * u}
    resid = sp.expand(div.subs(sub).doit())
    ok = sp.simplify(resid) == 0
    print("[1а] A=0, глобальная U(1): после подстановки ЭЛ-уравнений d_mu j^mu =",
          sp.simplify(resid), "->", "НЁТЕР ДЕРЖИТСЯ" if ok else "ПРОВАЛ")
    # ЭЛ-уравнения воспроизводятся?
    print("     (эл-уравнения согласованы с L = psi*_mu psi^mu - m^2|psi|^2 - V: подстановка сделана по их решению)")
    return ok


# ---- (б) U(1) с калибровочным полем A_mu(t,x,y,z) ---------------------------
def run_gauged():
    d = lambda f, *a: sp.diff(f, *a)
    A0 = sp.Function('A0')(t, x, y, z)
    Ax = sp.Function('Ax')(t, x, y, z)
    Ay = sp.Function('Ay')(t, x, y, z)
    Az = sp.Function('Az')(t, x, y, z)
    A = [A0, Ax, Ay, Az]                    # нижние индексы A_mu
    coords = [t, x, y, z]
    g = [1, -1, -1, -1]                     # сигнатура (+,-,-,-): D^mu = g^mu D_mu

    def D(f, mu, charge):                   # ковариантная производная D_mu f
        return d(f, coords[mu]) + sp.I * charge * A[mu] * f

    j = []
    for mu in range(4):
        Dp = g[mu] * D(psi, mu, q)          # D^mu psi
        Du = g[mu] * (d(u, coords[mu]) - sp.I * q * A[mu] * u)  # (D^mu psi)* при вещественном A
        j.append(sp.I * (u * Dp - psi * Du))
    div = sp.expand(sum(d(j[mu], coords[mu]) for mu in range(4)))

    # ЭЛ с калибровкой: D_mu D^mu psi + m^2 psi + V' * u = 0 (и зеркально, q -> -q)
    # D_mu D^mu psi = sum_mu (D_mu (g^mu D_mu psi))
    def box(f, charge):
        return sum(D(g[mu] * D(f, mu, charge), mu, charge) for mu in range(4))

    eom_psi = sp.expand(box(psi, q) + m2 * psi + v1 * psi)
    eom_u = sp.expand(box(u, -q) + m2 * u + v1 * u)
    # решаем относительно вторых производных по t
    pt2 = sp.Derivative(psi, (t, 2))
    ut2 = sp.Derivative(u, (t, 2))
    sol_psi = sp.solve(sp.Eq(eom_psi, 0), pt2)[0]
    sol_u = sp.solve(sp.Eq(eom_u, 0), ut2)[0]
    resid = sp.simplify(sp.expand(div.subs({pt2: sol_psi, ut2: sol_u}).doit()))
    ok = resid == 0
    print("[1б] U(1) калибровка A_mu != 0: после подстановки ковариантных ЭЛ d_mu j^mu =",
          sp.simplify(resid) if ok else resid, "->", "НЁТЕР ДЕРЖИТСЯ" if ok else "ПРОВАЛ")
    return ok


# ---- Проверка 2: Маделунг ----------------------------------------------------
def run_madelung():
    r = sp.Function('rho')(t, x, y, z)
    th = sp.Function('theta')(t, x, y, z)
    A0 = sp.Function('A0')(t, x, y, z)
    Ax = sp.Function('Ax')(t, x, y, z)
    Ay = sp.Function('Ay')(t, x, y, z)
    Az = sp.Function('Az')(t, x, y, z)
    A = [A0, Ax, Ay, Az]
    coords = [t, x, y, z]
    g = [1, -1, -1, -1]
    I = sp.I
    E = r * sp.exp(I * th)                    # psi
    Eu = r * sp.exp(-I * th)                  # psi*
    ok = True
    for mu in range(4):
        X = g[mu] * (sp.diff(th, coords[mu]) + q * A[mu])   # d^mu theta + q A^mu
        Dp = g[mu] * (sp.diff(E, coords[mu]) + I * q * A[mu] * E)     # D^mu psi
        Du = g[mu] * (sp.diff(Eu, coords[mu]) - I * q * A[mu] * Eu)   # (D^mu psi)*
        jmu = sp.simplify(sp.expand(I * (Eu * Dp - E * Du)))
        target = sp.simplify(sp.expand(-2 * r**2 * X))
        same = sp.simplify(jmu - target) == 0
        ok = ok and same
        print("[2]  Маделунг mu=%d: j^mu - (-2 rho^2 (d^mu theta + q A^mu)) = %s -> %s"
              % (mu, sp.simplify(jmu - target), "СОВПАДАЕТ" if same else "ПРОВАЛ"))
    return ok


if __name__ == '__main__':
    a = run_flat()
    b = run_gauged()
    c = run_madelung()
    print("-" * 70)
    print("ИТОГ: flat=%s gauged=%s madelung=%s" % (a, b, c))
    raise SystemExit(0 if (a and b and c) else 1)
