"""
(1.9) Implement the implicit Euler scheme and demonstrate that it is able to take much
larger time steps ∆t compared to the explicit Euler scheme. You can use
scipy.linalg.solve to solve the resulting linear system

Explicit Scheme (only stable for Delta t <= 1/2 Delta x^2)
T_i^{n+1} = T_i^n + Delta t / Delta x^2 * (T_{i+1}^n - 2 * T_i^n + T_{i-1}^n)

Implicit Scheme (stable for any Delta t)
T_i^{n+1} = T_i^n + Delta t / Delta x^2 * (T_{i+1}^{n+1} - 2 * T_i^{n+1} + T_{i-1}^{n+1})

where
- T_i^n is the temperature at position i and time n
- Delta t is the time step
- Delta x is the spatial step

The implicit scheme is a linear system for the interior points T_1, ..., T_{N-1}:
(I - Delta t / Delta x^2 * A) T^{n+1} = T^n + F

- A is the tridiagonal matrix with -2 on the diagonal and 1 next to it
- F = Delta t / Delta x^2 * (350, 0, ..., 0, 250) contains the boundary values
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve

T_LEFT = 350.0
T_RIGHT = 250.0
x = np.linspace(0.0, 1.0, 15)
DELTA_X = x[1] - x[0]

# All figures are saved in plots/ next to this script
PLOT_DIR = Path(__file__).resolve().parent / "plots"


def analytical_solution(t):
    """Analytical solution T(t,x), t = 0 gives the initial values"""
    return 350.0 - 100.0 * x + 200.0 * np.sin(np.pi * x) * np.exp(-np.pi**2 * t)


def explicit_euler(delta_t, t_end):
    """Explicit euler method, returns the temperatures at all time steps"""
    coefficient = delta_t / DELTA_X**2
    T = [analytical_solution(0.0)]
    for _ in range(round(t_end / delta_t)):
        T_new = T[-1].copy()
        T_new[1:-1] += coefficient * (T[-1][2:] - 2.0 * T[-1][1:-1] + T[-1][:-2])
        T.append(T_new)
    return T


def implicit_euler(delta_t, t_end):
    """Implicit euler method, returns the temperatures at all time steps"""
    coefficient = delta_t / DELTA_X**2
    n = len(x) - 2  # Number of interior points
    A = -2.0 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    M = np.eye(n) - coefficient * A
    F = np.zeros(n)
    F[0] = coefficient * T_LEFT
    F[-1] = coefficient * T_RIGHT

    T = [analytical_solution(0.0)]
    for _ in range(round(t_end / delta_t)):
        T_new = T[-1].copy()
        T_new[1:-1] = solve(M, T[-1][1:-1] + F)
        T.append(T_new)
    return T


def plot_profiles(ax, curves, title):
    """Plot temperature distributions, curves contains pairs (label, values)"""
    for label, values in curves:
        ax.plot(x, values, "o-", markersize=4, label=label)
    ax.set(title=title, xlabel="Position (x)", ylabel="Temperature (T)")
    ax.grid(alpha=0.3)


def plot_time_evolution():
    """Both methods at the same times, with a 10 times larger implicit time step"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, method, delta_t in [(axes[0], explicit_euler, 0.002),
                                (axes[1], implicit_euler, 0.02)]:
        T = method(delta_t, t_end=0.2)
        curves = [(f"t = {t}", T[round(t / delta_t)]) for t in [0.0, 0.02, 0.04, 0.1, 0.2]]
        plot_profiles(ax, curves, f"{method.__name__}, delta_t = {delta_t}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "implicit_explicit_time_evolution.png", dpi=300)
    plt.close(fig)


def plot_time_steps(t_end=0.2):
    """Both methods at t_end for different time steps"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, method, time_steps in [(axes[0], explicit_euler, [0.002, 0.004]),
                                   (axes[1], implicit_euler, [0.002, 0.004, 0.02, 0.1])]:
        curves = [(f"delta_t = {dt}", method(dt, t_end)[-1]) for dt in time_steps]
        plot_profiles(ax, curves, f"{method.__name__} at t = {t_end}")
        ax.plot(x, analytical_solution(t_end), "--", color="black", label="analytical")
        ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "implicit_explicit_time_steps.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    plot_time_evolution()
    plot_time_steps()
