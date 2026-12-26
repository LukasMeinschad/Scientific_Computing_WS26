"""
(1.14) Implement the ADI scheme for the two-dimensional heat equation and compare its
performance to the explicit Euler scheme.

ADI (Alternating Direction Implicit) Scheme:
Step 1: implicit in x-direction, one tridiagonal system for each j
T_ij^*     = T_ij^n + Delta t / Delta x^2 * (T_{i+1,j}^* - 2 T_ij^* + T_{i-1,j}^*)

Step 2: implicit in y-direction, one tridiagonal system for each i
T_ij^{n+1} = T_ij^* + Delta t / Delta y^2 * (T_{i,j+1}^{n+1} - 2 T_ij^{n+1} + T_{i,j-1}^{n+1})

The tridiagonal systems are solved with the Thomas algorithm of exercise (1.10).
One time step needs O(N) operations for N grid points, the same as explicit Euler,
but ADI is stable for any Delta t. Explicit Euler has to satisfy the CFL condition
Delta t * (1 / Delta x^2 + 1 / Delta y^2) <= 1/2

We use the configuration of exercise (1.12) with the analytical solution
T(t,x,y) = 350 - 100x + 200sin(pi x)sin(pi y) exp(-2 pi^2 t)
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

T_END = 0.1

# All figures are saved in plots/ next to this script
PLOT_DIR = Path(__file__).resolve().parent / "plots"


def analytical_solution(t, n_points):
    """Analytical solution on a grid with n_points x n_points, index [i, j] = (x_i, y_j)"""
    x = np.linspace(0.0, 1.0, n_points)
    X, Y = np.meshgrid(x, x, indexing="ij")
    u = 200.0 * np.sin(np.pi * X) * np.sin(np.pi * Y) * np.exp(-2.0 * np.pi**2 * t)
    return 350.0 - 100.0 * X + u


def explicit_euler(n_points, delta_t):
    """Explicit euler method, returns the temperature at T_END"""
    r = delta_t * (n_points - 1)**2  # Delta t / Delta x^2 with Delta x = Delta y
    T = analytical_solution(0.0, n_points)
    for _ in range(round(T_END / delta_t)):
        T[1:-1, 1:-1] += r * (T[2:, 1:-1] + T[:-2, 1:-1] + T[1:-1, 2:] + T[1:-1, :-2]
                              - 4.0 * T[1:-1, 1:-1])
    return T


def thomas_algorithm(a, b, f):
    """
    Solve the tridiagonal system A u = f with a on the diagonal and b next to it

    Every column of f is a separate right-hand side, all are solved at once
    """
    n = len(f)
    c, g, u = np.zeros(n), np.zeros_like(f), np.zeros_like(f)

    # Forward sweep
    c[0], g[0] = a, f[0]
    for i in range(1, n):
        c[i] = a - b**2 / c[i-1]
        g[i] = f[i] - b / c[i-1] * g[i-1]

    # Backward sweep
    u[-1] = g[-1] / c[-1]
    for i in range(n - 2, -1, -1):
        u[i] = (g[i] - b * u[i+1]) / c[i]
    return u


def implicit_step(T, r):
    """One implicit euler step in the direction of the first index"""
    f = T[1:-1, 1:-1].copy()
    # Move the known boundary values to the right-hand side
    f[0] += r * T[0, 1:-1]
    f[-1] += r * T[-1, 1:-1]
    T_new = T.copy()
    T_new[1:-1, 1:-1] = thomas_algorithm(1.0 + 2.0 * r, -r, f)
    return T_new


def adi(n_points, delta_t):
    """ADI scheme, returns the temperature at T_END"""
    r = delta_t * (n_points - 1)**2
    T = analytical_solution(0.0, n_points)
    for _ in range(round(T_END / delta_t)):
        T_star = implicit_step(T, r)      # Step 1: x-direction
        T = implicit_step(T_star.T, r).T  # Step 2: y-direction
    return T


def plot_stability(n_points=41):
    """Compare both methods for small and large time steps"""
    exact = analytical_solution(T_END, n_points)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for ax, (name, method, delta_t) in zip(axes, [("Explicit Euler", explicit_euler, 0.0001),
                                                  ("Explicit Euler", explicit_euler, 0.01),
                                                  ("ADI", adi, 0.01)]):
        T = method(n_points, delta_t)
        error = np.max(np.abs(T - exact))
        # imshow expects [row, column] = [y, x], so we have to transpose
        image = ax.imshow(T.T, extent=[0, 1, 0, 1], origin="lower", cmap="inferno",
                          vmin=250.0, vmax=350.0)
        ax.set(title=f"{name}, delta_t = {delta_t}\nmaximum error {error:.2g}",
               xlabel="x", ylabel="y")
    fig.colorbar(image, ax=axes, label=f"Temperature (T) at t = {T_END}")
    fig.savefig(PLOT_DIR / "adi_stability.png", dpi=300)
    plt.close(fig)


def plot_run_time():
    """Run time of both methods up to T_END for different grids"""
    grid_sizes = [21, 41, 81, 161, 241]
    run_times = {"Explicit Euler (largest stable delta_t)": [], "ADI (delta_t = 0.001)": []}
    for n_points in grid_sizes:
        # 0.25 * Delta x^2 is the CFL limit
        for times, method, delta_t in zip(run_times.values(), [explicit_euler, adi],
                                          [0.25 / (n_points - 1)**2, 0.001]):
            start = perf_counter()
            T = method(n_points, delta_t)
            times.append(perf_counter() - start)
            error = np.max(np.abs(T - analytical_solution(T_END, n_points)))
            print(f"{method.__name__}, {n_points} x {n_points}: {round(T_END / delta_t)} steps, "
                  f"{times[-1]:.3f} s, maximum error {error:.3f}")

    fig, ax = plt.subplots(figsize=(10, 6))
    for name, times in run_times.items():
        ax.loglog(grid_sizes, times, "o-", label=name)
    ax.set(title=f"Run Time up to t = {T_END}", ylabel="Run time (s)",
           xlabel="Number of grid points in each direction")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "adi_run_time.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    plot_stability()
    plot_run_time()
