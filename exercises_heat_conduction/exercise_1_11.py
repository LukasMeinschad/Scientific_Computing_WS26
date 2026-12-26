"""
(1.11) Implement the implicit Euler centered difference scheme for the configuration of
exercise (1.5). Use scipy.linalg.solve and scipy.linalg.solve_banded to solve the
linear system. Compare the run time for these two implementations with the
explicit Euler scheme.

Explicit Euler (only stable for Delta t <= 1/2 Delta x^2):
T_i^{n+1} = T_i^n + Delta t / Delta x^2 * (T_{i+1}^n - 2 T_i^n + T_{i-1}^n)

Implicit Euler (stable for any Delta t):
T_i^{n+1} = T_i^n + Delta t / Delta x^2 * (T_{i+1}^{n+1} - 2 T_i^{n+1} + T_{i-1}^{n+1})

Linear Algebra

(I - Delta t / Delta x^2 * A) T^{n+1} = T^n + F

with
A = [-2  1  0 ...  0]          F = Delta t / Delta x^2 * [350, 0, ..., 0, 250]
    [ 1 -2  1 ...  0]
    [ ...           ]
    [ 0 ...  0  1 -2]

Cost per time step for N grid points:
+ explicit Euler:  O(N)
+ solve:           O(N^3), LU decomposition of the full matrix
+ solve_banded:    O(N), only uses the three diagonals
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve, solve_banded

T_LEFT = 350.0
T_RIGHT = 250.0
T_END = 0.1
DELTA_T = 0.001  # Time step of the implicit methods

# All figures are saved in plots/ next to this script
PLOT_DIR = Path(__file__).resolve().parent / "plots"


def analytical_solution(t, x):
    """Analytical solution T(t,x), t = 0 gives the initial values"""
    return 350.0 - 100.0 * x + 200.0 * np.sin(np.pi * x) * np.exp(-np.pi**2 * t)


def explicit_euler(x):
    """Explicit euler method, returns the temperature at T_END"""
    # For fine grids the CFL condition forces us to take smaller time steps
    n_steps = round(T_END / min(DELTA_T, 0.4 * (x[1] - x[0])**2))
    coefficient = T_END / n_steps / (x[1] - x[0])**2
    T = analytical_solution(0.0, x)
    for _ in range(n_steps):
        T[1:-1] += coefficient * (T[2:] - 2.0 * T[1:-1] + T[:-2])
    return T


def implicit_euler(x, banded):
    """Implicit euler method, returns the temperature at T_END"""
    coefficient = DELTA_T / (x[1] - x[0])**2
    n = len(x) - 2  # Number of interior points
    F = np.zeros(n)
    F[0], F[-1] = coefficient * T_LEFT, coefficient * T_RIGHT

    if banded:
        # Rows: upper, main and lower diagonal of the matrix
        M = np.full((3, n), -coefficient)
        M[1] = 1.0 + 2.0 * coefficient
    else:
        A = -2.0 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
        M = np.eye(n) - coefficient * A

    T = analytical_solution(0.0, x)
    for _ in range(round(T_END / DELTA_T)):
        if banded:
            T[1:-1] = solve_banded((1, 1), M, T[1:-1] + F)
        else:
            # assume_a = "gen" uses a solver with no particular matrix structure
            T[1:-1] = solve(M, T[1:-1] + F, assume_a="gen")
    return T


METHODS = {
    "Explicit Euler": explicit_euler,
    "Implicit Euler (solve)": lambda x: implicit_euler(x, banded=False),
    "Implicit Euler (solve_banded)": lambda x: implicit_euler(x, banded=True),
}


def plot_solutions():
    """Compare all methods with the analytical solution"""
    x = np.linspace(0.0, 1.0, 15)
    fig, ax = plt.subplots(figsize=(10, 6))
    for (name, method), style in zip(METHODS.items(), ["o", "s", "x"]):
        T = method(x)
        error = np.max(np.abs(T - analytical_solution(T_END, x)))
        ax.plot(x, T, style, fillstyle="none", markersize=8,
                label=f"{name}, maximum error {error:.2f}")
    ax.plot(x, analytical_solution(T_END, x), color="black", linewidth=1, label="analytical")
    ax.set(title=f"Temperature Distribution at t = {T_END}",
           xlabel="Position (x)", ylabel="Temperature (T)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "implicit_euler_solve_comparison.png", dpi=300)
    plt.close(fig)


def plot_run_time():
    """Run time of all methods up to T_END for different numbers of grid points"""
    grid_sizes = [15, 50, 100, 200, 500, 1000]
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, method in METHODS.items():
        run_times = []
        for n_points in grid_sizes:
            x = np.linspace(0.0, 1.0, n_points)
            start = perf_counter()
            method(x)
            run_times.append(perf_counter() - start)
            print(f"{name}, N = {n_points}: {run_times[-1]:.4f} s")
        ax.loglog(grid_sizes, run_times, "o-", label=name)
    ax.set(title=f"Run Time up to t = {T_END}", xlabel="Number of grid points",
           ylabel="Run time (s)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "implicit_explicit_run_time.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    plot_solutions()
    plot_run_time()
