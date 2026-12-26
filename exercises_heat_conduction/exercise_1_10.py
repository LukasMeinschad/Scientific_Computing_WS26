"""
(1.10) Implement the implicit Euler scheme using your own implementation of the
Thomas algorithm.

In every time step we solve the tridiagonal system A u = f
for the interior points u = (T_1^{n+1}, ..., T_{N-1}^{n+1}):

A = [a_1, b_1, 0,   ...,     0  ]
    [b_1, a_2, b_2, ...,     0  ]
    [0,   b_2, a_3, ...,     0  ]
    ...
    [0,   ...,      b_{n-1}, a_n]

where a_i = 1 + 2 * Delta t / Delta x^2 and b_i = - Delta t / Delta x^2
and f = T^n + Delta t / Delta x^2 * (350, 0, ..., 0, 250)

Forward sweep
c_i = a_i - b_{i-1}^2 / c_{i-1},         c_1 = a_1, i >= 2
g_i = f_i - b_{i-1} / c_{i-1} * g_{i-1}, g_1 = f_1, i >= 2

Backward sweep
u_i = (g_i - b_i * u_{i+1}) / c_i,       u_n = g_n / c_n, i <= n-1

This only needs O(n) operations, compared to O(n^3) for a full LU decomposition.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from timeit import repeat

T_LEFT = 350.0
T_RIGHT = 250.0

# All figures are saved in plots/ next to this script
PLOT_DIR = Path(__file__).resolve().parent / "plots"


def analytical_solution(t, x):
    """Analytical solution T(t,x), t = 0 gives the initial values"""
    return 350.0 - 100.0 * x + 200.0 * np.sin(np.pi * x) * np.exp(-np.pi**2 * t)


def thomas_algorithm(a, b, f):
    """
    Solve the symmetric tridiagonal system A u = f

    a: diagonal of A (length n)
    b: off-diagonal of A (length n-1)
    f: right-hand side (length n)
    """
    n = len(f)
    c, g, u = np.zeros(n), np.zeros(n), np.zeros(n)

    # Forward sweep
    c[0] = a[0]
    g[0] = f[0]
    for i in range(1, n):
        c[i] = a[i] - b[i-1]**2 / c[i-1]
        g[i] = f[i] - b[i-1] / c[i-1] * g[i-1]

    # Backward sweep
    u[-1] = g[-1] / c[-1]
    for i in range(n - 2, -1, -1):
        u[i] = (g[i] - b[i] * u[i+1]) / c[i]
    return u


def implicit_euler(x, delta_t, n_steps):
    """Implicit euler method, returns the temperatures at all time steps"""
    coefficient = delta_t / (x[1] - x[0])**2
    n = len(x) - 2  # Number of interior points
    a = np.full(n, 1.0 + 2.0 * coefficient)
    b = np.full(n - 1, -coefficient)

    T = [analytical_solution(0.0, x)]
    for _ in range(n_steps):
        f = T[-1][1:-1].copy()
        # Move the known boundary values to the right-hand side
        f[0] += coefficient * T_LEFT
        f[-1] += coefficient * T_RIGHT
        T.append(np.concatenate(([T_LEFT], thomas_algorithm(a, b, f), [T_RIGHT])))
    return T


def test_thomas_algorithm():
    """Compare the Thomas algorithm with numpy.linalg.solve"""
    a = np.array([4.0, 5.0, 6.0, 7.0])
    b = np.array([-1.0, -2.0, -3.0])
    f = np.array([1.0, 2.0, 3.0, 4.0])
    A = np.diag(a) + np.diag(b, k=1) + np.diag(b, k=-1)
    difference = np.max(np.abs(thomas_algorithm(a, b, f) - np.linalg.solve(A, f)))
    print(f"Maximum difference to numpy.linalg.solve: {difference:.1e}")


def plot_time_evolution(delta_t=0.001):
    """Compare the implicit euler method with the analytical solution"""
    x = np.linspace(0.0, 1.0, 15)
    x_fine = np.linspace(0.0, 1.0, 200)
    T = implicit_euler(x, delta_t, n_steps=500)

    steps = [0, 20, 50, 100, 200, 500]
    colors = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(steps)))
    fig, ax = plt.subplots(figsize=(10, 6))
    for n, color in zip(steps, colors):
        ax.plot(x_fine, analytical_solution(n * delta_t, x_fine), color=color,
                label=f"t = {n * delta_t:.2f}")
        ax.plot(x, T[n], "o", color=color)
    ax.set(title="Implicit Euler with the Thomas Algorithm\n"
                 f"(lines: analytical, markers: numerical with delta_t = {delta_t})",
           xlabel="Position (x)", ylabel="Temperature (T)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "implicit_euler_thomas_algorithm.png", dpi=300)
    plt.close(fig)

def plot_speed_comparison():
    """ 
    Run and time of one linear solver for different system sizes
    """
    sizes = [10, 30, 100, 300, 1000, 3000]
    times_thomas, times_numpy = [], []
    for n in sizes:
        a, b, f = np.full(n, 3.0), np.full(n - 1, -1.0), np.ones(n)
        A = np.diag(a) + np.diag(b, k=1) + np.diag(b, k=-1)
        # Best of 5 runs, to reduce the influence of other programs
        times_thomas.append(min(repeat(lambda: thomas_algorithm(a, b, f), number=1, repeat=5)))
        times_numpy.append(min(repeat(lambda: np.linalg.solve(A, f), number=1, repeat=5)))
        print(f"n = {n}: Thomas {times_thomas[-1]:.1e} s, numpy {times_numpy[-1]:.1e} s")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.loglog(sizes, times_thomas, "o-", label="Thomas algorithm")
    ax.loglog(sizes, times_numpy, "o-", label="numpy.linalg.solve (full matrix)")
    ax.set(title="Run Time of one Linear Solve", xlabel="System size n", ylabel="Time (s)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "thomas_speed_comparison.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    test_thomas_algorithm()
    plot_time_evolution()
    plot_speed_comparison()

