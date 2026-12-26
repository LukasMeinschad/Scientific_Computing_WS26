"""
(1.12) Implement the explicit Euler scheme for the two-dimensional heat equation.

partial_t T = partial_xx T + partial_yy T

Explicit Euler Scheme:
T_ij^{n+1} = T_ij^n + Delta t / Delta x^2 * (T_{i+1,j}^n - 2 T_ij^n + T_{i-1,j}^n)
                    + Delta t / Delta y^2 * (T_{i,j+1}^n - 2 T_ij^n + T_{i,j-1}^n)

CFL condition in two dimensions:
Delta t * (1 / Delta x^2 + 1 / Delta y^2) <= 1/2

Initial Values and Dirichlet Boundary Conditions:
+ T(0,x,y) = 350 - 100x + 200sin(pi x)sin(pi y)
+ T(t,x,y) = 350 - 100x on all four edges

Analytical solution (see analytical_solution_1_12.md):
T(t,x,y) = 350 - 100x + 200sin(pi x)sin(pi y) exp(-2 pi^2 t)
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

DELTA_T = 0.0001
PLOT_STEPS = [0, 100, 300, 1000]

# Array index [i, j] belongs to the point (x_i, y_j)
x = np.linspace(0.0, 1.0, 41)
y = np.linspace(0.0, 1.0, 41)
X, Y = np.meshgrid(x, y, indexing="ij")

# All figures are saved in plots/ next to this script
PLOT_DIR = Path(__file__).resolve().parent / "plots"


def analytical_solution(t):
    """Analytical solution T(t,x,y), t = 0 gives the initial values"""
    u = 200.0 * np.sin(np.pi * X) * np.sin(np.pi * Y) * np.exp(-2.0 * np.pi**2 * t)
    return 350.0 - 100.0 * X + u


def explicit_euler_2d(initial_values, delta_t, n_steps):
    """
    Solve the two-dimensional heat equation using the explicit euler method

    The boundary values are taken from initial_values and stay constant.
    Returns the temperatures at all time steps
    """
    rx = delta_t / (x[1] - x[0])**2
    ry = delta_t / (y[1] - y[0])**2

    T = [initial_values]
    for _ in range(n_steps):
        T_old, T_new = T[-1], T[-1].copy()
        # Slice 1:-1 contains all values except the boundary values
        T_new[1:-1, 1:-1] += (
            rx * (T_old[2:, 1:-1] - 2.0 * T_old[1:-1, 1:-1] + T_old[:-2, 1:-1])
            + ry * (T_old[1:-1, 2:] - 2.0 * T_old[1:-1, 1:-1] + T_old[1:-1, :-2])
        )
        T.append(T_new)
    return T


def plot_heatmaps(T):
    """Temperature distribution at different times, with the same color scale"""
    fig, axes = plt.subplots(1, len(PLOT_STEPS), figsize=(16, 4), layout="constrained")
    for ax, n in zip(axes, PLOT_STEPS):
        # imshow expects [row, column] = [y, x], so we have to transpose
        image = ax.imshow(T[n].T, extent=[0, 1, 0, 1], origin="lower", cmap="inferno",
                          vmin=T[0].min(), vmax=T[0].max())
        ax.set(title=f"t = {n * DELTA_T:.2f}", xlabel="x", ylabel="y")
    fig.colorbar(image, ax=axes, label="Temperature (T)")
    fig.savefig(PLOT_DIR / "heat_2d_heatmaps.png", dpi=300)
    plt.close(fig)


def plot_surfaces(T):
    """Initial and final temperature distribution as 3D surface"""
    limits = T[0].min(), T[0].max()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), subplot_kw={"projection": "3d"})
    for ax, n in zip(axes, [PLOT_STEPS[0], PLOT_STEPS[-1]]):
        ax.plot_surface(X, Y, T[n], cmap="inferno", vmin=limits[0], vmax=limits[1])
        ax.set(title=f"t = {n * DELTA_T:.2f}", xlabel="x", ylabel="y",
               zlabel="Temperature (T)", zlim=limits)
    fig.savefig(PLOT_DIR / "heat_2d_surfaces.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    T = explicit_euler_2d(analytical_solution(0.0), DELTA_T, PLOT_STEPS[-1])
    for n in PLOT_STEPS:
        error = np.max(np.abs(T[n] - analytical_solution(n * DELTA_T)))
        print(f"t = {n * DELTA_T:.2f}: maximum error {error:.3f}")
    plot_heatmaps(T)
    plot_surfaces(T)
