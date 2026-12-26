"""
(1.13) Consider the two-dimensional heat equation with initial value
u_0(x,y) = x^2 + y^2 on the domain [0,1] x [0,1]. The boundary conditions

+ u(t,0,y) = y^2,  u(t,1,y) = 1 + y^2
+ u(t,x,0) = x^2,  u(t,x,1) = 1 + x^2

are imposed. Plot the result at different times. How does the equilibrium look
like? Experiment with different initial values.

Explicit Euler Scheme:
u_ij^{n+1} = u_ij^n + Delta t / Delta x^2 * (u_{i+1,j}^n - 2 u_ij^n + u_{i-1,j}^n)
                    + Delta t / Delta y^2 * (u_{i,j+1}^n - 2 u_ij^n + u_{i,j-1}^n)

CFL condition in two dimensions:
Delta t * (1 / Delta x^2 + 1 / Delta y^2) <= 1/2

The equilibrium solves partial_xx u + partial_yy u = 0 with the same boundary
conditions. It only depends on the boundary and not on the initial value.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

DELTA_T = 0.00025
N_STEPS = 4000  # Up to t = 1, where the equilibrium is reached

# Array index [i, j] belongs to the point (x_i, y_j)
x = np.linspace(0.0, 1.0, 31)
y = np.linspace(0.0, 1.0, 31)
X, Y = np.meshgrid(x, y, indexing="ij")

# All figures are saved in plots/ next to this script
PLOT_DIR = Path(__file__).resolve().parent / "plots"


def explicit_euler_2d(initial_values):
    """
    Solve the two-dimensional heat equation using the explicit euler method

    Returns the solution at all time steps, the last one is the equilibrium
    """
    rx = DELTA_T / (x[1] - x[0])**2
    ry = DELTA_T / (y[1] - y[0])**2

    # x^2 + y^2 satisfies all four boundary conditions
    u = np.zeros((N_STEPS + 1, len(x), len(y)))
    u[:] = X**2 + Y**2
    u[0, 1:-1, 1:-1] = initial_values[1:-1, 1:-1]

    for n in range(N_STEPS):
        center = u[n, 1:-1, 1:-1]
        u[n + 1, 1:-1, 1:-1] = (
            center
            + rx * (u[n, 2:, 1:-1] - 2.0 * center + u[n, :-2, 1:-1])
            + ry * (u[n, 1:-1, 2:] - 2.0 * center + u[n, 1:-1, :-2])
        )
    return u


def plot_heatmaps(solutions):
    """Every row shows one initial value, every column one time"""
    steps = [0, 40, 200, N_STEPS]
    vmax = max(u.max() for u in solutions.values())
    fig, axes = plt.subplots(len(solutions), len(steps), figsize=(14, 10),
                             sharex=True, sharey=True, layout="constrained")
    for row, (name, u) in zip(axes, solutions.items()):
        for ax, n in zip(row, steps):
            # imshow expects [row, column] = [y, x], so we have to transpose
            image = ax.imshow(u[n].T, extent=[0, 1, 0, 1], origin="lower",
                              cmap="inferno", vmin=0.0, vmax=vmax)
            ax.set(title=f"t = {n * DELTA_T:.2f}", xlabel="x")
        row[0].set_ylabel(f"u_0 = {name}\n\ny")
    fig.colorbar(image, ax=axes, label="u(t,x,y)")
    fig.savefig(PLOT_DIR / "heat_2d_initial_values.png", dpi=300)
    plt.close(fig)


def plot_equilibrium(u):
    """Initial value x^2 + y^2 and the equilibrium as 3D surface"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), subplot_kw={"projection": "3d"})
    for ax, values, title in [(axes[0], u[0], "Initial value x² + y²"),
                              (axes[1], u[-1], "Equilibrium")]:
        ax.plot_surface(X, Y, values, cmap="inferno")
        ax.set(title=title, xlabel="x", ylabel="y", zlabel="u")
        ax.view_init(elev=25, azim=-120)
    fig.savefig(PLOT_DIR / "heat_2d_equilibrium.png", dpi=300)
    plt.close(fig)


def plot_decay(solutions):
    """Maximum deviation from the equilibrium over time"""
    n_max = 1600
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, u in solutions.items():
        deviation = np.max(np.abs(u[:n_max] - u[-1]), axis=(1, 2))
        ax.semilogy(np.arange(n_max) * DELTA_T, deviation, label=f"u_0 = {name}")
    ax.set(title="Deviation from the Equilibrium", xlabel="Time (t)",
           ylabel="max |u - u_equilibrium|")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "heat_2d_decay.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    initial_values = {
        "x² + y²": X**2 + Y**2,
        "0": np.zeros_like(X),
        "x² + y² + 2sin(πx)sin(πy)": X**2 + Y**2 + 2.0 * np.sin(np.pi * X) * np.sin(np.pi * Y),
    }
    solutions = {name: explicit_euler_2d(u_0) for name, u_0 in initial_values.items()}

    plot_heatmaps(solutions)
    plot_equilibrium(solutions["x² + y²"])
    plot_decay(solutions)
