"""
Implement the explicit Euler centered difference scheme for the heat equation
with initial value T(0,x) = 350 - 100x + 200sin(pi x) and Dirichlet boundary
condition T(t,0) = 350 and T(t,1) = 250. Plot the result and investigate what
happens when you violate the CFL condition.

The heat equation (with diffusivity 1) is given by:

partial_t T = partial_xx T

We solve this via the numerical method:

T_i^{n+1} = T_i^{n} + delta_t / delta_x^2 (T_{i+1}^{n} - 2T_i^{n} + T_{i-1}^{n})

The maximal allowed time step is restricted by a CFL condition:

delta_t <= 1/2 delta_x^2

We compare with the analytical solution (see analytical_solution_1_5.md):

T(t,x) = 350 - 100x + 200sin(pi x) exp(-pi^2 t)
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Dirichlet boundary conditions
T_LEFT = 350.0
T_RIGHT = 250.0

# Number of spatial grid points used for all plots
N_POINTS = 15

# All figures are saved in plots/ next to this script
PLOT_DIR = Path(__file__).resolve().parent / "plots"


def analytical_solution(t, x):
    """Analytical solution T(t,x), t = 0 gives the initial condition"""
    return 350.0 - 100.0 * x + 200.0 * np.sin(np.pi * x) * np.exp(-np.pi**2 * t)


def solve(n_points, r, t_end):
    """
    Solve the one-dimensional heat equation using
    the explicit euler method

    n_points: number of spatial points
    r: ratio delta_t / delta_x^2, stable for r <= 1/2
    t_end: end time of the simulation

    Returns the grid, all times and the temperatures at all times
    """
    x = np.linspace(0.0, 1.0, n_points)
    delta_x = x[1] - x[0]
    delta_t = r * delta_x**2
    n_steps = round(t_end / delta_t)

    times = delta_t * np.arange(n_steps + 1)
    history = np.zeros((n_steps + 1, n_points))
    history[0] = analytical_solution(0.0, x)
    history[:, 0] = T_LEFT
    history[:, -1] = T_RIGHT

    for n in range(n_steps):
        T = history[n]
        history[n + 1, 1:-1] = T[1:-1] + r * (T[2:] - 2.0 * T[1:-1] + T[:-2])

    return x, times, history


def plot_time_evolution(filename):
    """Compare the numerical and analytical solution at different times"""
    x, times, history = solve(N_POINTS, r=0.25, t_end=0.5)
    x_fine = np.linspace(0.0, 1.0, 200)
    plot_times = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5]
    colors = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(plot_times)))

    plt.figure(figsize=(10, 6))
    for t, color in zip(plot_times, colors):
        n = np.argmin(np.abs(times - t))
        plt.plot(x_fine, analytical_solution(times[n], x_fine), color=color,
                 label=f"t = {times[n]:.2f}")
        plt.plot(x, history[n], "o", color=color)
    plt.plot(x_fine, 350.0 - 100.0 * x_fine, "--", color="black", linewidth=1,
             label="steady state")
    plt.title("Time Evolution of Temperature Distribution\n"
              "(lines: analytical, markers: numerical with r = 0.25)")
    plt.xlabel("Position (x)")
    plt.ylabel("Temperature (T)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


def plot_cfl_violation(filename, t_end=0.35):
    """Compare a stable and an unstable solution at the same time"""
    x_fine = np.linspace(0.0, 1.0, 200)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, r, state in zip(axes, [0.5, 0.6], ["stable", "unstable"]):
        x, times, history = solve(N_POINTS, r, t_end)
        ax.plot(x_fine, analytical_solution(times[-1], x_fine), color="black",
                label="analytical")
        ax.plot(x, history[-1], "o--", color="#257de0", label="numerical")
        ax.set_title(f"r = {r} ({state}), t = {times[-1]:.2f}")
        ax.set_xlabel("Position (x)")
        ax.set_ylabel("Temperature (T)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Violation of the CFL Condition (note the different y-axes)")
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)


def plot_error(filename, t_end=0.8):
    """Plot the maximum error over time for different ratios r"""
    ratios = [0.25, 0.5, 0.55, 0.6]
    colors = ["red", "blue", "green", "orange"]

    plt.figure(figsize=(10, 6))
    for r, color in zip(ratios, colors):
        x, times, history = solve(N_POINTS, r, t_end)
        exact = analytical_solution(times[:, np.newaxis], x)
        error = np.max(np.abs(history - exact), axis=1)
        print(f"r = {r}: maximum error at t = {times[-1]:.3f} is {error[-1]:.3e}")

        state, style = ("stable", "-") if r <= 0.5 else ("unstable", "--")
        plt.semilogy(times[1:], error[1:], style, color=color, linewidth=2,
                     label=f"r = {r} ({state})")
    plt.ylim(1e-4, 1e6)
    plt.title("Maximum Error Compared to the Analytical Solution")
    plt.xlabel("Time (t)")
    plt.ylabel("Maximum absolute error")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    plot_time_evolution(PLOT_DIR / "heat_conduction_time_ev.png")
    plot_cfl_violation(PLOT_DIR / "heat_conduction_cfl.png")
    plot_error(PLOT_DIR / "heat_conduction_error.png")
