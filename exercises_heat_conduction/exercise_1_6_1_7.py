"""
(1.6) Try out different initial values. How does that influence the decay rate?

(1.7) Implement the same problem but with homogeneous Neumann boundary
conditions on the right end of the rod. Interpret the result


Numerical Method is:
T_i^{n+1} = T_i^n + Delta t / Delta x^2 * (T_{i+1}^n - 2 * T_i^n + T_{i-1}^n)
Where
- T_i^n is the temperature at position i and time n
- Delta t is the time step
- Delta x is the spatial step

Dirichlet Boundary Conditions (1.6) are
+ T(t,0) = 350
+ T(t,1) = 250

For the homogeneous Neumann Boundary Condition (1.7) the right end is
+ partial_x T(t,1) = 0, first order accurate: T_N = T_{N-1}

"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

T_LEFT = 350.0
T_RIGHT = 250.0
DELTA_T = 0.001
x = np.linspace(0.0, 1.0, 15)

# All figures are saved in plots/ next to this script
PLOT_DIR = Path(__file__).resolve().parent / "plots"


def solve(initial_values, n_steps, right_bc="dirichlet"):
    """
    Solve the one-dimensional heat equation using the explicit euler method

    Returns the temperatures and the maximum deviation
    from the steady state at all time steps
    """
    coefficient = DELTA_T / (x[1] - x[0])**2
    T = np.zeros((n_steps + 1, len(x)))
    T[0] = initial_values

    for n in range(n_steps):
        T[n + 1, 1:-1] = T[n, 1:-1] + coefficient * (
            T[n, 2:] - 2.0 * T[n, 1:-1] + T[n, :-2]
        )
        T[n + 1, 0] = T_LEFT
        T[n + 1, -1] = T_RIGHT if right_bc == "dirichlet" else T[n + 1, -2]

    # Steady state: linear profile for Dirichlet, constant for Neumann
    steady_state = 350.0 - 100.0 * x if right_bc == "dirichlet" else T_LEFT
    return T, np.max(np.abs(T - steady_state), axis=1)


def decay_rate(amplitude, n1, n2):
    """Decay rate between the time steps n1 and n2, assuming exp(-rate * t)"""
    return np.log(amplitude[n1] / amplitude[n2]) / ((n2 - n1) * DELTA_T)


def plot_profiles(ax, T, steps, title):
    """Plot the temperature distribution at the given time steps"""
    colors = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(steps)))
    for n, color in zip(steps, colors):
        ax.plot(x, T[n], "o-", markersize=4, color=color, label=f"t = {n * DELTA_T:.2f}")
    ax.set(title=title, xlabel="Position (x)", ylabel="Temperature (T)")
    ax.grid(alpha=0.3)


def plot_decay(ax, amplitude, name, n1, n2):
    """Plot the deviation from the steady state with its decay rate"""
    times = np.arange(len(amplitude)) * DELTA_T
    ax.semilogy(times, amplitude, label=f"{name}: rate {decay_rate(amplitude, n1, n2):.2f}")
    ax.set(title="Decay of Deviation from Steady State", xlabel="Time (t)",
           ylabel="max |T - T_steady|")
    ax.grid(alpha=0.3)
    ax.legend()


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(PLOT_DIR / filename, dpi=300)
    plt.close(fig)


def exercise_1_6():
    """Different initial values with Dirichlet boundary conditions"""
    linear = 350.0 - 100.0 * x
    constant = np.full(len(x), 350.0)
    constant[-1] = T_RIGHT
    initial_values = {
        "350 - 100x + 200sin(πx)": linear + 200.0 * np.sin(np.pi * x),
        "350 - 100x + 200sin(2πx)": linear + 200.0 * np.sin(2 * np.pi * x),
        "350 - 100x + 200sin(3πx)": linear + 200.0 * np.sin(3 * np.pi * x),
        "350 (constant)": constant,
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    fig_decay, ax_decay = plt.subplots(figsize=(10, 6))
    for ax, (name, values) in zip(axes.flat, initial_values.items()):
        T, amplitude = solve(values, n_steps=300)
        plot_profiles(ax, T, [0, 10, 30, 100, 300], f"T(0,x) = {name}")
        plot_decay(ax_decay, amplitude, name, 200, 300)
    axes[0, 0].legend()
    save(fig, "dirichlet_bc_time_evolution.png")
    save(fig_decay, "dirichlet_bc_decay.png")


def exercise_1_7():
    """Homogeneous Neumann condition on the right end compared to Dirichlet"""
    initial_values = 350.0 - 100.0 * x + 200.0 * np.sin(np.pi * x)
    T_neumann, amplitude_neumann = solve(initial_values, 2000, "neumann")
    _, amplitude_dirichlet = solve(initial_values, 2000)

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_profiles(ax, T_neumann, [0, 50, 100, 200, 500, 1000, 2000],
                  "Time Evolution with Homogeneous Neumann BC at x = 1")
    ax.legend()
    save(fig, "neumann_bc_time_evolution.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_decay(ax, amplitude_dirichlet, "Dirichlet", 1000, 2000)
    plot_decay(ax, amplitude_neumann, "Neumann", 1000, 2000)
    save(fig, "neumann_bc_decay.png")


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    exercise_1_6()
    exercise_1_7()
