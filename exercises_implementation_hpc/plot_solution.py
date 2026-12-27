"""
(3.3) Plot the numerical solution that exercise_3_2_3_3.cpp writes to solution.txt and
compare it with the analytical solution

T(t,x) = 350 - 100x + 200 sin(pi x) exp(-pi^2 t)
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
PLOT_DIR = BASE_DIR / "plots"
PLOT_EVERY = 4  # Plot every 4th line of the file


def analytical_solution(t, x):
    """Analytical solution T(t,x)"""
    return 350.0 - 100.0 * x + 200.0 * np.sin(np.pi * x) * np.exp(-np.pi**2 * t)


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)

    # Every line of the file contains t T_0 T_1 ... T_{N-1}
    data = np.loadtxt(BASE_DIR / "solution.txt")
    times, T = data[:, 0], data[:, 1:]
    x = np.linspace(0.0, 1.0, T.shape[1])
    x_fine = np.linspace(0.0, 1.0, 200)

    error = np.abs(T - analytical_solution(times[:, np.newaxis], x)).max()
    print(f"{len(times)} time steps, maximum error {error:.3f}")

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(times[::PLOT_EVERY])))
    for t, values, color in zip(times[::PLOT_EVERY], T[::PLOT_EVERY], colors):
        ax.plot(x_fine, analytical_solution(t, x_fine), color=color, label=f"t = {t:.2f}")
        ax.plot(x, values, "o", color=color)
    ax.set_xlabel("Position (x)")
    ax.set_ylabel("Temperature (T)")
    ax.set_title("Output of the C++ program (lines: analytical, markers: numerical)")
    ax.legend()
    ax.grid()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "cpp_solution.png", dpi=300)
    plt.show()
