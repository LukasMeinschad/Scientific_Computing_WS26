"""
(3.2) Implement the program from exercise (1.5) in C++. Compare the performance of
both implementations.

Compares exercise_1_5.py with exercise_3_2_3_3.cpp. The C++ program has to be compiled
and run first, it writes its times to cpp_times.txt. Only the time stepping is measured,
not the start of the programs or the output.

Python with a for loop is so slow that it gets fewer time steps. We therefore compare
the time per grid point update = run time / (n_points * n_steps).

Note: On a Mac with an Apple processor, an x86_64 Python (e.g. an old anaconda
installation) is emulated and therefore slower than an arm64 Python.
"""

import platform
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from exercise_1_5 import explicit_euler_loop, explicit_euler_numpy, initial_values

BASE_DIR = Path(__file__).resolve().parent
PLOT_DIR = BASE_DIR / "plots"
N_RUNS = 5  # Use the fastest of 5 runs


def time_per_update(solver, n_points, n_updates):
    """Time per grid point update in nanoseconds"""
    n_steps = round(n_updates / n_points)
    T = initial_values(n_points)
    times = []
    for _ in range(N_RUNS):
        start = time.perf_counter()
        solver(T, n_steps)
        times.append(time.perf_counter() - start)
    return min(times) / (n_points * n_steps) * 1e9


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    print(f"Python {platform.python_version()} ({platform.machine()})")

    # Both programs should compute the same solution (15 points, 200 time steps)
    T_cpp = np.loadtxt(BASE_DIR / "solution.txt")[-1, 1:]
    T_python = explicit_euler_numpy(initial_values(15), 200)
    print(f"Maximum difference between C++ and Python: {np.abs(T_cpp - T_python).max():.1e}")

    # Times of the C++ program, one line is n_points time
    data = np.loadtxt(BASE_DIR / "cpp_times.txt")
    grid_sizes = [int(n) for n in data[:, 0]]
    times = {
        "Python (for loop)": [time_per_update(explicit_euler_loop, n, 2e6) for n in grid_sizes],
        "Python (numpy)": [time_per_update(explicit_euler_numpy, n, 2e7) for n in grid_sizes],
        "C++": data[:, 1],
    }

    fig, ax = plt.subplots(figsize=(10, 6))
    for name, values in times.items():
        print(name, np.round(values, 2))
        ax.loglog(grid_sizes, values, "o-", label=name)
    ax.set_xlabel("Number of grid points")
    ax.set_ylabel("Time per grid point update [ns]")
    ax.set_title("Explicit Euler for the 1D heat equation: Python and C++")
    ax.legend()
    ax.grid()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "speed_comparison.png", dpi=300)
    plt.show()
