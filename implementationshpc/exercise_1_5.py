"""
Python version of exercise_3_2.cpp, for a fair speed comparison.

Same calculation as the C++ program:
- explicit Euler / centered differences for the 1D heat equation
- n_points = 15, delta_t = 0.001, n_steps = 200
- every 10th time level is written to a CSV file
No plotting (matplotlib is not imported), so only the computation and
file output are timed.

Numerical Method is:
T_i^{n+1} = T_i^n + Delta t / Delta x^2 * (T_{i+1}^n - 2 * T_i^n + T_{i-1}^n)

Initial Values: T(0,x) = 350 - 100x + 200sin(pi x)
Dirichlet BC:   T(t,0) = 350, T(t,1) = 250
"""

import numpy as np

T_t_0 = 350.0
T_t_1 = 250.0


def T_0_x(x):
    """Initial Value Equation"""
    return 350.0 - 100.0 * x + 200.0 * np.sin(np.pi * x)


def solve(n_points=15, delta_t=0.001, n_steps=200):
    """
    Solve the one-dimensional heat equation using the explicit Euler method.
    Returns the grid and the list of all time levels.
    """
    x = np.linspace(0.0, 1.0, n_points)
    delta_x = x[1] - x[0]

    values = T_0_x(x)
    values[0] = T_t_0
    values[-1] = T_t_1

    time_evolution = [values.copy()]

    coefficient = delta_t / delta_x**2
    for _ in range(n_steps):
        previous = values.copy()
        values[1:-1] = previous[1:-1] + coefficient * (
            previous[2:] - 2.0 * previous[1:-1] + previous[:-2]
        )
        values[0] = T_t_0
        values[-1] = T_t_1
        time_evolution.append(values.copy())

    return x, time_evolution


def write_csv(filename, x, rows):
    """First line = x values, then one line per stored time level."""
    np.savetxt(filename, np.vstack([x, rows]), delimiter=",", fmt="%.10g")


if __name__ == "__main__":
    n_points = 15
    n_steps = 200
    delta_t = 0.001

    x, time_evolution = solve(n_points, delta_t, n_steps)

    # keep every 10th time step (same as the C++ version)
    every_10th = time_evolution[::10]
    write_csv("time_evolution_py.csv", x, every_10th)
