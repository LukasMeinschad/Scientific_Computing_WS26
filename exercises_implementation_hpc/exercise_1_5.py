"""
Python version of exercise_3_2_3_3.cpp for the speed comparison in exercise 3.2.
Only the solver from exercise 1.5, without the plots.

Explicit Euler scheme for the 1D heat equation
T_i^{n+1} = T_i^n + r * (T_{i+1}^n - 2 T_i^n + T_{i-1}^n),   r = dt/dx^2

Initial value: T(0,x) = 350 - 100x + 200 sin(pi x)
Dirichlet BC:  T(t,0) = 350, T(t,1) = 250

There are two versions
- explicit_euler_loop:  for loop over all grid points, same code as in C++
- explicit_euler_numpy: the loop over the grid points is replaced by numpy slices
"""

import numpy as np

T_LEFT = 350.0
T_RIGHT = 250.0
R = 0.25  # Has to be the same as in exercise_3_2_3_3.cpp


def initial_values(n_points):
    """Initial values including the boundary conditions"""
    x = np.linspace(0.0, 1.0, n_points)
    T = 350.0 - 100.0 * x + 200.0 * np.sin(np.pi * x)
    T[0] = T_LEFT
    T[-1] = T_RIGHT
    return T


def explicit_euler_loop(T, n_steps):
    """Pure Python, uses lists since they are faster than arrays for single elements"""
    T = T.tolist()
    T_old = T.copy()
    for _ in range(n_steps):
        T_old, T = T, T_old
        for i in range(1, len(T) - 1):
            T[i] = T_old[i] + R * (T_old[i + 1] - 2.0 * T_old[i] + T_old[i - 1])
    return np.array(T)


def explicit_euler_numpy(T, n_steps):
    """Update all inner grid points at once"""
    T = T.copy()
    for _ in range(n_steps):
        T[1:-1] = T[1:-1] + R * (T[2:] - 2.0 * T[1:-1] + T[:-2])
    return T
