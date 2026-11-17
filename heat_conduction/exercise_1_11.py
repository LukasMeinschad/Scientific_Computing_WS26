"""
Goal is to solve the implicit Euler centered
difference scheme for the configuration of exercise 1.5

In this exercise we use both scipy.linalg.solve and
scipy.linalg.solve_banded to solve the linear system.
We then compare the runtime for these two implementations with the
explicit Euler scheme.

Explicit Euler:
T_i^{n+1} = T_i^n + Delta t / Delta x^2 * (T_{i+1}^n - 2 T_i^n + T_{i-1}^n)

Implicit Euler:
T_i^{n+1} = T_i^n + Delta t / Delta x^2 * (T_{i+1}^{n+1} - 2 T_i^{n+1} + T_{i-1}^{n+1})

Linear Algebra

(I - Delta t / Delta x^2 * A) T^{n+1} = T^n + F

with
A = [-2  1  0 ...  0]          F = Delta t / Delta x^2 * [theta_0, 0, ..., 0, theta_1]
    [ 1 -2  1 ...  0]
    [ ...           ]
    [ 0 ...  0  1 -2]

Initial Values:
+ T(0,x) = 350 - 100x + 200sin(pi x)

Dirichlet Boundary Conditions:
+ T(t,0) = theta_0 = 350
+ T(t,1) = theta_1 = 250
"""
import time

import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg

theta_0 = 350
theta_1 = 250


def T_0_x(x):
    """
    Initial value equation
    """
    return 350.0 - 100.0 * x + 200.0 * np.sin(np.pi * x)


def setup(n_points, delta_t):
    """
    Returns the grid x, coeff = Delta t / Delta x^2, the initial values T
    and the boundary vector F for the inner points T_1, ..., T_{N-1}
    """
    x = np.linspace(0.0, 1.0, n_points)
    coeff = delta_t / (x[1] - x[0])**2
    T = T_0_x(x)
    T[0], T[-1] = theta_0, theta_1

    # F = Delta t / Delta x^2 * [theta_0, 0, ..., 0, theta_1]
    F = np.zeros(n_points - 2)
    F[0], F[-1] = coeff * theta_0, coeff * theta_1
    return x, coeff, T, F


def explicit_euler(n_points=15, delta_t=0.001, n_steps=50):
    """
    Solve the one-dimensional heat equation using the explicit Euler method

    n_points: number of spatial points
    delta_t: time step
    n_steps: number of time steps to simulate
    """
    x, coeff, T, _ = setup(n_points, delta_t)
    for _ in range(n_steps):
        T[1:-1] += coeff * (T[2:] - 2.0 * T[1:-1] + T[:-2])
    return x, T


def implicit_euler_solve(n_points=15, delta_t=0.001, n_steps=50):
    """
    Implicit Euler scheme, the linear system is solved with scipy.linalg.solve
    """
    x, coeff, T, F = setup(n_points, delta_t)
    n_inner = n_points - 2

    # M = I - Delta t / Delta x^2 * A with A = tridiag(1, -2, 1)
    A = (np.diag(-2.0 * np.ones(n_inner))
         + np.diag(np.ones(n_inner - 1), k=1)
         + np.diag(np.ones(n_inner - 1), k=-1))
    M = np.eye(n_inner) - coeff * A

    for _ in range(n_steps):
        T[1:-1] = scipy.linalg.solve(M, T[1:-1] + F)
    return x, T


def implicit_euler_solve_banded(n_points=15, delta_t=0.001, n_steps=50):
    """
    Implicit Euler scheme, the linear system is solved with scipy.linalg.solve_banded
    """
    x, coeff, T, F = setup(n_points, delta_t)

    # Diagonals of M = I - Delta t / Delta x^2 * A
    ab = np.zeros((3, n_points - 2))
    ab[0, 1:] = -coeff          # upper diagonal
    ab[1, :] = 1 + 2 * coeff    # main diagonal
    ab[2, :-1] = -coeff         # lower diagonal

    for _ in range(n_steps):
        T[1:-1] = scipy.linalg.solve_banded((1, 1), ab, T[1:-1] + F)
    return x, T


def timed(func, *args):
    """
    Returns the run time of func
    """
    start = time.perf_counter()
    func(*args)
    return time.perf_counter() - start


if __name__ == "__main__":
    t_end = 0.5
    delta_t = 0.001
    n_steps = round(t_end / delta_t)

    print(f"Heat equation up to t = {t_end}")
    print(f"Implicit: delta_t = {delta_t}, n_steps = {n_steps}")
    print("Explicit: delta_t = min(0.001, 0.4 * delta_x^2) to satisfy the CFL condition\n")

    header = f"{'N':>6} | {'explicit [s]':>12} {'steps':>8} | {'solve [s]':>10} | {'solve_banded [s]':>16}"
    print(header)
    print("-" * len(header))

    for n_points in [15, 50, 100, 200, 500, 1000]:
        delta_t_explicit = min(delta_t, 0.4 / (n_points - 1)**2)
        n_steps_explicit = round(t_end / delta_t_explicit)

        t_exp = timed(explicit_euler, n_points, delta_t_explicit, n_steps_explicit)
        t_solve = timed(implicit_euler_solve, n_points, delta_t, n_steps)
        t_banded = timed(implicit_euler_solve_banded, n_points, delta_t, n_steps)

        print(f"{n_points:6d} | {t_exp:12.6f} {n_steps_explicit:8d} | {t_solve:10.6f} | {t_banded:16.6f}")

    # Plot the final temperature distribution for n_points = 15
    plt.figure(figsize=(10, 6))
    for func, style, label in [(explicit_euler, "o-", "Explicit Euler"),
                               (implicit_euler_solve, "s--", "Implicit Euler (solve)"),
                               (implicit_euler_solve_banded, "x:", "Implicit Euler (solve_banded)")]:
        x, T = func(15, delta_t, n_steps)
        plt.plot(x, T, style, label=label)
    plt.title(f"Final Temperature Distribution at t = {t_end}")
    plt.xlabel("Position (x)")
    plt.ylabel("Temperature (T)")
    plt.grid()
    plt.legend()
    plt.savefig("implicit_euler_solve_comparison.png", dpi=300)
    plt.close()
