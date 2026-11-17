"""
Implementation of the ADI Scheme

(I - (delta t / delta x^2) I cron A - (delta t / delta y^2) A cron I) T^n+1 = (I + (delta t / delta x^2) I cron A + (delta t / delta y^2) A cron I) T^n+1 = T^n + F

Where A is tridiagonal with

A = [ -2 1 0 0 ... 
     1 -2 1 0 ...
     0 1 -2 1 ...
     0 0 1 -2 1 ...
     ..
     ]

And F = delta t / delta x^2 [phi_0 0 ... 0 phi_1]^T + delta t / delta y^2 [phi_0 0 ... 0 phi_1]^T

We solve this via a two step process

T_ij^* = T_ij^n + delta t / delta x^2 (T_i+1,j^* - 2T_ij^* + T_i-1,j^*) + delta t / delta y^2 (T_i,j+1^n - 2T_ij^n + T_i,j-1^n)

for each j we solve the one-dimensional problem using the thomas algorithm

T_ij^n+1 = T_ij^* + delta t / delta x^2 (T_i+1,j^* - 2T_ij^* + T_i-1,j^*) + delta t / delta y^2 (T_i,j+1^n+1 - 2T_ij^n+1 + T_i,j-1^n+1)
"""
import numpy as np
import matplotlib.pyplot as plt

def thomas_algorithm(a, b, f):
    """ 
    Solves the Tridiagonal system Ax = f using the Thomas algorithm

    Parameters
    ----------
    a: array_like
        The diagonal elements of the tridiagonal matrix A.
    b: array_like
        The sub-diagonal elements of the tridiagonal matrix A.
    f: array_like
        The right-hand side vector of the system Ax = f.
    """
    n = len(f)
    # initialize c, g and u
    c = [0] * n
    g = [0] * n
    u = [0] * n

    # Forward sweep
    c[0] = a[0]
    g[0] = f[0]
    for i in range(1, n):
        c[i] = a[i] - b[i-1]**2 / c[i-1]
        g[i] = f[i] - b[i-1]/c[i-1] * g[i-1]

    # Backward sweep
    u[n-1] = g[n-1] / c[n-1]
    for i in range(n-2, -1, -1):
        u[i] = (g[i] - b[i] * u[i+1]) / c[i]
    return u

# Take constant boundary conditions for now

def implicit_solve1D(n_points_x, delta_t, delta_x, T_prev, T_t_0, T_t_1):
    """
    Solve the one-dimensional heat equation for all
    j from 0 to n_points_y-1
    """
    n_inner = n_points_x - 2
    a = [1 + 2 * delta_t / delta_x**2] * n_inner
    b = [- delta_t / delta_x**2] * (n_inner - 1)
    T_new = np.zeros(n_points_x, dtype=float)
    T_new[0] = T_t_0
    T_new[-1] = T_t_1
    f = T_prev[1:-1].copy()
    f[0] += delta_t / delta_x**2 * T_t_0
    f[-1] += delta_t / delta_x**2 * T_t_1
    T_new[1:-1] = thomas_algorithm(a, b, f)

    return T_new

def implicit_solve2D(T, delta_t, delta_x, delta_y):
    """
    Advance the two-dimensional heat equation by one time step
    using the implicit ADI scheme, starting from the current T^n
    """
    n_points_x, n_points_y = T.shape
    # Step one solve for T^* using T^n
    T_star = T.copy() 
    for j in range(1, n_points_y - 1):
        T_star[:, j] = implicit_solve1D(n_points_x, delta_t, delta_x, T[:, j], T[0, j], T[-1, j])
    # Step two solve for T^n+1 using T^*
    T_new = T.copy() 
    for i in range(1, n_points_x - 1):
        T_new[i, :] = implicit_solve1D(n_points_y, delta_t, delta_y, T_star[i, :], T[i, 0], T[i, -1])
    return T_new

def implicit_solve2D_time_evolution(n_points_x, n_points_y, delta_t, delta_x, delta_y, n_steps):
    """
    Carries out the time evolution of the implicit ADI scheme for the two-dimensional heat equation
    """
    x = np.linspace(0.0, 1.0, n_points_x)
    y = np.linspace(0.0, 1.0, n_points_y)
    # Constant boundary conditions for now
    T = np.zeros((n_points_x, n_points_y), dtype=float)
    T[0, :] = 350
    T[-1, :] = 250  
    T[:, 0] = 350
    T[:, -1] = 250
    time_evolution = [T.copy()]
    for _ in range(n_steps):
        T = implicit_solve2D(T, delta_t, delta_x, delta_y)
        time_evolution.append(T.copy())
    return time_evolution

def explicit_euler_2d(n_points_x=15, n_points_y=15, delta_t=0.001, n_steps=50):
    """ 
    Solve the two-dimensional heat equation using the explicit Euler method
    """
    # Initialize the grids
    x = np.linspace(0.0, 1.0, n_points_x)
    y = np.linspace(0.0, 1.0, n_points_y)
    delta_x = x[1] - x[0]
    delta_y = y[1] - y[0]

    # Initialize the temperature grid
    T = np.zeros((n_points_x, n_points_y), dtype=float)

    T[0, :] = 350
    T[-1, :] = 250
    T[:, 0] = 350
    T[:, -1] = 250

    time_evolution = [T.copy()]

    rx = delta_t / delta_x**2
    ry = delta_t / delta_y**2

    for step in range(n_steps):
        # Collect the interior points
        Tc = T[1:-1, 1:-1]   
        # Update the matrix            
        T[1:-1, 1:-1] = ( Tc + rx * (T[2:, 1:-1] - 2 * Tc + T[:-2, 1:-1])  
        + ry * (T[1:-1, 2:] - 2 * Tc + T[1:-1, :-2])   # j+1, j, j-1
        )
        time_evolution.append(T.copy())

    return x, y, T, time_evolution

if __name__ == "__main__":
    x, y, T_final, time_evolution = explicit_euler_2d(n_points_x=15, n_points_y=15, delta_t=0.001, n_steps=50)
    # compare with implicit ADI scheme

    # Simulate with implicit ADI scheme
    delta_t = 0.001
    delta_x = x[1] - x[0]
    delta_y = y[1] - y[0]
    time_evolution_implicit = implicit_solve2D_time_evolution(n_points_x=15, n_points_y=15, delta_t=delta_t, delta_x=delta_x, delta_y=delta_y, n_steps=50)
    # Plot the results side by side
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(time_evolution[-1], extent=[0, 1, 0, 1], origin='lower', cmap='hot', aspect='auto')
    plt.colorbar(label='Temperature')
    plt.title('Explicit Euler (Final Temperature Distribution)')
    plt.subplot(1, 2, 2)
    plt.imshow(time_evolution_implicit[-1], extent=[0, 1, 0, 1], origin='lower', cmap='hot', aspect='auto')
    plt.colorbar(label='Temperature')
    plt.title('Implicit ADI (Final Temperature Distribution)')
    plt.show()

    # Take larger time steps to show unconditional stability of implicit scheme
    delta_ts = [0.001, 0.01, 0.1]
    # compare implicit and explicit schemes for larger time steps
    for delta_t in delta_ts:
        time_evolution_explicit = explicit_euler_2d(n_points_x=15, n_points_y=15, delta_t=delta_t, n_steps=50)[3]
        time_evolution_implicit = implicit_solve2D_time_evolution(n_points_x=15, n_points_y=15, delta_t=delta_t, delta_x=delta_x, delta_y=delta_y, n_steps=50)
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.imshow(time_evolution_explicit[-1], extent=[0, 1, 0, 1], origin='lower', cmap='hot', aspect='auto')
        plt.colorbar(label='Temperature')
        plt.title(f'Explicit Euler (Final Temperature Distribution) dt={delta_t}')
        plt.subplot(1, 2, 2)
        plt.imshow(time_evolution_implicit[-1], extent=[0, 1, 0, 1], origin='lower', cmap='hot', aspect='auto')
        plt.colorbar(label='Temperature')
        plt.title(f'Implicit ADI (Final Temperature Distribution) dt={delta_t}')
        plt.show()

    # Compare time complexity
    import time
    def timed(func, *args):
        """
        Returns the run time of func
        """
        start = time.perf_counter()
        func(*args)
        return time.perf_counter() - start
    # Take longer sim times 
    n_steps_list = [50, 100, 200, 400, 800]
    print(f"{'n_steps':>10} | {'explicit [s]':>12} | {'implicit [s]':>12}")
    print("-" * 40)
    for n_steps in n_steps_list:
        t_explicit = timed(explicit_euler_2d, 15, 15, 0.001, n_steps)
        t_implicit = timed(implicit_solve2D_time_evolution, 15, 15, 0.001, delta_x, delta_y, n_steps)
        print(f"{n_steps:>10} | {t_explicit:>12.6f} | {t_implicit:>12.6f}")
     