""" 
Goal of this exercise is to 
implement the two-dimensional heat equation
using the Explicit Euler Scheme

T_ij^n+1 = T_ij^n + (delta_t / delta_x^2) * (T_i+1,j^n - 2T_ij^n + T_i-1,j^n) + (delta_t / delta_y^2) * (T_i,j+1^n - 2T_ij^n + T_i,j-1^n)
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def T_0_x(x):
    """ 
    Initial Value Equation
    """
    x = np.asarray(x, dtype=float)
    values = 350.0 - 100.0 * x + 200.0 * np.sin(np.pi * x)
    return values

# Use same initial condition function for y as well
T_0_y = T_0_x

# Initial and boundary conditions
T_t_0 = 350
T_t_1 = 250

def explicit_euler_2d(n_points_x=15, n_points_y=15, delta_t=0.001, n_steps=50, initial_condition_func_x=T_0_x, initial_condition_func_y=T_0_y, T_t_0=350, T_t_1=250):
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

    T[0, :] = initial_condition_func_x(x)
    T[-1, :] = initial_condition_func_x(x)
    T[:, 0] = initial_condition_func_y(y)
    T[:, -1] = initial_condition_func_y(y)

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
    #
    x, y, T_final, time_evolution = explicit_euler_2d(n_points_x=15, n_points_y=15, delta_t=0.001, n_steps=50)




    # Plot in 2D
    plt.imshow(T_final, extent=[0, 1, 0, 1], origin='lower', cmap='hot', aspect='auto')
    plt.colorbar(label='Temperature')
    plt.title('Final Temperature Distribution (2D Heat Equation)')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.show()
    # Plot in 3D
    plt.figure()
    X, Y = np.meshgrid(x, y)
    ax = plt.axes(projection='3d')
    ax.plot_surface(X, Y, T_final.T, cmap='hot')
    ax.set_title('Final Temperature Distribution (3D Surface)')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('Temperature')
    plt.show()

    # Test some different initial conditions
    def T_0_x_alt(x):
        """ 
        Alternative Initial Value Equation
        """
        x = np.asarray(x, dtype=float)
        return 300.0 + 25.0 * np.sin(2 * np.pi * x) + 50.0 * np.cos(2 * np.pi * x)

    def T_0_y_alt(y):
        """ 
        Alternative Initial Value Equation
        """
        y = np.asarray(y, dtype=float)
        return 300.0 + 25.0 * np.sin(2 * np.pi * y) + 50.0 * np.cos(2 * np.pi * y)

    def T_0_x_alt2(x):
        """ 
        Another alternative Initial Value Equation
        """
        x = np.asarray(x, dtype=float)
        return 300.0 + 50.0 * np.exp(-((x - 0.5) ** 2) / (2 * 0.1 ** 2))


    def T_0_y_alt2(y):
        """ 
        Another alternative Initial Value Equation
        """
        y = np.asarray(y, dtype=float)
        return 300.0 + 50.0 * np.exp(-((y - 0.5) ** 2) / (2 * 0.1 ** 2))

    # Run all simulations and plot in 2D side by side
    initial_conditions = [
        (T_0_x, T_0_y, 'Initial Condition 1'),
        (T_0_x_alt, T_0_y_alt, 'Initial Condition 2'),
        (T_0_x_alt2, T_0_y_alt2, 'Initial Condition 3')
    ]

    plt.figure(figsize=(15, 5))
    for i, (init_x, init_y, title) in enumerate(initial_conditions):
        x, y, T_final, _ = explicit_euler_2d(n_points_x=15, n_points_y=15, delta_t=0.001, n_steps=50, initial_condition_func_x=init_x, initial_condition_func_y=init_y)
        plt.subplot(1, 3, i + 1)
        plt.imshow(T_final, extent=[0, 1, 0, 1], origin='lower', cmap='hot', aspect='auto')
        plt.colorbar(label='Temperature')
        plt.title(title)
        plt.xlabel('x')
        plt.ylabel('y')
    plt.tight_layout()
    plt.show()

    # Next test different initial values
    T_t_0_values = [350, 300, 250, 200]
    T_t_1_values = [250, 200, 150, 100]

    plt.figure(figsize=(15, 5))
    for i, (T_t_0_val, T_t_1_val) in enumerate(zip(T_t_0_values, T_t_1_values)):
        x, y, T_final, _ = explicit_euler_2d(n_points_x=15, n_points_y=15, delta_t=0.001, n_steps=50, T_t_0=T_t_0_val, T_t_1=T_t_1_val)
        plt.subplot(1, 4, i + 1)
        plt.imshow(T_final, extent=[0, 1, 0, 1], origin='lower', cmap='hot', aspect='auto')
        plt.colorbar(label='Temperature')
        plt.title(f'T_t_0={T_t_0_val}, T_t_1={T_t_1_val}')
        plt.xlabel('x')
        plt.ylabel('y')
    plt.tight_layout()
    plt.show()

    # And finally lets do different time steps
    n_steps_values = [50, 100, 200, 500]
    plt.figure(figsize=(15, 5))
    for i, n_steps_val in enumerate(n_steps_values):
        x, y, T_final, _ = explicit_euler_2d(n_points_x=15, n_points_y=15, delta_t=0.001, n_steps=n_steps_val)
        plt.subplot(1, 4, i + 1)
        plt.imshow(T_final, extent=[0, 1, 0, 1], origin='lower', cmap='hot', aspect='auto')
        plt.colorbar(label='Temperature')
        plt.title(f'n_steps={n_steps_val}')
        plt.xlabel('x')
        plt.ylabel('y')
    plt.tight_layout()
    plt.show()