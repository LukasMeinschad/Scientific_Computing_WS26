"""
We consider the two-dimensional heat equation
with initial value u_0(x,y) = x^2 + y^2 
on the domain [0,1] x [0,1] and 
boundary condition u(t,0,y) = y^2, u(t,1,y) = 1+y^2
u(t,x,0) = x^2, u(t,x,1) = 1+x^2
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def T_t_0_x(x):
    """ 
    Initial Value Equation
    """
    x = np.asarray(x, dtype=float)
    values = x**2
    return values
def T_t_1_x(x):
    """ 
    Initial Value Equation
    """
    x = np.asarray(x, dtype=float)
    values = 1 + x**2
    return values
def T_t_0_y(y):
    """ 
    Initial Value Equation
    """
    y = np.asarray(y, dtype=float)
    values = y**2
    return values
def T_t_1_y(y):
    """ 
    Initial Value Equation
    """
    y = np.asarray(y, dtype=float)
    values = 1 + y**2
    return values

def explicit_euler_2d(n_points_x=15, n_points_y=15, delta_t=0.001, n_steps=50, b_cond_x0=T_t_0_x, b_cond_x1=T_t_1_x, b_cond_y0=T_t_0_y, b_cond_y1=T_t_1_y):
    """ 
    Solve the two-dimensional heat equation using the 
    explicit Euler method
    """
    x = np.linspace(0.0, 1.0, n_points_x)
    y = np.linspace(0.0, 1.0, n_points_y)
    delta_x = x[1] - x[0]
    delta_y = y[1] - y[0]

    T = np.zeros((n_points_x, n_points_y), dtype=float)

    T[0, :] = b_cond_x0(y)
    T[-1, :] = b_cond_x1(y)
    T[:, 0] = b_cond_y0(x)
    T[:, -1] = b_cond_y1(x)

    time_evolution = [T.copy()]
    rx = delta_t / delta_x**2
    ry = delta_t / delta_y**2
    for step in range(n_steps):
        Tc = T[1:-1, 1:-1]   
        T[1:-1, 1:-1] = ( Tc + rx * (T[2:, 1:-1] - 2 * Tc + T[:-2, 1:-1])  
        + ry * (T[1:-1, 2:] - 2 * Tc + T[1:-1, :-2])   # j+1, j, j-1
        )
        time_evolution.append(T.copy())
    return x, y, T, time_evolution

if __name__ == "__main__":
    x, y, T_final, time_evolution = explicit_euler_2d(n_points_x=15, n_points_y=15, delta_t=0.001, n_steps=50)
    # Plot in 2D
    plt.figure(figsize=(6, 5))
    plt.imshow(T_final, extent=[0, 1, 0, 1], origin='lower', cmap='hot', interpolation='nearest')
    plt.colorbar(label='Temperature')
    plt.title('Temperature Distribution at Final Time Step')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.show()

    # Plot in 3D
    X, Y = np.meshgrid(x, y)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X, Y, T_final.T, cmap='hot', edgecolor='none')
    ax.set_title('3D Surface Plot of Temperature Distribution')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('Temperature')
    plt.show()

    # Try to verify the boundary conditions
    plt.figure(figsize=(6, 5))
    plt.plot(x, T_final[:, 0], label='T(x,0)', color='blue')
    plt.plot(x, T_final[:, -1], label='T(x,1)', color='red')
    plt.plot(y, T_final[0, :], label='T(0,y)', color='green')
    plt.plot(y, T_final[-1, :], label='T(1,y)', color='orange')
    plt.title('Boundary Conditions')
    plt.xlabel('Position')
    plt.ylabel('Temperature')
    plt.legend()
    plt.grid()
    plt.show()

    n_step_sizes = [10, 50, 100, 200]
    plt.figure(figsize=(8, 6))
    # plot side by side imshows
    for i, n_steps in enumerate(n_step_sizes):
        x, y, T_final, _ = explicit_euler_2d(n_points_x=15, n_points_y=15, delta_t=0.001, n_steps=n_steps)
        plt.subplot(2, 2, i + 1)
        plt.imshow(T_final, extent=[0, 1, 0, 1], origin='lower', cmap='hot', interpolation='nearest')
        plt.colorbar(label='Temperature')
        plt.title(f'Temperature Distribution at Step {n_steps}')
        plt.xlabel('x')
        plt.ylabel('y')
    plt.tight_layout()
    plt.show()
    

