import numpy as np
import matplotlib.pyplot as plt
from finite_elements_source import read_mesh, compute_H, assemble_A, plot_temperature

h = 0.1

# Define the exact solution 

def u_ex(x,y):
    return np.sin(x) * np.cos(y)

def grad_u_ex(x, y):
    return np.cos(x) * np.cos(y), -np.sin(x) * np.sin(y)

# Set the source term to - nabla u_ex

def s_ex(x, y):
    return 2 * np.sin(x) * np.cos(y)

# As our robin condition is partial_n u = - h (u - T_fluid)
#boundary data: g = u + (1/h) partial_n u_ex

def g_ex(x, y, nx, ny):
    ux, uy = grad_u_ex(x, y)
    return u_ex(x, y) + (ux * nx + uy * ny) / h

points, triangles, lines = [], [], []
read_mesh("heatsink.msh", points, triangles, lines)
n_v = len(points)
x = np.array([p.x for p in points])
y = np.array([p.y for p in points])

#
A = assemble_A(points, triangles)
H = compute_H(points, triangles)

#