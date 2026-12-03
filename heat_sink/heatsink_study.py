import numpy as np
import matplotlib.pyplot as plt

from heatsink import heatsink_mesh
from finite_elements_source import read_mesh, assemble_system, steady_state

sigma, h, T_fluid = 100.0, 0.1, 25.0
default = dict(num_fins=7, fin_size=0.2, H=1.5, base=0.3)

def max_temperature(**geometry):
    """
    Geometry here corresponds to the
    mesh and to the steady state solution 
    """
    params = {**default, **geometry}
    heatsink_mesh(**params, filename="study.msh")

    points, triangles, lines = [], [], []
    read_mesh("study.msh", points, triangles, lines)
    B, S = assemble_system(points, triangles, lines, sigma, h, T_fluid)
    U = steady_state(B,S)
    return U.max()

def sweep(name, values):
    """
    Vary one parameter, keep the others at their default value
    """
    T_max = []
    for v in values:
        T = max_temperature(**{name: v})
        print(f"{name} = {v}: T_max = {T:.32f}")
        T_max.append(T)

    plt.figure()
    plt.plot(values, T_max, "o-")
    plt.xlabel(name)
    plt.ylabel("max steady-state temperature")
    plt.grid()
    plt.savefig(f"sweep_{name}.png",dpi=150)
    return T_max 

if __name__ == "__main__":
    sweep("num_fins", [2, 3, 4, 5, 6, 7, 8, 10, 12])
    sweep("fin_size", [0.1, 0.15, 0.2, 0.3, 0.4])
    sweep("H",        [0.6, 0.9, 1.2, 1.5, 2.0, 2.5])
    plt.show()

