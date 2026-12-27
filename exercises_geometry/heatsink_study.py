"""
(2.7) Simulate the heat sink using sigma = 100, h = 0.1, and T_fluid = 25. Investigate how
the highest temperature varies as a function of the parameters that determine the
heat sink geometry.
Note: Since we are interested in the steady state temperature distribution the
initial value is not important here.

One parameter is varied at a time, the others keep their default value
- num_fins: number of fins
- fin_size: width of a fin
- H:        total height of the heat sink (base plate and fins)

For every geometry we create a new mesh, solve B U = -S for the steady state
(see finite_elements_source.py) and take the maximum of U.

Result
- More fins, wider fins and higher fins all lower the maximum temperature
- The number of fins has the largest effect: 159 for 2 fins, 83 for 12 fins
- The height only helps up to a point: from H = 2.0 to 2.5 the maximum temperature
  only drops by 1, because the tips of long fins are already cool (36 for H = 2.5)
  and give off little heat
"""

import matplotlib.pyplot as plt

from finite_elements_source import (BASE_DIR, H_AIR, PLOT_DIR, SIGMA, T_FLUID,
                                    assemble_system, read_mesh, steady_state)
from heatsink import heatsink_mesh

DEFAULT = {"num_fins": 7, "fin_size": 0.2, "H": 1.5}

# Values and axis label for every parameter
SWEEPS = {
    "num_fins": ([2, 3, 4, 5, 6, 7, 8, 10, 12], "Number of fins"),
    "fin_size": ([0.1, 0.15, 0.2, 0.3, 0.4], "Fin width"),
    "H": ([0.6, 0.9, 1.2, 1.5, 2.0, 2.5], "Total height H"),
}

MESH_FILE = BASE_DIR / "mesh_files" / "heatsink_study.msh"  # Overwritten for every geometry


def max_temperature(**geometry):
    """Maximum steady state temperature, geometry overwrites the default parameters"""
    heatsink_mesh(**{**DEFAULT, **geometry}, filename=str(MESH_FILE))

    points, triangles, lines = [], [], []
    read_mesh(MESH_FILE, points, triangles, lines)
    B, S = assemble_system(points, triangles, lines, SIGMA, H_AIR, T_FLUID)
    return steady_state(B, S).max()


def sweep(name, values):
    """Vary one parameter, returns the maximum temperature for every value"""
    T_max = []
    for value in values:
        T_max.append(max_temperature(**{name: value}))
        print(f"{name} = {value}: T_max = {T_max[-1]:.2f}")
    return T_max


def plot_sweeps(results, filename):
    """Plot the maximum temperature for every parameter, the default value is marked"""
    fig, axes = plt.subplots(1, len(results), figsize=(15, 5), sharey=True,
                             layout="constrained")
    for ax, (name, T_max) in zip(axes, results.items()):
        values, label = SWEEPS[name]
        ax.plot(values, T_max, "o-")
        ax.axvline(DEFAULT[name], color="gray", linestyle="--", label="Default value")
        ax.set_xlabel(label)
        ax.legend()
        ax.grid()
    axes[0].set_ylabel("Maximum steady state temperature")
    fig.suptitle("Heat sink: influence of the geometry on the maximum temperature")
    fig.savefig(PLOT_DIR / filename, dpi=300)


if __name__ == "__main__":
    PLOT_DIR.mkdir(exist_ok=True)
    results = {name: sweep(name, values) for name, (values, _) in SWEEPS.items()}
    plot_sweeps(results, "heatsink_study.png")
    plt.show()
