""" 
(3.5) Plot the memory bandwidth that exercise_3_5.cpp writes to the txt file
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
PLOT_DIR = BASE_DIR / "plots"

PLOT_DIR.mkdir(exist_ok=True)
N, threads, bandwidth = np.loadtxt(BASE_DIR / "bandwidth.txt", unpack=True)

fig, ax = plt.subplots(figsize=(10, 6))
for n_threads in np.unique(threads):
    rows = threads == n_threads
    ax.semilogx(N[rows]**2, bandwidth[rows], "o-", label=f"{n_threads:.0f} threads")
ax.axvline(12 * 2**20 / 16, color="gray", linestyle="--", label="L2 cache (12 MB) is full")
ax.set_xlabel("Number of grid points")
ax.set_ylabel("Bandwidth [GB/s]")
ax.set_title("2D heat equation with OpenMP")
ax.legend()
ax.grid()
fig.savefig(PLOT_DIR / "bandwidth.png", dpi=300)
plt.show()