import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "geometry"))
from read_mesh import read_msh2
import numpy as np
import matplotlib.pyplot as plt


# We replace the original classes with one Mesh class

class Mesh:
    def __init__(self, filename):
        names, nodes, edges, tris = read_msh2(filename)

        # we had gmsh ids 1-bases --> map to 0
        ids = sorted(nodes)
        index = {nid: k for k, nid in enumerate(ids)}

        self.xy = np.array([nodes[nid] for nid in ids])
        self.tri = np.array([[index[a] for a in t] for t in tris])
        self.edges = np.array([[index[a], index[b]] for a, b, _ in edges])
        self.edge_tag = np.array([tag for _, _, tag in edges])
        self.tag_of = {name: tag for tag, name in names.items()}

    @property
    def n_v(self):
        return len(self.xy)

    def edges_named(self, name):
        """
        Boundary edges belonging to a physical group, e.g 'air'
        """
        return self.edges[self.edge_tag == self.tag_of[name]]

    def triangle_areas(self):
        p1, p2, p3 = (self.xy[self.tri[:, k]] for k in range(3))
        return 0.5 * np.abs((p2[:, 0] - p1[:, 0]) * (p3[:, 1] - p1[:, 1])
                          - (p3[:, 0] - p1[:, 0]) * (p2[:, 1] - p1[:, 1]))


def basis_gradients(mesh):
    """
    Goal is to compute b[k, a], c[k,a] = d(phi_a)/dx, d(phi_a)/dy for triangle k (a = 0,1,2)
    """
    x = mesh.xy[mesh.tri, 0] # x - coords of the three vertices
    y = mesh.xy[mesh.tri, 1] # y - coords of the three vertices
    nxt, prv = [1,2,0], [2,0,1] # cyclic neighbours of vertex a
    det = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) \
        - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    b = (y[:, nxt] - y[:, prv]) / det[:, None]
    c = (x[:, prv] - x[:, nxt]) / det[:, None]
    return b, c

def assemble_stiffness(mesh):
    """
    On a triangle we get the integral

    int_T nabla phi_a * nabla phi_b dx dy = A (b_a b_b + c_a c_b)
    """
    n = mesh.n_v
    area = mesh.triangle_areas()
    b, c = basis_gradients(mesh)

    # Local matrices for every triangle (n_T, 3, 3)
    K_loc = area[:, None, None] * (b[:, :, None] * b[:, None, :]
                                   + c[:, :, None] * c[:, None, :])
    rows = np.repeat(mesh.tri, 3, axis=1) # (n_T, 9): i i i j j j k k k
    cols = np.tile(mesh.tri, (1, 3)) # (n_T, 9): i j k i j k i j k
    K = np.zeros((n, n))
    np.add.at(K, (rows.ravel(), cols.ravel()), K_loc.ravel())
    H = np.zeros(n)
    np.add.at(H, mesh.tri.ravel(), area.repeat(3))
    return K, H

def assemble_robin(mesh, name="air"):
    """
    Goal is to assemble the robin boundary condition

    +  1/3 L if i=j and x_i is on the boundary
    + 1/6 L if i,j adjacet and on the boundary
    + 0 otherwise
    """
    n = mesh.n_v
    e = mesh.edges_named(name)
    L = np.linalg.norm(mesh.xy[e[:, 0]] - mesh.xy[e[:, 1]], axis=1) # length of edges

    M = np.zeros((n, n))
    np.add.at(M, (e[:, 0], e[:, 0]), L / 3)
    np.add.at(M, (e[:, 1], e[:, 1]), L / 3)
    np.add.at(M, (e[:, 0], e[:, 1]), L / 6)
    np.add.at(M, (e[:, 1], e[:, 0]), L / 6)

    ell = np.zeros(n)
    np.add.at(ell, e[:, 0], L)
    np.add.at(ell, e[:, 1], L)
    return M, ell


def source_vector(mesh, sigma, y_max=0.3):
    """
    s(x, y) = sigma if y <= y_max, 0 otherwise -- evaluated at the vertices
    """
    return np.where(mesh.xy[:, 1] <= y_max + 1e-12, sigma, 0.0)


def build_system(mesh, sigma, h, T_fluid):
    """
    Semi-discrete system  dU/dt = B U + C  with

    B_ij = (-K_ij - h M_ij) / H_i
    C_i  = h T_fluid ell_i / 2 / H_i + s_i / 3
    """
    K, H = assemble_stiffness(mesh)
    M, ell = assemble_robin(mesh, name="air")
    s = source_vector(mesh, sigma)

    B = (-K - h * M) / H[:, None]
    C = h * T_fluid * ell / 2 / H + s / 3
    return B, C


def steady_state(B, C):
    """
    dU/dt = 0  <=>  B U = -C
    """
    return np.linalg.solve(B, -C)


def simulate(B, C, U0, dt, n_steps, every=100):
    """
    Explicit Euler  U^{n+1} = U^n + dt (B U^n + C); stores every `every`-th step
    """
    U = U0.copy()
    U_hist = [U.copy()]
    for step in range(1, n_steps + 1):
        U += dt * (B @ U + C)
        if step % every == 0:
            U_hist.append(U.copy())
    return U_hist


def write_vtk(filename, mesh, values):
    n_v, n_T = mesh.n_v, len(mesh.tri)
    with open(filename, "w") as f:
        f.write("# vtk DataFile Version 2.0\n")
        f.write("heat sink temperature\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        f.write(f"POINTS {n_v} double\n")
        for x, y in mesh.xy:
            f.write(f"{x} {y} 0.0\n")
        f.write(f"POLYGONS {n_T} {4 * n_T}\n")
        for i, j, k in mesh.tri:
            f.write(f"3 {i} {j} {k}\n")
        f.write(f"POINT_DATA {n_v}\n")
        f.write("SCALARS temperature double 1\n")
        f.write("LOOKUP_TABLE default\n")
        for v in values:
            f.write(f"{v}\n")


def write_vtk_series(prefix, mesh, U_hist):
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    for k, U in enumerate(U_hist):
        write_vtk(f"{prefix}_{k:04d}.vtk", mesh, U)


def plot_temperature(mesh, U, title):
    fig, ax = plt.subplots(figsize=(10, 3.5))
    tp = ax.tripcolor(mesh.xy[:, 0], mesh.xy[:, 1], mesh.tri, U,
                      shading="gouraud", cmap="inferno")
    fig.colorbar(tp, ax=ax, label="T")
    ax.set_aspect("equal")
    ax.set_title(title)


if __name__ == "__main__":
    sigma, h, T_fluid = 100.0, 0.1, 25.0

    mesh = Mesh("heatsink.msh")
    B, C = build_system(mesh, sigma, h, T_fluid)

    # steady state (direct solve)
    U_inf = steady_state(B, C)
    print(f"steady state: T_max = {U_inf.max():.3f}")
    write_vtk("heatsink_steady.vtk", mesh, U_inf)
    plot_temperature(mesh, U_inf, "Steady state")

    # time evolution with explicit Euler, starting at the fluid temperature
    # (dt must stay below 2/|lambda_max(B)|, about 1.1e-3 on this mesh)
    dt = 1e-3
    n_steps = 50000
    U_hist = simulate(B, C, np.full(mesh.n_v, T_fluid), dt, n_steps, every=500)
    write_vtk_series("solution_heatsink/solution", mesh, U_hist)
    plot_temperature(mesh, U_hist[-1], f"Explicit Euler, t = {n_steps * dt:.0f}")

    plt.show()
