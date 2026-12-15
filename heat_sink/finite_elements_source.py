import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "geometry"))
from read_mesh import read_msh2
import numpy as np
import matplotlib.pyplot as plt


class point:
    def __init__(self, _x, _y):
        self.x = _x
        self.y = _y

class line:
    def __init__(self, _i1, _i2, _tag):
        self.i1 = _i1
        self.i2 = _i2
        self.tag = _tag          # physical group --> air

class triangle:
    def __init__(self, _i1, _i2, _i3):
        self.i1 = _i1
        self.i2 = _i2
        self.i3 = _i3


def read_mesh(filename, points, triangles, lines):
    names, nodes, edges, tris = read_msh2(filename)

    # change from 1 -> 0 based
    index = {}
    for k, nid in enumerate(sorted(nodes)):
        index[nid] = k
        x, y = nodes[nid]
        points.append(point(x, y))

    for a, b, c in tris:
        triangles.append(triangle(index[a], index[b], index[c]))

    for a, b, tag in edges:
        lines.append(line(index[a], index[b], names[tag]))


def area_triangle(p1, p2, p3):
    return 0.5 * abs((p2.x - p1.x) * (p3.y - p1.y) - (p3.x - p1.x) * (p2.y - p1.y))


def compute_bc(i, t, points):
    """
    phi_i(x, y) = a + b x + c y on triangle t  ->  grad phi_i = (b, c)
    (unchanged from the template)
    """
    if i == t.i1:
        p1, p2, p3 = points[t.i1], points[t.i2], points[t.i3]
    elif i == t.i2:
        p1, p2, p3 = points[t.i2], points[t.i1], points[t.i3]
    else:
        p1, p2, p3 = points[t.i3], points[t.i1], points[t.i2]

    det = np.dot([1, 1, 1], np.cross([p1.x, p2.x, p3.x], [p1.y, p2.y, p3.y]))
    b = (p2.y - p3.y) / det
    c = (p3.x - p2.x) / det
    return b, c

def compute_H(points, triangles):
    """
    H_i = sum of the areas of all triangles that contain vertex i
    """
    H = np.zeros(len(points))
    for t in triangles:
        area = area_triangle(points[t.i1], points[t.i2], points[t.i3])
        for i in (t.i1, t.i2, t.i3):
            H[i] += area
    return H


def assemble_A(points, triangles):
    """
    A_ij = - sum_(triangle k with i and j) |T_k| (b_ik b_jk + c_ik c_jk)

    Loop over the triangles (not over i and j): every triangle only
    couples its own three vertices, so it adds a 3x3 block to A.
    """
    n_v = len(points)
    A = np.zeros((n_v, n_v))
    for t in triangles:
        area = area_triangle(points[t.i1], points[t.i2], points[t.i3])
        vertices = (t.i1, t.i2, t.i3)
        for i in vertices:
            b_i, c_i = compute_bc(i, t, points)
            for j in vertices:
                b_j, c_j = compute_bc(j, t, points)
                A[i, j] -= area * (b_i * b_j + c_i * c_j)
    return A

def assemble_robin(points, lines, name="air"):
    """
    Robin boundary term:

        int_dOmega phi_i phi_j  ~  1/3 l_i       if i = j on the boundary
                                   1/6 |x_i-x_j| if i, j adjacent on the boundary
                                   0             otherwise

        int_dOmega phi_i        ~  1/2 l_i

    l_i = sum of the lengths of the (two) boundary edges at vertex i.
    """
    n_v = len(points)
    R = np.zeros((n_v, n_v))
    ell = np.zeros(n_v)
    for l in lines:
        if l.tag != name:            # Robin only on the air boundary
            continue
        p1, p2 = points[l.i1], points[l.i2]
        length = np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

        R[l.i1, l.i1] += length / 3
        R[l.i2, l.i2] += length / 3
        R[l.i1, l.i2] += length / 6
        R[l.i2, l.i1] += length / 6

        ell[l.i1] += length
        ell[l.i2] += length
    return R, ell



def source(points, sigma):
    """
    s(x, y) = sigma if y <= 0.3, 0 otherwise  
    """
    s = np.zeros(len(points))
    for i, p in enumerate(points):
        if p.y <= 0.3:
            s[i] = sigma
    return s

def assemble_system(points, triangles, lines, sigma, h, T_fluid):
    """
    H_i dU_i/dt = sum_j A_ij u_j  - h sum_j R_ij u_j  + h T_fluid l_i/2  + 1/3 H_i s_i

    divide by H_i:   dU/dt = B U + S
    """
    H = compute_H(points, triangles)
    A = assemble_A(points, triangles)
    R, ell = assemble_robin(points, lines)
    s = source(points, sigma)

    n_v = len(points)
    B = np.zeros((n_v, n_v))
    S = np.zeros(n_v)
    for i in range(n_v):
        B[i, :] = (A[i, :] - h * R[i, :]) / H[i]
        S[i] = h * T_fluid * ell[i] / 2 / H[i] + s[i] / 3
    return B, S

def explicit_euler(B, S, U0, dt, n_steps, every=500):
    U = U0.copy()
    U_hist = [U.copy()]
    for step in range(1, n_steps + 1):
        U = U + dt * (B @ U + S)
        if step % every == 0:
            U_hist.append(U.copy())
    return U_hist


def steady_state(B, S):
    """ 
    Corresponds to solvigng dU/dt = 0
    """
    return np.linalg.solve(B, -S)

def write_vtk(filename, points, triangles, values):
    with open(filename, "w") as f:
        f.write("# vtk DataFile Version 2.0\n")
        f.write("heat sink\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        f.write(f"POINTS {len(points)} double\n")
        for p in points:
            f.write(f"{p.x} {p.y} 0.0\n")
        f.write(f"POLYGONS {len(triangles)} {4 * len(triangles)}\n")
        for t in triangles:
            f.write(f"3 {t.i1} {t.i2} {t.i3}\n")
        f.write(f"POINT_DATA {len(points)}\n")
        f.write("SCALARS temperature double 1\n")
        f.write("LOOKUP_TABLE default\n")
        for v in values:
            f.write(f"{v}\n")


def plot_temperature(points, triangles, U, title):
    x = [p.x for p in points]
    y = [p.y for p in points]
    tris = [[t.i1, t.i2, t.i3] for t in triangles]
    plt.figure(figsize=(10, 3.5))
    plt.tripcolor(x, y, tris, U, shading="gouraud", cmap="inferno")
    plt.colorbar(label="T")
    plt.gca().set_aspect("equal")
    plt.title(title)


if __name__ == "__main__":
    sigma, h, T_fluid = 100.0, 0.1, 25.0

    points, triangles, lines = [], [], []
    read_mesh("heatsink.msh", points, triangles, lines)

    B, S = assemble_system(points, triangles, lines, sigma, h, T_fluid)

    # print parameters of the mesh
    print(f"points: {len(points)}, triangles: {len(triangles)}, lines = {len(lines)}")
    print("boundary tags:", set(l.tag for l in lines))

    # Verfication steps:
    # Compute bc on one particular triangle
    t = triangles[0]
   
    bc = [compute_bc(i, t, points) for i in (t.i1, t.i2, t.i3)]

    for i, (b,c) in zip((t.i1, t.i2, t.i3), bc):
        print(f"vertex {i}: b = {b:.3f}, c = {c:.3f}")

    print("sum b (should be 0):", sum(b for b, _ in bc))
    print("sum c (should be 0):", sum(c for _, c in bc))

    # Test with manifactured solution

    def 

:
    pass
    # steady state
    U_inf = steady_state(B, S)
    print(f"steady state: T_max = {U_inf.max():.3f}")
    write_vtk("heatsink_steady.vtk", points, triangles, U_inf)
    plot_temperature(points, triangles, U_inf, "Steady state")

    # explicit Euler (stable for dt < 2/|lambda_max(B)| ~ 1.1e-3 on this mesh)
    dt, n_steps = 1e-3, 50000
    U0 = np.full(len(points), T_fluid)
    U_hist = explicit_euler(B, S, U0, dt, n_steps)
    os.makedirs("solution_heatsink", exist_ok=True)
    for k, U in enumerate(U_hist):
        write_vtk(f"solution_heatsink/solution_{k:04d}.vtk", points, triangles, U)
    plot_temperature(points, triangles, U_hist[-1], f"Explicit Euler, t = {n_steps * dt:.0f}")

    
