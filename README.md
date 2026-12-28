# Scientific Computing WS26: Exercises

The following **README** is a small write-up of all the exercises from the three parts of the lecture. Each **part of the lecture** has its accompanying folder with the source code, together with the figures in the `plots/` directory.

All run times were measured on my MacBook Pro with an Apple M1 (4 performance and 4 efficiency cores) and 8 GB of RAM.

| Exercises | Topic | Folder |
|---|---|---|
| 1.1–1.14 | Heat conduction | [exercises_heat_conduction](exercises_heat_conduction) |
| 2.1–2.7 | Geometry and finite elements | [exercises_geometry](exercises_geometry) |
| 3.1–3.5 | Efficiency and high-performance computing | [exercises_implementation_hpc](exercises_implementation_hpc) |

# Part 1: Heat conduction

## Exercises 1.1–1.4

The handwritten solutions with sketches are in [exercise_1_1-1_4.pdf](exercises_heat_conduction/exercise_1_1-1_4.pdf).

## Exercise 1.5

The explicit Euler centered difference scheme is

$$T_i^{n+1} = T_i^n + r (T_{i+1}^n - 2T_i^n + T_{i-1}^n), \qquad r = \frac{\Delta t}{\Delta x^2} \le \frac12$$

The implementation can be found in the [Python code](exercises_heat_conduction/exercise_1_5.py), together with a comparison to the [analytical solution](exercises_heat_conduction/analytical_solution_1_5.md):

$$T(t,x) = 350 - 100x + 200\sin(\pi x) e^{-\pi^2 t}$$

![Time evolution](exercises_heat_conduction/plots/heat_conduction_time_ev.png)

In this plot we can see that the numerical solution agrees well with the analytical solution, and that it approaches a steady state for $t\to\infty$.

**Violating the CFL condition**

Using a _von Neumann stability analysis_, we derived the CFL condition in the lecture:

$$\Delta t \le \frac{1}{2} \Delta x^2$$

Defining the ratio $r = \frac{\Delta t}{\Delta x^2}$ we can see that for $r=0.6$ our numerical solution begins to oscillate and blow up:

![CFL condition](exercises_heat_conduction/plots/heat_conduction_cfl.png)

These oscillations grow exponentially in time. At $t = 0.8$ the maximum errors are:

| $r$ | 0.25 | 0.5 | 0.55 | 0.6 |
|---|---|---|---|---|
| Maximum error | $1.2\cdot10^{-3}$ | $4.8\cdot10^{-3}$ | $3.2\cdot10^{5}$ | $2.6\cdot10^{21}$ |

![Error](exercises_heat_conduction/plots/heat_conduction_error.png)

## Exercise 1.6

I tried out different initial values using the following function:

$$T(0,x) = 350 - 100x + 200\sin(k \pi x), \quad k = 1,2,3$$

together with a constant initial value.

![Initial values](exercises_heat_conduction/plots/dirichlet_bc_time_evolution.png)

![Decay rates](exercises_heat_conduction/plots/dirichlet_bc_decay.png)

| Initial value | Measured decay rate |
|---|---|
| $k = 1$ | 9.88 |
| $k = 2$ | 39.59 |
| $k = 3$ | 89.40 |
| constant | 9.88 |

One can see here that the initial value has a strong influence on the decay rate. The more it oscillates in space, the faster it decays: the rate for $k=2$ is about 4 times larger than for $k=1$, and for $k=3$ about 9 times larger.

The reason for this is that for larger $k$ the hot and cold regions are closer together. The heat only has to travel a short distance and the temperature gradients are steeper, so the differences even out faster.

The constant initial value has a sharp jump at the right end, which is smoothed out very quickly. After that, only one wide bump is left, which decays with the same rate as $k=1$. The steady state is the same in all four cases, since it only depends on the boundary conditions.

## Exercise 1.7

Neumann boundary conditions impose the value of the derivative normal to the boundary:

$$-\partial_x T (t,0) = \eta_0, \quad \partial_x T(t,1) = \eta_1$$

To implement homogeneous Neumann boundary conditions on the right side of the rod, we want $\partial_x T(t,1)=0$. This can be implemented as $T_N = T_{N-1}$, giving us the following:

![Neumann condition](exercises_heat_conduction/plots/neumann_bc_time_evolution.png)

![Decay with Neumann condition](exercises_heat_conduction/plots/neumann_bc_decay.png)

The Neumann condition imposes that no heat flows through the right end, meaning the rod is perfectly insulated there. All excess heat has to leave through the left end, so the rod reaches a constant temperature of 350.

By analysing the decay rate, we can see that this also takes significantly longer, since heat can only leave through one end. The measured rate of 2.65 is slightly higher than the exact value $\pi^2/4 \approx 2.47$. This difference comes from the first order boundary condition: $T_N = T_{N-1}$ means that the slope is zero in the middle between the last two points, giving us a rod that is effectively shortened by $\Delta x/2$.

## Exercise 1.8

*The implicit Euler scheme is stable for all $\Delta t$ and $\Delta x$.* The handwritten version is in [exercise_1_8.pdf](exercises_heat_conduction/exercise_1_8.pdf).

## Exercise 1.9

In every time step we solve the linear system $(I - rA) T^{n+1} = T^n + F$, where $A$ has $-2$ on the diagonal and $1$ next to it, and $F$ contains the boundary values.

For 15 grid points, the explicit scheme is only stable for $\Delta t \le \Delta x^2/2 \approx 0.0026$:

![Time steps](exercises_heat_conduction/plots/implicit_explicit_time_steps.png)

The plots show that the explicit scheme is already unstable for $\Delta t = 0.004$, while the implicit scheme is still stable for $\Delta t = 0.1$. It is important to note here that stability does not mean that the method is accurate! For $\Delta t = 0.1$ the implicit solution is stable, but clearly too warm compared to the analytical solution.

![Time evolution](exercises_heat_conduction/plots/implicit_explicit_time_evolution.png)

## Exercise 1.10

The matrix is tridiagonal, with $a_i = 1 + 2r$ on the diagonal and $b_i = -r$ next to it. The Thomas algorithm solves the system $Au = f$ in two sweeps:

$$c_i = a_i - \frac{b_{i-1}^2}{c_{i-1}}, \qquad g_i = f_i - \frac{b_{i-1}}{c_{i-1}} g_{i-1}, \qquad u_i = \frac{g_i - b_i u_{i+1}}{c_i}$$

For a small test system, the result agrees with `numpy.linalg.solve` up to rounding errors ($2\cdot10^{-16}$).

![Thomas algorithm](exercises_heat_conduction/plots/implicit_euler_thomas_algorithm.png)

![Run time](exercises_heat_conduction/plots/thomas_speed_comparison.png)

The Thomas algorithm needs $O(n)$ operations, while a solver for full matrices needs $O(n^3)$. For small systems `numpy` is faster, mainly because it is implemented in a compiled language and the Thomas algorithm I programmed uses Python loops. For larger systems, the Thomas algorithm is clearly faster.

## Exercise 1.11

All three methods compute the solution of exercise 1.5 up to $t = 0.1$. The implicit methods use $\Delta t = 0.001$. The explicit method has to use smaller time steps on fine grids because of the CFL condition.

![Solutions](exercises_heat_conduction/plots/implicit_euler_solve_comparison.png)

![Run time](exercises_heat_conduction/plots/implicit_explicit_run_time.png)

- **Explicit Euler** is the fastest method on coarse grids. One time step costs $O(N)$, but the number of steps grows like $N^2$ because of the CFL condition, meaning it becomes rather slow on fine grids.
- **`solve`** treats the matrix as a full matrix with $O(N^3)$ operations and is the slowest method for $N = 1000$ (more than 2 s).
- **`solve_banded`** only uses the three diagonals. It needs $O(N)$ operations and always 100 time steps, and takes about 4 ms for $N = 1000$.

This example clearly shows how using a suitable solver for the given matrix structure can speed up the computation.

## Exercise 1.12

The scheme in two dimensions and its CFL condition are

$$T_{ij}^{n+1} = T_{ij}^n + \frac{\Delta t}{\Delta x^2}(T_{i+1,j}^n - 2T_{ij}^n + T_{i-1,j}^n) + \frac{\Delta t}{\Delta y^2}(T_{i,j+1}^n - 2T_{ij}^n + T_{i,j-1}^n)$$

$$\Delta t\left(\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2}\right) \le \frac12$$

As an initial condition I used $T(0,x,y) = 350 - 100x + 200 \sin(\pi x)\sin(\pi y)$ with $T = 350 - 100x$ on all edges. Similar to the 1D equation, using separation of variables together with a Fourier series, one can derive an [analytical solution](exercises_heat_conduction/analytical_solution_1_12.md):

$$T(t,x,y) = 350 - 100x + 200\sin(\pi x)\sin(\pi y) e^{-2\pi^2 t}$$

![Heatmaps](exercises_heat_conduction/plots/heat_2d_heatmaps.png)

![Surfaces](exercises_heat_conduction/plots/heat_2d_surfaces.png)

As a grid I used $41 \times 41$ points together with a time step of $\Delta t = 10^{-4}$, which satisfies the CFL condition. The solution decays to the steady state for $t \to \infty$ and agrees well with the analytical solution (the maximum error at the plotted times is 0.031).

## Exercise 1.13

![Initial values](exercises_heat_conduction/plots/heat_2d_initial_values.png)

![Equilibrium](exercises_heat_conduction/plots/heat_2d_equilibrium.png)

The initial value $x^2 + y^2$ satisfies the boundary conditions but is not an equilibrium, since $\Delta(x^2 + y^2) = 4 \ne 0$. The equilibrium, on the other hand, solves $\Delta u = 0$ with the same boundary values.

The first plot shows the time evolution for three different initial values, which all lead to the same equilibrium, since this only depends on the boundary conditions. The initial values only differ in how far they are from the equilibrium. After a short time they all decay with the same rate, which can be seen from the parallel lines in the following plot:

![Decay](exercises_heat_conduction/plots/heat_2d_decay.png)

## Exercise 1.14

The ADI scheme is implicit in only one direction at a time:

$$T_{ij}^{\ast} = T_{ij}^n + \frac{\Delta t}{\Delta x^2}(T_{i+1,j}^{\ast} - 2T_{ij}^{\ast} + T_{i-1,j}^{\ast})$$

$$T_{ij}^{n+1} = T_{ij}^{\ast} + \frac{\Delta t}{\Delta y^2}(T_{i,j+1}^{n+1} - 2T_{ij}^{n+1} + T_{i,j-1}^{n+1})$$

Both steps only need tridiagonal systems, which I solve with the Thomas algorithm of exercise 1.10. One time step costs $O(N)$ for $N$ grid points, the same as for explicit Euler.

![Stability](exercises_heat_conduction/plots/adi_stability.png)

The plots show both the explicit Euler method and the ADI scheme. The latter is still stable for $\Delta t = 0.01$, while the explicit Euler method blows up with the same time step.

Analysing the run time shows that, similar to the 1D equation, explicit Euler is faster on coarse grids, while the implicit ADI scheme is significantly faster on fine grids (about 15 times for $241 \times 241$ points). Again, it has to be noted that this run time analysis does not show anything about the accuracy!

![Run time](exercises_heat_conduction/plots/adi_run_time.png)

---

# Part 2: Geometry

## Exercises 2.1 and 2.2

I created the geometries with gmsh and saved the meshes in the file format 2.2:

- `lshape.msh`: an L-shaped domain with 116 vertices and 190 triangles
- `plate.msh`: a plate with a hole with 224 vertices and 379 triangles
- `simple.msh`: a plate with a hole from the OpenOlat template folder with 244 vertices and 419 triangles
- `test_geom.msh`: a rectangle with a small hole with 305 vertices and 542 triangles

[read_mesh.py](exercises_geometry/read_mesh.py) reads a `.msh` file and draws the triangulation. The interior vertices are black, and every named part of the boundary has its own color.

![Plate with a hole](exercises_geometry/plots/simple.png)

![L-shape](exercises_geometry/plots/lshape.png)

## Exercises 2.3 and 2.4

[finite_elements.py](exercises_geometry/finite_elements.py) reads `simple.msh` and writes `vtk_files/vertex_index.vtk`, where the value of every vertex is its index. The vertex numbers in the `.msh` file start at 1, so they are first converted to indices that start at 0.

We again consider the heat equation, now with $u = 0$ on the boundary $\partial\Omega$:

$$\partial_t u = \Delta u$$

To get the **weak formulation**, we multiply by a test function $\varphi$ with $\varphi = 0$ on $\partial\Omega$ and integrate by parts:

$$\int_\Omega (\partial_t u) \varphi  dx = -\int_\Omega \nabla u \cdot \nabla\varphi  dx$$

On the triangulation, every vertex $i$ gets a function $\varphi_i$ that is linear on each triangle, with $\varphi_i = 1$ at vertex $i$ and $\varphi_i = 0$ at all other vertices. On triangle $k$ we have

$$\varphi_i(x,y) = a_{ik} + b_{ik} x + c_{ik} y \quad \implies \quad \nabla\varphi_i = (b_{ik}, c_{ik})^T$$

Inserting $u = \sum_i u_i \varphi_i$ and testing with $\varphi_j$ gives $M\partial_t U = AU$ with

$$M_{ij} = \int_\Omega \varphi_i \varphi_j  dx$$

$$A_{ij} = -\int_\Omega \nabla\varphi_i \cdot \nabla\varphi_j  dx = -\sum_k V_k (b_{ik} b_{jk} + c_{ik} c_{jk})$$

where the sum goes over all triangles $k$ that include the vertices $i$ and $j$, and $V_k$ is the area of triangle $k$. To avoid inverting $M$, we use **mass lumping**, meaning we approximate it by a diagonal matrix with the entries $H_i$, the area of all triangles that include vertex $i$:

$$M_{ij} \approx H_i \delta_{ij} \quad \implies \quad \partial_t U = BU, \qquad B_{ij} = \frac{A_{ij}}{H_i}$$

The explicit Euler method is then:

$$U^{n+1} = U^n + \Delta t B U^n$$

The following plots show how the solution evolves over time for two different initial conditions, $u_0 = 1$ (top) and $u_0 = \sin(\pi x)\sin(\pi y)$ (bottom):

![Constant initial value](exercises_geometry/plots/heat_equation_constant.png)

![Sinusoidal initial value](exercises_geometry/plots/heat_equation_sinusoidal.png)

![Decay](exercises_geometry/plots/heat_equation_decay.png)

The heat leaves through the outer boundary and through the hole, so for $u_0 = 1$ the warmest regions are to the left and right of the hole. Similar to the other problems involving the heat equation, we can see that the initial condition influences the decay rate of the solution: $u_0 = 1$ and $u_0 = x^2 + y^2$ decay with the same rate after a short time, while $u_0 = \sin(\pi x)\sin(\pi y)$ decays about twice as fast.

The simulations are also saved as `.vtk` files in the `vtk_files` directory and can be visualized and animated with ParaView.

## Exercise 2.4 (slide 42)

The goal was to check the implementation with the **method of manufactured solutions**. The derivation can be found in [manufactured_solutions.md](exercises_geometry/manufactured_solutions.md).

With this method I checked the heat sink program, which includes both a source term and the Robin condition. As the exact solution I chose the smooth function

$$u_{ex}(x,y) = \sin(x)\cos(y)$$

and computed the source term and the boundary data for which it is the exact steady state:

$$s = -\Delta u_{ex} = 2\sin(x)\cos(y), \qquad g = u_{ex} + \frac{1}{h} \partial_n u_{ex}$$

Here $g$ replaces the constant $T_{fluid}$. The following plot shows the maximum error of the numerical solution compared to the manufactured solution for different mesh sizes:

![Convergence](exercises_geometry/plots/mms_convergence.png)

When the mesh size is halved, the error drops by a factor of about 4. This shows that we achieve second order convergence, which is expected for linear finite elements.

## Exercises 2.5 and 2.6

[heatsink.py](exercises_geometry/heatsink.py) creates the heat sink from the lecture with 7 fins, where the number, width and height of the fins are parameters.

![Heat sink mesh](exercises_geometry/plots/heatsink.png)

For this heat sink problem, we solve $\partial_t u = \Delta u + s$ with the source term $s = \sigma$ for $y \le 0.3$ (and $s = 0$ otherwise) and the Robin condition $\partial_n u = h (T_{fluid} - u)$ on the boundary $\partial\Omega$.

In the weak formulation, the test function is no longer zero on the boundary, so the boundary term from the integration by parts remains:

$$\int_\Omega (\partial_t u) \varphi  dx = -\int_\Omega \nabla u \cdot \nabla\varphi  dx + \int_{\partial\Omega} (\partial_n u) \varphi  ds + \int_\Omega s \varphi  dx$$

We insert the Robin condition into the boundary term, giving

$$\int_{\partial\Omega} (\partial_n u) \varphi  ds = h T_{fluid} \int_{\partial\Omega} \varphi  ds - h \int_{\partial\Omega} u \varphi  ds$$

We again insert $u = \sum_j u_j \varphi_j$ and test with $\varphi_i$. The new integrals are

$$\int_\Omega s \varphi_i  dx \approx \frac{H_i s_i}{3}, \qquad \int_{\partial\Omega} \varphi_i  ds = \frac{\ell_i}{2}$$

```math
R_{ij} = \int_{\partial\Omega} \varphi_i \varphi_j  ds = \begin{cases} \frac13 \ell_i & i = j \text{ on the boundary} \\ \frac16 |x_i - x_j| & i, j \text{ adjacent on the boundary} \\ 0 & \text{otherwise} \end{cases}
```

where $\ell_i$ is the length of the two boundary edges at vertex $i$ (and $\ell_i = 0$ for interior vertices).

With **mass lumping** as before, we get

$$H_i \partial_t u_i = \sum_j (A_{ij} - h R_{ij}) u_j + \frac{h T_{fluid} \ell_i}{2} + \frac{H_i s_i}{3}$$

Dividing by $H_i$ gives $\partial_t U = BU + S$. For the steady state we can set $\partial_t U = 0$ and simply solve the linear system $BU = -S$.

For $\sigma = 100$, $h = 0.1$ and $T_{fluid} = 25$ the steady state is:

![Steady state](exercises_geometry/plots/heatsink_steady.png)

The highest temperature is about 104.5 in the middle of the base plate, and the fins get cooler towards the top. Starting from $T_{fluid}$, we can see how the maximum temperature evolves over time and reaches the steady state:

![Maximum temperature](exercises_geometry/plots/heatsink_max_temperature.png)

## Exercise 2.7

I varied one parameter at a time and kept the others at their default values (7 fins, fin width 0.2, total height 1.5).

![Geometry study](exercises_geometry/plots/heatsink_study.png)

| Parameter | Range | Highest temperature |
|---|---|---|
| Number of fins | 2 to 12 | 159.0 to 83.1 |
| Fin width | 0.1 to 0.4 | 112.8 to 96.3 |
| Total height | 0.6 to 2.5 | 136.0 to 99.8 |

- **Number of fins:** has the largest effect, since every fin adds a lot of surface.
- **Fin width:** has the smallest effect. Wider fins hardly add surface, but they conduct the heat better towards the top.
- **Height:** only helps up to a point. From 2.0 to 2.5 the temperature only drops by 1, because the tips of long fins are already cool (36 for a height of 2.5) and give off little heat.

---

# Part 3: Efficiency and high-performance computing

## Exercises 3.1–3.3

I compile the C++ programs with Apple clang 21 and the options `-O3 -std=c++17`. Exercise 3.5 also uses OpenMP.

[exercise_3_2_3_3.cpp](exercises_implementation_hpc/exercise_3_2_3_3.cpp) implements the explicit Euler scheme of exercise 1.5 and writes every 10th time step to `solution.txt`. The file is then plotted with Python:

![Output of the C++ program](exercises_implementation_hpc/plots/cpp_solution.png)

For the speed comparison I measured only the time stepping, for a Python `for` loop, a `numpy` version and C++. Since the `for` loop is really slow, I could only do fewer time steps with it, so I compare the time per grid point update. The C++ and Python versions give the same solution up to rounding errors.

![Speed comparison](exercises_implementation_hpc/plots/speed_comparison.png)

Here one can clearly see that the compiled C++ program is the fastest, whereas the normal Python loop is really slow, because every operation has to be interpreted. As `numpy` uses compiled C code in the background, it provides a serious speedup compared to normal Python, especially on large grids. On small grids, the overhead of every `numpy` call takes up most of the time.

## Exercise 3.4

Both benchmarks are in [exercise_3_4.cpp](exercises_implementation_hpc/exercise_3_4.cpp). They use one core, and I take the fastest of 10 runs.

- **Copy (memory bound):** `b[i] = a[i]` with 320 MB per vector. Every element needs one read and one write of 8 bytes.
- **Quadrature (compute bound):** $\pi = \int_{-1}^1 2\sqrt{1-x^2} dx$ with the midpoint rule and $10^8$ points. Every point needs 8 operations and no data from memory.

I used 320 MB vectors because modern CPUs have cache memory located close to the processor cores, which stores copies of the data from frequently used memory locations. Normally there are the cache levels L1, L2 and L3 (sometimes also L4). To create a truly memory bound problem, I used vectors that do not fit into the cache.

| Benchmark | Measured | Theoretical maximum |
|---|---|---|
| Copy | 50–57 GB/s | about 68 GB/s |
| Quadrature | 8.4 GFLOPS | about 51 GFLOPS (one core) |

The copy benchmark already gets close to the memory bandwidth with a single core. The quadrature stays far below the theoretical maximum, because every addition to the sum has to wait for the previous one, so the compiler cannot vectorize the loop. Compiling with `-ffast-math` allows the compiler to reorder the sum, which reaches about 22.7 GFLOPS.

## Exercise 3.5

In [exercise_3_5.cpp](exercises_implementation_hpc/exercise_3_5.cpp) I parallelized the loop over the rows of the grid for the scheme of exercise 1.12. This is safe because every thread only reads the old time step and writes to different points. The parallel result is exactly the same as the sequential one for all grid sizes and thread counts.

The bandwidth counts one read and one write of 8 bytes per grid point:

$$\text{bandwidth} = \frac{16 N^2 n_{steps}}{\text{run time}}$$

![Bandwidth](exercises_implementation_hpc/plots/bandwidth.png)

| $N$ | Grid points | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 50 | 2500 | 52 GB/s | 10 GB/s | 5 GB/s |
| 200 | 40000 | 53 GB/s | 39 GB/s | 36 GB/s |
| 1000 | 1 million | 47 GB/s | 76 GB/s | 101 GB/s |
| 2000 | 4 million | 42 GB/s | 55 GB/s | 57 GB/s |
| 8000 | 64 million | 39 GB/s | 53 GB/s | 58 GB/s |

- **Small grids:** more threads are slower, because starting them in every time step takes longer than the calculation.
- **Medium grids:** most of the data fits into the L2 cache (12 MB), so 4 threads reach about 100 GB/s, more than the main memory could deliver. This value varies between runs (71 to 103 GB/s).
- **Large grids:** the bandwidth levels off at 53 to 58 GB/s for 2 and 4 threads. This is about the same as in the copy benchmark, so the problem is memory bound and more cores do not help.
