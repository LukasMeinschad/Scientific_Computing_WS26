Similar to **Exercise 1.5** we can extend the **Separation of Variables** together with the Fourier series to 2D to solve the problem:

$$\partial_t T = \partial_{xx} T + \partial_{yy} T, \qquad (x,y) \in (0,1)^2, \; t > 0$$

analytically. Here we have the boundary and initial conditions:

+ $T(t,x,y) = 350 - 100x$ on all four edges
+ $T(0,x,y) = 350 - 100x + 200\sin(\pi x)\sin(\pi y)$

Again we consider the steady state for $t \to \infty$, where $\partial_t T = 0$, which gives us

$$\partial_{xx} T_s + \partial_{yy} T_s = 0, \qquad T_s = 350 - 100x \text{ on the boundary}$$

The boundary values are already given by a linear function, for which both second derivatives are zero. Since the solution of this problem is unique, the steady state is

$$T_s(x,y) = 350 - 100x$$

We again subtract the steady state and define:

$$u(t,x,y) = T(t,x,y) - T_s(x,y)$$

Now $u$ also satisfies the heat equation, but this time with zero boundary values:

$$\partial_t u = \partial_{xx} u + \partial_{yy} u$$

with $u = 0$ on the boundary and $u(0,x,y) = 200\sin(\pi x)\sin(\pi y)$.

To solve this one again uses the separation of variables ansatz, setting $u(t,x,y) = G(t)X(x)Y(y)$. Inserting this and dividing by $G X Y$ gives

$$\frac{G'(t)}{G(t)} = \frac{X''(x)}{X(x)} + \frac{Y''(y)}{Y(y)}$$

The only difference to the 1D solution is now that we get two constants, one for $x$ and one for $y$, since each term depends on a different variable:

$$\frac{X''}{X} = -k^2\pi^2, \qquad \frac{Y''}{Y} = -l^2\pi^2, \qquad \frac{G'}{G} = -(k^2+l^2)\pi^2$$

The values of the constants follow from the zero boundary values, exactly as in 1D. And using our Fourier series we can write our general solution as:

$$u(t,x,y) = \sum_{k=1}^\infty \sum_{l=1}^\infty c_{kl}\, \sin(k\pi x)\sin(l\pi y)\, e^{-(k^2+l^2)\pi^2 t}$$

where $k, l \in \mathbb{N}$ are the indices of the Fourier modes in $x$- and $y$-direction. A little bit more difficult is now getting the coefficients $c_{kl}$, which are the Fourier sine coefficients of the initial condition:

$$c_{kl} = 4 \int_0^1 \int_0^1 u(0,x,y) \sin(k\pi x) \sin(l\pi y) \, dx \, dy$$

As our initial condition is again a single _mode_ $k=l=1$, this corresponds to $c_{11} = 200$ and all other $c_{kl} = 0$, giving us

$$u(t,x,y) = 200\sin(\pi x)\sin(\pi y)\,e^{-2\pi^2 t}$$

Adding our steady state back, $T(t,x,y) = T_s(x,y) + u(t,x,y)$, we get the analytical solution to the problem

$$T(t,x,y) = 350 - 100x + 200 \sin(\pi x) \sin(\pi y) e^{-2 \pi^2 t}$$

Compared to the 1D solution, the deviation from the steady state decays twice as fast ($e^{-2\pi^2 t}$ instead of $e^{-\pi^2 t}$), since heat can now also leave through the edges at $y = 0$ and $y = 1$.
