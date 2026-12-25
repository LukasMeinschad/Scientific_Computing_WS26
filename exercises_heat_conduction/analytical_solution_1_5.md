For **Exercise 1.5** we consider the problem

$$\partial_t T = \partial_{xx} T, \quad x \in (0,1), \; t > 0$$

With boundary and initial conditions:

+ $T(t,0) = 350$ 
+ $T(t,1) = 250$
+ $T(0,x) = 350 - 100x + 200 \sin(\pi x)$ 

To solve this equation analytically we can assume a steady state for $t \to \infty$ where the temperature should stop changing:

$$\partial_t T = 0 \implies T_s''(x) = 0 \implies T_s(x) = a + bx$$

Here the boundary conditions give us $a = 350$ and $a + b = 250 \implies b = -100$:

$$T_s(x) = 350 - 100x$$

We then define $u(t,x) = T(t,x) - T_s(x)$. Since $\partial_t T_s = 0$ and $T_s'' = 0$, $u$ satisfies the same equation, now with zero boundary values:

$$\partial_t u = \partial_{xx} u, \quad u(t,0) = u(t,1) = 0, \quad u(0,x) = 200 \sin(\pi x)$$

Basically this equation can then be solved by **Separation of variables**, for the derivation I cite Wikipedia here :)

https://en.wikipedia.org/wiki/Heat_equation#Solving_the_heat_equation_using_Fourier_series

The general solution can be written using a Fourier series, in the end one obtains the result

$$u(t,x) = \sum_{k=1}^\infty c_k \sin(k \pi x) e^{-k^2 \pi^2 t}$$

where $k \in \mathbb{N}$ is the index of the Fourier mode (the number of half sine waves on the interval $[0,1]$) and $c_k$ is the amplitude of this mode, i.e. the Fourier sine coefficient of the initial condition:

$$c_k = 2 \int_0^1 u(0,x) \sin(k \pi x) \, dx$$

Finally, using our initial condition $u(0,x) = 200 \sin(\pi x)$, which is already a single sine mode, one finds that $c_1 = 200$ and $c_k = 0$ for $k \ge 2$, giving us the solution

$$u(t,x) = 200 \sin(\pi x) e^{-\pi^2 t}$$

And adding our steady state back, we find our original solution $T(t,x) = T_s(x) + u(t,x)$ as

$$T(t,x) = 350 - 100x + 200 \sin(\pi x) e^{-\pi^2 t}$$

For $t \to \infty$ the exponential term vanishes and the solution approaches the steady state $T_s(x)$, as assumed in the beginning.
