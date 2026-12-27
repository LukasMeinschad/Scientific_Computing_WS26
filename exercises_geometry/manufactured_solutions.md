In order to check that our implementation is correct, we can use the **method of manufactured solutions**.

Basically we choose a solution, compute the source term $s$ that makes it a valid solution, run the program and compare the result with it.

We have the equation:

$$\partial_t u = \Delta u + s \quad \text{ in } \Omega$$

with $\partial_n u = h(g-u)$ on the air boundary and $\partial_n u = 0$ at the bottom. Here $g$ replaces the constant $T_{fluid}$, because the manufactured solution needs a value that varies along the boundary.

For the heat sink, the fixed condition is at the bottom $y=0$ where no heat flows through

$$\partial_n u = 0 \implies \partial_y u = 0 \text{ at } y = 0$$

As an ansatz we choose a product function of both $x$ and $y$

$$u_{ex}(x,y) = X(x)Y(y) \implies \partial_y u_{ex} = X(x) Y'(y)$$

What we now need is $Y'(0)=0$:

+ $Y(y) = \cos(y)$ gives $Y'(y) = - \sin(y)$ with $\sin(0) = 0$ which works
+ For $X(x)$ we choose $\sin(x)$ which is smooth and easy to differentiate

Meaning our solution is:

$$u_{ex}(x,y) = \sin(x) \cos(y)$$

Computing the derivatives:

$$\partial_x u_{ex}=\cos(x)\cos(y), \qquad \partial_y u_{ex}=-\sin(x)\sin(y)$$

$$\partial_x^2 u_{ex}=-\sin(x)\cos(y), \qquad \partial_y^2 u_{ex}=-\sin(x)\cos(y)$$

The steady state satisfies $0 = \Delta u + s$ giving us

$$s = -\Delta u_{ex} = -(\partial_x^2 u_{ex} + \partial_y^2 u_{ex})$$

$$s = 2 \sin(x) \cos(y)$$

Now we have the Robin condition $\partial_n u = h(g-u)$, which we can solve for $g$

$$g = u_{ex} + \frac{1}{h}\partial_n u_{ex}$$

We have $\partial_n u_{ex} = n_x \partial_x u_{ex} + n_y \partial_y u_{ex}$ giving us our $g$

$$g = \sin(x)\cos(y) + \frac{1}{h}\left(n_x \cos(x)\cos(y) - n_y \sin(x)\sin(y)\right)$$

With this $s$ and $g$, $u_{ex}$ is the exact steady state of the heat sink problem. We can run our program and compare the result with $u_{ex}$ to verify our implementation.   