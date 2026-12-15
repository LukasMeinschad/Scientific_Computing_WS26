// Exercise 3.3: Explicit Euler scheme for the 1D heat equation
// with periodic output of the numerical solution to a text file

//  T_i^{n+1} = T_i^n + dt/dx^2 * (T_{i+1}^n - 2 T_i^n + T_{i-1}^n)

// Initial value is T(0,x) = 350 - 100x + 200 sin(pi x)
// Dirichlet BC: T(t,0) = 350, T(t,1) = 250

// CFL condition: r = dt/dx^2 <= 1/2

// Output format (solution.txt):
//   first line:      # x  x_0 x_1 ... x_{N-1}
//   following lines: t   T_0 T_1 ... T_{N-1}
// one line every `output_every` time steps

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// constexpr for the BC values
constexpr double T_LEFT = 350.0;
constexpr double T_RIGHT = 250.0;

double initial_value(double x)
{
    return 350.0 - 100.0 * x + 200.0 * std::sin(M_PI * x);
}

// write one time level as a single line: t T_0 T_1 ... T_{N-1}
void write_time_level(std::ofstream &out, double t, const std::vector<double> &T)
{
    out << t;
    for (double value : T)
        out << " " << value;
    out << "\n";
}

void solve(int n_points, double dt, int n_steps, int output_every,
           const std::string &filename)
{
    const double dx = 1.0 / (n_points - 1);
    const double r = dt / (dx * dx);

    std::vector<double> x(n_points);
    for (int i = 0; i < n_points; ++i)
        x[i] = i * dx;

    // this opens the output file and checks
    std::ofstream out(filename);
    if (!out)
    {
        std::cerr << "Could not open " << filename << "\n";
        return;
    }
    out.precision(10);

    // header line with the grid points
    out << "# x";
    for (double xi : x)
        out << " " << xi;
    out << "\n";

    // Initial condition + BC values
    std::vector<double> T(n_points), T_old(n_points);
    for (int i = 0; i < n_points; ++i)
        T[i] = initial_value(x[i]);
    T.front() = T_LEFT;
    T.back() = T_RIGHT;

    write_time_level(out, 0.0, T); // write initial state

    for (int n = 1; n <= n_steps; ++n)
    {
        T_old = T; // copy previous time level
        for (int i = 1; i < n_points - 1; ++i)
        {
            T[i] = T_old[i] + r * (T_old[i + 1] - 2.0 * T_old[i] + T_old[i - 1]);
        }
        T.front() = T_LEFT;
        T.back() = T_RIGHT;

        // periodic write to the output every `output_every` time steps
        if (n % output_every == 0)
            write_time_level(out, n * dt, T);
    }

    std::cout << "r = dt/dx^2 = " << r
              << (r <= 0.5 ? "  (stable)" : "  (CFL violated)") << "\n";
    std::cout << "Wrote solution every " << output_every
              << " steps to " << filename << "\n";
}

int main()
{
    const int n_points = 15;
    const int n_steps = 200;
    const double dt = 0.001;
    const int output_every = 10;

    solve(n_points, dt, n_steps, output_every, "solution.txt");

    return 0;
}
