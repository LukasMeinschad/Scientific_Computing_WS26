// Explicit Euler scheme for the 1D heat equation

//  T_i^{n+1} = T_i^n + dt/dx^2 * (T_{i+1}^n - 2 T_i^n + T_{i-1}^n)

// Initial value is T(0,x) = 350 - 100x + 200 sin(pi x)
// Dirichlet BC: T(t,0) = 350, T(t,1) = 250

// CFL condition: r = dt/dx^2 <= 1/2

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

struct Result
{
    // struct is a class with
    // all public members by default
    std::vector<double> x;
    std::vector<std::vector<double>> time_evolution;
};

Result solve(int n_points, double dt, int n_steps)
{
    Result res;
    // Resize -> change the size of the vector to n_points
    res.x.resize(n_points);

    const double dx = 1.0 / (n_points - 1);
    for (int i = 0; i < n_points; ++i)
        res.x[i] = i * dx; // fill the vector x

    // Initial condition + BC values
    std::vector<double> T(n_points), T_old(n_points);
    for (int i = 0; i < n_points; ++i)
        T[i] = initial_value(res.x[i]);
    T.front() = T_LEFT; // left BC
    T.back() = T_RIGHT; // right BC

    res.time_evolution.push_back(T);

    const double r = dt / (dx * dx); // CFL condition

    for (int n = 0; n < n_steps; ++n)
    {
        T_old = T; // copy previous time level
        for (int i = 1; i < n_points - 1; ++i)
        {
            T[i] = T_old[i] + r * (T_old[i + 1] - 2.0 * T_old[i] + T_old[i - 1]);
        }
        T.front() = T_LEFT;              // left BC
        T.back() = T_RIGHT;              // right BC
        res.time_evolution.push_back(T); // store the new time level
    }
    return res;
}

void write_csv(const std::string &filename,
               const std::vector<double> &x,
               const std::vector<std::vector<double>> &rows)
{
    std::ofstream out(filename);
    out.precision(10);
    for (size_t i = 0; i < x.size(); ++i)
        out << x[i] << (i + 1 < x.size() ? "," : "\n");
    for (const auto &row : rows)
        for (size_t i = 0; i < row.size(); ++i)
            out << row[i] << (i + 1 < row.size() ? "," : "\n");
}

int main()
{
    // ---- Part 1: time evolution for a stable time step ----
    const int n_points = 15;
    const int n_steps = 200;
    double dt = 0.001;

    Result res = solve(n_points, dt, n_steps);

    // keep every 10th time step (like the Python version)
    std::vector<std::vector<double>> every_10th;
    for (size_t n = 0; n < res.time_evolution.size(); n += 10)
        every_10th.push_back(res.time_evolution[n]);
    write_csv("time_evolution.csv", res.x, every_10th);

    std::cout << "r = dt/dx^2 = " << dt * (n_points - 1) * (n_points - 1) << "\n";
    std::cout << "Wrote " << every_10th.size() << " time levels to time_evolution.csv\n";

    return 0;
}
