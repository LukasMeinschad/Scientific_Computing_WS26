// (3.2) Implement the program from exercise (1.5) in C++. Compare the performance of
// both implementations.
// (3.3) Adapt the C++ program such that the numerical solution is periodically written
// to a text file
//
// Explicit Euler scheme for the 1D heat equation, r = dt/dx^2 <= 1/2
// T_i^{n+1} = T_i^n + r * (T_{i+1}^n - 2 T_i^n + T_{i-1}^n)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
using namespace std;

const double r = 0.25;

// T(0,x) = 350 - 100x + 200 sin(pi x), includes the boundary values 350 and 250
vector<double> initial_values(int n_points)
{
    vector<double> T(n_points);
    for (int i = 0; i < n_points; i++)
    {
        double x = double(i) / (n_points - 1);
        T[i] = 350.0 - 100.0 * x + 200.0 * sin(M_PI * x);
    }
    return T;
}

// Do n_steps time steps, the first and the last point are never changed
void explicit_euler(vector<double> &T, int n_steps)
{
    vector<double> T_old = T;
    const int n_points = T.size();
    for (int n = 0; n < n_steps; n++)
    {
        swap(T, T_old);
        for (int i = 1; i < n_points - 1; i++)
            T[i] = T_old[i] + r * (T_old[i + 1] - 2.0 * T_old[i] + T_old[i - 1]);
    }
}

int main()
{
    // Exercise 3.3: write every 10th time step, one line is t T_0 T_1 ... T_{N-1}
    const int n_points = 15;
    const double dt = r / ((n_points - 1) * (n_points - 1));
    vector<double> T = initial_values(n_points);
    ofstream solution("solution.txt");
    solution.precision(15);
    for (int n = 0; n <= 200; n += 10)
    {
        solution << n * dt;
        for (double value : T)
            solution << " " << value;
        solution << "\n";
        explicit_euler(T, 10);
    }

    // Exercise 3.2: time per grid point update in ns, fastest of 5 runs
    ofstream times("cpp_times.txt");
    for (int N : {100, 1000, 10000, 100000, 1000000})
    {
        const int n_steps = 200000000 / N;
        double best = 1e10;
        for (int run = 0; run < 5; run++)
        {
            vector<double> U = initial_values(N);
            auto start = chrono::steady_clock::now();
            explicit_euler(U, n_steps);
            chrono::duration<double> time = chrono::steady_clock::now() - start;
            best = min(best, time.count());
            // Using the result prevents the compiler from removing the calculation
            cout << "N = " << N << ", T(x=1/2) = " << U[N / 2] << "\n";
        }
        times << N << " " << best / (double(N) * n_steps) * 1e9 << "\n";
    }
    return 0;
}
