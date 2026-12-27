// (3.5) Use OpenMP to parallelize your implementation of the explicit Euler scheme for
// the two-dimensional heat equation. Report the achieved memory bandwidth as a
// function of the number of grid points.
//
// Explicit Euler scheme (see exercise 1.12):
// T_ij^{n+1} = T_ij^n + rx * (T_{i+1,j}^n - 2 T_ij^n + T_{i-1,j}^n)
//                     + ry * (T_{i,j+1}^n - 2 T_ij^n + T_{i,j-1}^n)
// with rx = Delta t / Delta x^2 and ry = Delta t / Delta y^2

// Initial values and Dirichlet boundary conditions:
// T(0,x,y) = 350 - 100x + 200 sin(pi x) sin(pi y)
// T(t,x,y) = 350 - 100x on all four edges

// For compiling with apple silicon
// one needs the $ brew install libomp
// and then include it when compiling
// Compile: g++ -O3 -std=c++17 -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include
//              -L/opt/homebrew/opt/libomp/lib -lomp exercise_3_5.cpp -o exercise_3_5

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <vector>
using namespace std;

const double rx = 0.2, ry = 0.2;

// initial values, the point (x_i, y_j) is stored
// as T[j + N*i]
vector<double> initial_values(int N)
{
    vector<double> T(N * N);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
        {
            double x = double(i) / (N - 1);
            double y = double(j) / (N - 1);
            T[j + N * i] = 350.0 - 100.0 * x + 200.0 * sin(M_PI * x) * sin(M_PI * y);
        }
    return T;
}
// Do n_steps time steps, the boundary values are not changed
void explicit_euler(vector<double> &T, vector<double> &T_old, int N, int n_steps, int n_threads)
{
    // only the main thread runs outer time stepping loop
    for (int n = 0; n < n_steps; n++)
    {
        swap(T, T_old); // takes two references and swaps them in-place
        // OpenMP wakes up a team of n_threads
#pragma omp parallel for num_threads(n_threads)
        for (int i = 1; i < N - 1; i++)
            // since pragma sits above, OpenMP splits the rows 1,...,N-2 among the threads
            // each thread then runs the inner j loop
            for (int j = 1; j < N - 1; j++)
            {
                int k = j + N * i; // k +- N is i +- 1, k +- 1 is j +- 1
                T[k] = T_old[k] + rx * (T_old[k + N] - 2.0 * T_old[k] + T_old[k - N]) + ry * (T_old[k + 1] - 2.0 * T_old[k] + T_old[k - 1]);
            }
    }
}

int main()
{
    ofstream out("bandwidth.txt"); // one line is N n_threads bandwidth
    for (int N : {50, 100, 200, 500, 1000, 2000, 4000, 8000})
    {
        const int n_steps = max(4, 400000000 / (N * N));
        const vector<double> T_0 = initial_values(N);
        vector<double> T_sequential;

        for (int n_threads : {1, 2, 4})
        {
            vector<double> T, T_old;
            double best = 1e10; // fastest of 3 runs
            for (int run = 0; run < 3; run++)
            {
                T = T_0;
                T_old = T_0;
                double start = omp_get_wtime();
                explicit_euler(T, T_old, N, n_steps, n_threads);
                best = min(best, omp_get_wtime() - start);
            }

            // The parallel result has to be the same as the sequential result
            if (n_threads == 1)
                T_sequential = T;
            bool correct = (T == T_sequential);

            // One read and one write of 8 bytes per grid point
            double bandwidth = 16.0 * N * N * n_steps / best * 1e-9;
            out << N << " " << n_threads << " " << bandwidth << "\n";
            cout << "N = " << N << ", threads = " << n_threads << ": " << bandwidth
                 << " GB/s, same as sequential: " << (correct ? "yes" : "no") << "\n";
        }
    }
    return 0;
}
