// (3.4) Implement the two examples from the lecture (the memory bound copy
// benchmark and the compute bound quadrature benchmark) and report their
// performance on your system. Make sure to report what hardware you are using.
//
// Both benchmarks use only one core
//
// Compile: g++ -O3 -std=c++17 exercise_3_4.cpp -o exercise_3_4

// Hardware of me: MacBook Pro, Apple M1 (4 performance + 4 efficiency cores), 8 GB ram

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
using namespace std;

const int N_RUNS = 10; // fastest of 10

// Copy benchmark (memory bound): b[i] = a[i]
void copy_benchmark()
{
    const long n = 40000000; // Big vector thats larger than the cache
    vector<double> a(n, 1.0), b(n, 0.0);

    double best = 1e10;
    for (int run = 0; run < N_RUNS; run++)
    {
        auto start = chrono::steady_clock::now();
        for (long i = 0; i < n; i++)
            b[i] = a[i];
        chrono::duration<double> time = chrono::steady_clock::now() - start;
        best = min(best, time.count());
        volatile double result = b[n / 2]; // use the result of every run
        // volatile keyword tells the compiler not to optimize away, cache or reorder the reads
    }

    // One read and one write of 8 bytes per element
    cout << "Copy:       " << 2.0 * 8.0 * n / best * 1e-9 << " GB/s"
         << " (correct: " << (a == b ? "yes" : "no") << ")\n";
}

// For the quadrature benchmark we consider the integral
// int_{-1}^{1} 2 sqrt{1 - x^2} dx = pi
// By the midpoint rule we approximate via deltax sum_{i=1}^n f(m_i)
// where m_i is the midpoint
// meaning we take h = 2/n and x_i = -1 + (i + 1/2) h

void quadrature_benchmark()
{
    const long n = 100000000;
    const double h = 2.0 / n;

    double best = 1e10, pi = 0.0;
    for (int run = 0; run < N_RUNS; run++)
    {
        double sum = 0.0;
        auto start = chrono::steady_clock::now();
        for (long i = 0; i < n; i++)
        {
            double x = -1.0 + (i + 0.5) * h;
            sum += 2.0 * sqrt(1.0 - x * x);
        }
        chrono::duration<double> time = chrono::steady_clock::now() - start;
        best = min(best, time.count());
        volatile double result = sum; // use the result of every run
        pi = h * sum;
    }

    // 8 operations per point: 4 additions/subtractions, 3 multiplications, 1 square root
    cout << "Quadrature: " << 8.0 * n / best * 1e-9 << " GFLOPS"
         << " (error of pi: " << abs(pi - M_PI) << ")\n";
}

int main()
{
    copy_benchmark();
    quadrature_benchmark();
    return 0;
}