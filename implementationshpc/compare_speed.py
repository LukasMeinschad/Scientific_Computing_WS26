""" 
Compare the runtime of the Python solver (exercise 1_5.py) 
and the C++ solver (exercise_3_2.cpp)
"""
import subprocess
import sys
import time
from pathlib import Path 

ROOT = Path(__file__).resolve().parent.parent 
PY_SCRIPT = ROOT / "implementationshpc" / "exercise_1_5.py"
# The C++ program must be compiled beforehand in a normal terminal:
#   g++ -O2 -std=c++17 exercise_3_2.cpp -o exercise_3_2
CPP_EXE   = ROOT / "implementationshpc" / "exercise_3_2"

N_RUNS = 5 # Repeat across 5 runs

def time_command(cmd, cwd):
    """Run a command N_RUNS times and return the list of wall-clock times."""
    times = []
    for _ in range(N_RUNS):
        start = time.perf_counter()
        subprocess.run(cmd, cwd=cwd, check=True,
                       stdout=subprocess.DEVNULL)  # hide program output
        times.append(time.perf_counter() - start)
    return times

def report(name, times):
    print(f"{name:8s}  min = {min(times):.4f} s   "
          f"mean = {sum(times) / len(times):.4f} s")


if __name__ == "__main__":
    if not CPP_EXE.exists():
        sys.exit(f"{CPP_EXE.name} not found - compile it first (see top of file)")

    t_py  = time_command([sys.executable, str(PY_SCRIPT)], cwd=PY_SCRIPT.parent)
    t_cpp = time_command([str(CPP_EXE)], cwd=CPP_EXE.parent)

    report("Python", t_py)
    report("C++", t_cpp)
    print(f"Speedup (min/min): {min(t_py) / min(t_cpp):.1f}x")