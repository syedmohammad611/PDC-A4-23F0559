# Parallel Performance Analyzer — Prime Counting (`PDC-A4-23F0559`)

## Overview
This project benchmarks and analyzes the parallel performance of **Option 2: Count of primes up to $n$** across problem sizes $n \in \{10^6, 10^7, 10^8\}$ and worker counts $p \in \{1, 2, 4, 8\}$.

- **Serial baseline (`T_S`)**: Single-threaded cache-blocked segmented Sieve of Eratosthenes using vectorized NumPy boolean slicing (`SEGMENT_SIZE = 524,288`).
- **Parallel implementation (`T_P`)**: `multiprocessing.Pool` partitioning $[\lfloor\sqrt{n}\rfloor + 1, n]$ into load-balanced sub-intervals across $p$ worker processes, with local base-prime caching (`@lru_cache`) to minimize inter-process communication overhead.
- **Pipeline**: One command runs all 5 repeats per $(n, p)$ pair, stores raw timings, computes speedup, efficiency, cost, total overhead, Amdahl serial fraction, and isoefficiency estimates, and generates all figures.

---

## Machine Specifications
| Component | Specification |
|---|---|
| **CPU** | AMD Ryzen 5 3600 6-Core Processor (6 Cores / 12 Threads) |
| **RAM** | 16 GB (16,294 MB) |
| **OS** | Microsoft Windows 10 Enterprise (Build 19045) |
| **Python** | Python 3.11.9 (`numpy`, `pandas`, `matplotlib`) |

---

## Setup & Execution
Install dependencies and run the full benchmark, metrics engine, and plotting pipeline with a single command:

```bash
pip install -r requirements.txt
python src/main.py
```

---

## Results (Terminal Output)

```text
------------------------------------------------------------------------------------------------
          n |  p |   T_S (s) |   T_P (s) | Speedup |  Effic. |  Cost (s) |   T_o (s) | f (Amdahl)
------------------------------------------------------------------------------------------------
  1,000,000 |  1 |   0.00112 |   0.00129 |   0.867 |   0.867 |   0.00129 |   0.00017 |        N/A
  1,000,000 |  2 |   0.00112 |   0.00094 |   1.188 |   0.594 |   0.00189 |   0.00077 |     0.6830
  1,000,000 |  4 |   0.00112 |   0.00202 |   0.555 |   0.139 |   0.00809 |   0.00697 |     2.0686
  1,000,000 |  8 |   0.00112 |   0.00167 |   0.672 |   0.084 |   0.01338 |   0.01225 |     1.5587
 10,000,000 |  1 |   0.01532 |   0.01533 |   1.000 |   1.000 |   0.01533 |   0.00001 |        N/A
 10,000,000 |  2 |   0.01532 |   0.00845 |   1.813 |   0.907 |   0.01690 |   0.00158 |     0.1031
 10,000,000 |  4 |   0.01532 |   0.00500 |   3.063 |   0.766 |   0.02001 |   0.00469 |     0.1019
 10,000,000 |  8 |   0.01532 |   0.00988 |   1.551 |   0.194 |   0.07905 |   0.06373 |     0.5942
100,000,000 |  1 |   0.23852 |   0.23855 |   1.000 |   1.000 |   0.23855 |   0.00004 |        N/A
100,000,000 |  2 |   0.23852 |   0.13673 |   1.744 |   0.872 |   0.27345 |   0.03493 |     0.1465
100,000,000 |  4 |   0.23852 |   0.07580 |   3.147 |   0.787 |   0.30321 |   0.06469 |     0.0904
100,000,000 |  8 |   0.23852 |   0.10613 |   2.247 |   0.281 |   0.84907 |   0.61056 |     0.3657
------------------------------------------------------------------------------------------------

[Bonus] Estimated problem size n to maintain E >= 0.60:
  p =  2: n ~ 1,043,840 (1.04e+06, interpolated)
  p =  4: n ~ 5,439,794 (5.44e+06, interpolated)
  p =  8: n ~ 461,460,824,705 (4.61e+11, extrapolated)
  Doubling p (4 -> 8) requires ~84830.57x larger n; projecting to p = 16 gives n ~ 39,145,986,075,247,688 (3.91e+16)
```

---

## Generated Figures

### Combined Performance Dashboard
![Performance Dashboard](figures/dashboard.png)

### Execution Time vs. Processes ($p$)
![Execution Time vs p](figures/time_vs_p.png)

### Speedup vs. Processes ($p$)
![Speedup vs p](figures/speedup_vs_p.png)

### Efficiency vs. Processes ($p$)
![Efficiency vs p](figures/efficiency_vs_p.png)

### Total Overhead ($T_o$) vs. Processes ($p$)
![Total Overhead vs p](figures/overhead_vs_p.png)

---

## Performance Analysis

The measured results across $n \in \{10^6, 10^7, 10^8\}$ and $p \in \{1, 2, 4, 8\}$ show a clear transition between overhead-dominated execution at small inputs and compute-bound parallel scaling at larger problem sizes.

### Overhead Sources
Total overhead $T_o = p \cdot T_P - T_S$ captures all work and idle cycles absent from the serial baseline. Three main sources appear in our multiprocessing sieve:
1. **IPC and task scheduling latency**: On Windows, `multiprocessing.Pool.map` serializes task tuples and wakes worker processes over named pipes, then waits at an implicit reduction barrier before summing counts. At $n = 10^6$ ($T_S = 1.12\text{ ms}$), this fixed dispatch latency exceeds the computational work itself, keeping $T_P \ge 0.94\text{ ms}$ and causing $T_o$ to grow monotonically from $0.17\text{ ms}$ ($p=1$) to $12.25\text{ ms}$ ($p=8$).
2. **Redundant setup work**: Computing base primes up to $\lfloor\sqrt{n}\rfloor$ is replicated in the parent and cached locally per worker to avoid pickling large integer lists, adding a small serial setup term.
3. **Memory-bandwidth and cache contention**: Each worker sweeps a `524,288`-byte boolean array inside NumPy's strided slicing loop. When $p = 8$, eight concurrent processes exceed the 6 physical cores of the Ryzen 5 3600, forcing two workers onto SMT sibling threads and saturating the shared L3 cache and dual-channel memory bus. This explains why $T_o$ at $n = 10^8$ jumps nearly tenfold from $0.0647\text{ s}$ ($p=4$) to $0.6106\text{ s}$ ($p=8$).

### Efficiency Trends & Scalability Limits
Parallel efficiency $E = S / p$ drops rapidly as $p$ increases for small $n$: at $n = 10^6$, efficiency falls from $0.867$ ($p=1$) to $0.084$ ($p=8$), yielding net slowdowns ($S < 1$) for $p \ge 4$. At $n = 10^7$ and $n = 10^8$, the larger computational granularity amortizes IPC overhead well up to $p = 4$, maintaining strong efficiency of $0.766$ and $0.787$, respectively. Beyond $p = 4$, strong scaling hits both an architectural and a memory-bandwidth wall: at $n = 10^8$, $T_P$ actually worsens from $0.0758\text{ s}$ ($p=4$) to $0.1061\text{ s}$ ($p=8$), driving efficiency down to $0.281$. From an isoefficiency standpoint, keeping $E \ge 0.60$ is straightforward up to $p = 4$ (requiring $n \approx 5.44 \times 10^6$), whereas pushing past the physical core count to $p = 8$ causes overhead to grow faster than useful sieve work, requiring orders-of-magnitude larger $n$ to recover efficiency.

### Speedup Curve & Parallel Fraction
Under Amdahl's Law, the experimentally derived serial fraction $f = (1/S - 1/p)/(1 - 1/p)$ isolates the effective non-parallelizable portion of the runtime. For $n = 10^8$ up to $p = 4$, the speedup curve rises smoothly to $S = 3.147$ with $f \approx 0.090\text{--}0.147$, indicating that roughly **85% to 91%** of the program behaves as embarrassingly parallel segmented sieving while the remaining 9%–15% reflects base-prime computation, process synchronization, and shared-bus contention. For $n = 10^6$, $f > 1$ confirms negative scaling where communication cost outweighs parallel gains. At $p = 8$, the apparent jump to $f = 0.366$ ($n = 10^8$) shows that Amdahl's effective serial fraction absorbs hardware contention effects once physical cores and memory bandwidth are oversubscribed, capping peak achievable speedup near $3.15\times$ on this 6-core machine.
