"""End-to-end runner for PDC Assignment 4 (Question 3): Prime Counting Benchmark."""

import csv
from functools import lru_cache
import math
import multiprocessing as mp
from multiprocessing.pool import Pool
from pathlib import Path
import time
import numpy as np

from metrics import compute_metrics, estimate_isoefficiency, print_table
from plot import generate_all_plots

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT_DIR / "results" / "raw_timings.csv"

PROBLEM_SIZES = [10**6, 10**7, 10**8]
PROCESS_COUNTS = [1, 2, 4, 8]
REPEATS = 5
SEGMENT_SIZE = 524_288

EXPECTED_PRIMES = {
    10**6: 78_498,
    10**7: 664_579,
    10**8: 5_761_455,
}


@lru_cache(maxsize=8)
def _sieve_base(limit: int) -> tuple[int, ...]:
    """Return all primes up to limit using a NumPy boolean sieve."""
    if limit < 2:
        return ()
    is_prime = np.ones(limit + 1, dtype=bool)
    is_prime[:2] = False
    for i in range(2, math.isqrt(limit) + 1):
        if is_prime[i]:
            is_prime[i * i :: i] = False
    return tuple(np.flatnonzero(is_prime).tolist())


def _sieve_range(task: tuple[int, int, int]) -> int:
    """Count primes in [low, high] using base primes up to limit = sqrt(n)."""
    low, high, limit = task
    if low > high:
        return 0
    base_primes = _sieve_base(limit)
    count = 0
    for s_low in range(low, high + 1, SEGMENT_SIZE):
        s_high = min(s_low + SEGMENT_SIZE - 1, high)
        seg = np.ones(s_high - s_low + 1, dtype=bool)
        for p in base_primes:
            if p * p > s_high:
                break
            start = max(p * p, ((s_low + p - 1) // p) * p)
            seg[start - s_low :: p] = False
        count += int(np.count_nonzero(seg))
    return count


def count_primes_serial(n: int) -> int:
    """Fastest single-threaded segmented sieve for primes <= n."""
    if n < 2:
        return 0
    limit = math.isqrt(n)
    base_primes = _sieve_base(limit)
    total = len(base_primes)
    if n > limit:
        total += _sieve_range((limit + 1, n, limit))
    return total


def count_primes_parallel(n: int, p: int, pool: Pool) -> int:
    """Count primes <= n in parallel by partitioning [sqrt(n)+1, n] across p workers."""
    if n < 2:
        return 0
    limit = math.isqrt(n)
    base_primes = _sieve_base(limit)
    total = len(base_primes)
    if n > limit:
        span = n - limit
        num_tasks = min(max(p, span // 2_000_000), 4 * p)
        step = (span + num_tasks - 1) // num_tasks
        tasks = []
        for i in range(num_tasks):
            low = limit + 1 + i * step
            high = min(low + step - 1, n)
            if low <= high:
                tasks.append((low, high, limit))
        total += sum(pool.map(_sieve_range, tasks))
    return total


def run_benchmarks(out_csv: Path = RAW_CSV) -> None:
    """Run serial baseline and parallel prime-counting timings and save raw_timings.csv."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    records = []

    # Warm up CPU frequency scaling and NumPy caches before timing
    for _ in range(2):
        count_primes_serial(10**7)

    print("Running serial baseline (T_S)...")
    for n in PROBLEM_SIZES:
        for r in range(1, REPEATS + 1):
            t0 = time.perf_counter()
            found = count_primes_serial(n)
            dt = time.perf_counter() - t0
            assert found == EXPECTED_PRIMES[n], f"Serial mismatch for n={n}: {found}"
            records.append(["serial", n, 1, r, f"{dt:.6f}"])

    print("Running parallel benchmarks across p = 1, 2, 4, 8...")
    for p in PROCESS_COUNTS:
        # Pool is initialized once per process count to mirror pre-launched MPI ranks
        # and avoid measuring Windows CreateProcess + NumPy import overhead on every repeat.
        with mp.Pool(processes=p) as pool:
            pool.map(_sieve_range, [(2, 1_000_000, 1000)] * p)
            for n in PROBLEM_SIZES:
                for r in range(1, REPEATS + 1):
                    t0 = time.perf_counter()
                    found = count_primes_parallel(n, p, pool)
                    dt = time.perf_counter() - t0
                    assert found == EXPECTED_PRIMES[n], f"Parallel mismatch for n={n}, p={p}: {found}"
                    records.append(["parallel", n, p, r, f"{dt:.6f}"])

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["workload", "n", "p", "run", "time_sec"])
        writer.writerows(records)

    print(f"Raw timings saved to {out_csv} ({len(records)} rows)\n")


def main() -> None:
    run_benchmarks()
    df = compute_metrics()
    print_table(df)
    estimate_isoefficiency(df)
    generate_all_plots(df)
    print("\nAll figures saved to figures/")


if __name__ == "__main__":
    main()
