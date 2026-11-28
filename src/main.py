"""Prime Counting Benchmark for PDC Assignment 4 (Question 3)."""

import csv
import math
import multiprocessing as mp
from multiprocessing.pool import Pool
from pathlib import Path
import time
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT_DIR / "results" / "raw_timings.csv"
PROBLEM_SIZES = [10**6, 10**7, 10**8]
PROCESS_COUNTS = [1, 2, 4, 8]
REPEATS = 5
SEGMENT_SIZE = 524_288
EXPECTED_PRIMES = {10**6: 78_498, 10**7: 664_579, 10**8: 5_761_455}


def _sieve_base(limit: int) -> list[int]:
    if limit < 2:
        return []
    is_prime = np.ones(limit + 1, dtype=bool)
    is_prime[:2] = False
    for i in range(2, math.isqrt(limit) + 1):
        if is_prime[i]:
            is_prime[i * i :: i] = False
    return np.flatnonzero(is_prime).tolist()


def _sieve_range(task: tuple[int, int, list[int]]) -> int:
    low, high, base_primes = task
    if low > high:
        return 0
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
    if n < 2:
        return 0
    limit = math.isqrt(n)
    base_primes = _sieve_base(limit)
    total = len(base_primes)
    if n > limit:
        total += _sieve_range((limit + 1, n, base_primes))
    return total


def count_primes_parallel(n: int, p: int, pool: Pool) -> int:
    if n < 2:
        return 0
    limit = math.isqrt(n)
    base_primes = _sieve_base(limit)
    total = len(base_primes)
    if n > limit:
        span = n - limit
        step = (span + p - 1) // p
        tasks = []
        for i in range(p):
            low = limit + 1 + i * step
            high = min(low + step - 1, n)
            if low <= high:
                tasks.append((low, high, base_primes))
        total += sum(pool.map(_sieve_range, tasks))
    return total


def run_benchmarks(out_csv: Path = RAW_CSV) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for _ in range(2):
        count_primes_serial(10**7)
    for n in PROBLEM_SIZES:
        for r in range(1, REPEATS + 1):
            t0 = time.perf_counter()
            found = count_primes_serial(n)
            dt = time.perf_counter() - t0
            assert found == EXPECTED_PRIMES[n]
            records.append(["serial", n, 1, r, f"{dt:.6f}"])
    for p in PROCESS_COUNTS:
        with mp.Pool(processes=p) as pool:
            for n in PROBLEM_SIZES:
                for r in range(1, REPEATS + 1):
                    t0 = time.perf_counter()
                    found = count_primes_parallel(n, p, pool)
                    dt = time.perf_counter() - t0
                    assert found == EXPECTED_PRIMES[n]
                    records.append(["parallel", n, p, r, f"{dt:.6f}"])
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["workload", "n", "p", "run", "time_sec"])
        writer.writerows(records)


if __name__ == "__main__":
    run_benchmarks()
