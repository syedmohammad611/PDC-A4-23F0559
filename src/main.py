"""Prime Counting Benchmark for PDC Assignment 4 (Question 3)."""

import math
import time
import numpy as np

PROBLEM_SIZES = [10**6, 10**7, 10**8]
SEGMENT_SIZE = 524_288
EXPECTED_PRIMES = {10**6: 78_498, 10**7: 664_579, 10**8: 5_761_455}


def _sieve_base(limit: int) -> list[int]:
    """Return all primes up to limit using a NumPy boolean sieve."""
    if limit < 2:
        return []
    is_prime = np.ones(limit + 1, dtype=bool)
    is_prime[:2] = False
    for i in range(2, math.isqrt(limit) + 1):
        if is_prime[i]:
            is_prime[i * i :: i] = False
    return np.flatnonzero(is_prime).tolist()


def _sieve_range(low: int, high: int, base_primes: list[int]) -> int:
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
    """Fastest single-threaded segmented sieve for primes <= n."""
    if n < 2:
        return 0
    limit = math.isqrt(n)
    base_primes = _sieve_base(limit)
    total = len(base_primes)
    if n > limit:
        total += _sieve_range(limit + 1, n, base_primes)
    return total


if __name__ == "__main__":
    for n in PROBLEM_SIZES:
        t0 = time.perf_counter()
        cnt = count_primes_serial(n)
        assert cnt == EXPECTED_PRIMES[n]
        print(f"n={n}: primes={cnt}, time={time.perf_counter() - t0:.5f}s")
