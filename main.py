"""Exact divisor sums sigma(X) for X below 2^62, built for speed.

Method, in plain terms: strip every prime factor below 1000 by taking
gcd(X, P) against a few primorial-style chunk products P (one C-level gcd
screens a whole block of small primes at once, and only a block that hits
is searched prime by prime). Whatever remains is tested with deterministic
Miller-Rabin (the seven bases that are exact below 2^64), perfect squares
are split with the exact integer square root, and any other composite is
split with Pollard's rho in Brent's form, batching 256 sequence steps
between gcd calls and retrying with the next polynomial constant if a
batch collapses to the whole number. Sigma is then the exact product over
prime powers, (p^(e+1) - 1) // (p - 1), in unbounded integers, and
repeated inputs are answered from a cache.

Input is the single file in /input (N, then N integers), output the
matching file in /output, one sigma per line; with no /input file the
same format is read from stdin and written to stdout.
"""

import sys
from math import gcd, isqrt
from os import listdir


def _small_prime_chunks(limit=1000, chunk_bits=192):
    """Primes below `limit`, grouped into (product, primes) blocks."""
    sieve = bytearray(b"\x01") * limit
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * len(sieve[i * i :: i])
    chunks = []
    product = 1
    group = []
    for p in range(2, limit):
        if not sieve[p]:
            continue
        if product.bit_length() + p.bit_length() > chunk_bits:
            chunks.append((product, tuple(group)))
            product = 1
            group = []
        product *= p
        group.append(p)
    if group:
        chunks.append((product, tuple(group)))
    return tuple(chunks)


_CHUNKS = _small_prime_chunks()
# Bases exact for every n < 2^64 (deterministic Miller-Rabin).
_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
_CACHE = {}


def _is_prime(n):
    """Deterministic Miller-Rabin for n < 2^64; n has no factor < 1000."""
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in _BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _rho(n):
    """One nontrivial factor of composite n via Brent's Pollard rho."""
    c = 1
    while True:
        y = 2
        r = 1
        g = 1
        x = ys = 0
        while g == 1:
            x = y
            # Advance one block with no comparisons; the next block of the
            # same length is compared against x. Both loops are unrolled
            # and the difference product q is only reduced mod n every
            # eighth step, which measurably beats reducing every step.
            for _ in range(r // 4):
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
            for _ in range(r % 4):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                q = 1
                step = r - k
                if step > 256:
                    step = 256
                for _ in range(step // 8):
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                for _ in range(step % 8):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += step
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1


def _factor(n, out, stripped=False):
    """Add the prime factorisation of n into dict `out` (prime -> exponent)."""
    if not stripped:
        for product, primes in _CHUNKS:
            if n == 1:
                return
            if gcd(n, product) == 1:
                continue
            for p in primes:
                if n % p == 0:
                    e = 0
                    while n % p == 0:
                        n //= p
                        e += 1
                    out[p] = out.get(p, 0) + e
                    if n == 1:
                        return
    if n == 1:
        return
    if _is_prime(n):
        out[n] = out.get(n, 0) + 1
        return
    root = isqrt(n)
    if root * root == n:
        sub = {}
        _factor(root, sub, stripped=True)
        for p, e in sub.items():
            out[p] = out.get(p, 0) + 2 * e
        return
    d = _rho(n)
    _factor(d, out, stripped=True)
    _factor(n // d, out, stripped=True)


def sigma(x):
    """Sum of all positive divisors of x, exact."""
    hit = _CACHE.get(x)
    if hit is not None:
        return hit
    factors = {}
    _factor(x, factors)
    total = 1
    for p, e in factors.items():
        total *= (p ** (e + 1) - 1) // (p - 1)
    _CACHE[x] = total
    return total


def main():
    try:
        names = listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read().split()
        stem = name.rsplit(".", 1)[0] if "." in name else name
        out_path = "/output/" + stem + ".out"
    else:
        data = sys.stdin.buffer.read().split()
        out_path = None
    if not data:
        return
    count = int(data[0])
    answers = [str(sigma(int(token))) for token in data[1 : 1 + count]]
    text = "\n".join(answers) + "\n"
    if out_path is None:
        sys.stdout.write(text)
    else:
        with open(out_path, "w") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
