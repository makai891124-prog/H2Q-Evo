from __future__ import annotations

import re
from dataclasses import dataclass
from math import isqrt
from typing import Dict, Iterable, List, Optional


_BASE36 = "0123456789abcdefghijklmnopqrstuvwxyz"
_BASE36_RE = re.compile(r"^[0-9a-z]+$")

MAX_ANALYSIS_VALUE = 10**12
MAX_ENCODE_LIMIT = 200_000
MAX_BASE36_LENGTH = 16
MAX_ENCODED_CHARS = 1_000_000


def _validate_int(
    value: object,
    name: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (got {type(value).__name__})")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {value})")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {value})")
    return value


@dataclass
class PrimeStructure:
    value: int
    is_prime: bool
    factors: List[int]
    residue_mod_6: int
    binary: str


class PrimePromptEngineeringSystem:
    """Prompt-oriented prime analysis and encoding utility."""

    def build_analysis_prompt(self, value: int) -> str:
        n = _validate_int(
            value,
            "value",
            min_value=-MAX_ANALYSIS_VALUE,
            max_value=MAX_ANALYSIS_VALUE,
        )
        return (
            "You are a mathematical structure analyzer. Determine if the number is prime, "
            "then provide factorization, modulo-6 residue, and binary structure. "
            f"Target number: {n}"
        )

    def is_prime(self, value: int) -> bool:
        n = _validate_int(
            value,
            "value",
            min_value=-MAX_ANALYSIS_VALUE,
            max_value=MAX_ANALYSIS_VALUE,
        )
        if n < 2:
            return False
        if n in (2, 3):
            return True
        if n % 2 == 0 or n % 3 == 0:
            return False
        step = 5
        bound = isqrt(n)
        while step <= bound:
            if n % step == 0 or n % (step + 2) == 0:
                return False
            step += 6
        return True

    def factors(self, value: int) -> List[int]:
        n = _validate_int(
            value,
            "value",
            min_value=-MAX_ANALYSIS_VALUE,
            max_value=MAX_ANALYSIS_VALUE,
        )
        if n < 2:
            return []
        out: List[int] = []
        remaining = n
        while remaining % 2 == 0:
            out.append(2)
            remaining //= 2
        divisor = 3
        while divisor * divisor <= remaining:
            while remaining % divisor == 0:
                out.append(divisor)
                remaining //= divisor
            divisor += 2
        if remaining > 1:
            out.append(remaining)
        return out

    def analyze_prime_structure(self, values: Iterable[int]) -> Dict[str, List[Dict[str, object]]]:
        if isinstance(values, (str, bytes)):
            raise TypeError("analyze_prime_structure expects an iterable of ints")
        structures = []
        for value in values:
            n = _validate_int(
                value,
                "analyze_prime_structure value",
                min_value=0,
                max_value=MAX_ANALYSIS_VALUE,
            )
            structure = PrimeStructure(
                value=n,
                is_prime=self.is_prime(n),
                factors=self.factors(n),
                residue_mod_6=n % 6,
                binary=bin(n)[2:],
            )
            structures.append(structure.__dict__)
        return {"structures": structures}

    def encode_primes(self, limit: int) -> Dict[str, object]:
        upper = _validate_int(limit, "limit", max_value=MAX_ENCODE_LIMIT)
        if upper < 2:
            return {"primes": [], "delta_base36": ""}

        primes = [n for n in range(2, upper + 1) if self.is_prime(n)]
        if not primes:
            return {"primes": [], "delta_base36": ""}

        deltas = [primes[0]] + [curr - prev for prev, curr in zip(primes, primes[1:])]
        encoded = ".".join(self._to_base36(delta) for delta in deltas)
        return {"primes": primes, "delta_base36": encoded}

    def decode_primes(self, encoded: str) -> List[int]:
        if not isinstance(encoded, str):
            raise TypeError(f"encoded must be a str (got {type(encoded).__name__})")
        if len(encoded) > MAX_ENCODED_CHARS:
            raise ValueError(f"encoded exceeds maximum length {MAX_ENCODED_CHARS}")
        if not encoded:
            return []
        tokens = encoded.split(".")
        if "" in tokens:
            raise ValueError(f"malformed base36 encoding (empty token): {encoded!r}")
        deltas = [self._from_base36(token) for token in tokens]
        primes: List[int] = []
        running = 0
        for delta in deltas:
            running += delta
            primes.append(running)
        return primes

    def run_prime_coding_attempt(self, limit: int) -> Dict[str, object]:
        upper = _validate_int(limit, "limit", max_value=MAX_ENCODE_LIMIT)
        encoded = self.encode_primes(upper)
        analysis = self.analyze_prime_structure(encoded["primes"])
        return {
            "prompt_example": self.build_analysis_prompt(max(upper, 0) if upper < 0 else upper),
            "encoding": encoded,
            "analysis": analysis,
        }

    @staticmethod
    def _to_base36(value: int) -> str:
        n = _validate_int(value, "base36 value", min_value=0)
        if n == 0:
            return "0"

        chars: List[str] = []
        while n > 0:
            n, rem = divmod(n, 36)
            chars.append(_BASE36[rem])
        return "".join(reversed(chars))

    @staticmethod
    def _from_base36(token: str) -> int:
        if not isinstance(token, str):
            raise TypeError(f"base36 token must be a str (got {type(token).__name__})")
        if len(token) > MAX_BASE36_LENGTH:
            raise ValueError(f"base36 token exceeds maximum length {MAX_BASE36_LENGTH}")
        if not _BASE36_RE.fullmatch(token):
            raise ValueError(f"invalid base36 token: {token!r}")
        return int(token, 36)


__all__ = [
    "MAX_ANALYSIS_VALUE",
    "MAX_BASE36_LENGTH",
    "MAX_ENCODED_CHARS",
    "MAX_ENCODE_LIMIT",
    "PrimePromptEngineeringSystem",
    "PrimeStructure",
]
