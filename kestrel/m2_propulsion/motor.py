"""Brushless DC motor equivalent circuit (PLAN §5 step 3).

    Q = (I - I0) / Kv,   V = I Rm + omega / Kv,   eta = Q omega / (V I)

with Kv in (rad/s)/V.  The propeller load is Q_load = k_Q omega^2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from kestrel.core.units import kv_to_si


@dataclass
class Motor:
    kv_rpm: float
    rm: float
    i0: float
    mass: float
    i_max: float = float("inf")
    p_max: float = float("inf")
    name: str = ""

    @property
    def kv(self) -> float:
        return kv_to_si(self.kv_rpm)

    @property
    def kt(self) -> float:
        return 1.0 / self.kv

    def current(self, Q: float) -> float:
        return Q * self.kv + self.i0

    def voltage(self, omega: float, Q: float) -> float:
        return self.current(Q) * self.rm + omega / self.kv

    def omega_at_voltage(self, V: float, k_Q: float) -> float:
        """Steady speed with a quadratic load Q = k_Q omega^2 at terminal voltage V.

        V = (k_Q w^2 Kv + I0) Rm + w / Kv  ->  a w^2 + b w + c = 0
        """
        a = k_Q * self.kv * self.rm
        b = 1.0 / self.kv
        c = self.i0 * self.rm - V
        if a <= 0:
            return max(-c / b, 0.0)
        disc = b * b - 4 * a * c
        return max((-b + math.sqrt(max(disc, 0.0))) / (2 * a), 0.0)

    def efficiency(self, omega: float, Q: float) -> float:
        V, I = self.voltage(omega, Q), self.current(Q)
        return Q * omega / (V * I) if V * I > 0 else 0.0

    def time_constant(self, J: float, k_Q: float, omega: float) -> float:
        """Linearised speed time constant tau = J / (Kt^2/Rm + 2 k_Q omega) [s]."""
        return J / (self.kt**2 / self.rm + 2.0 * k_Q * omega)
