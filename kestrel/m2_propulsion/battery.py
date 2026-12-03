"""Battery model (PLAN §5 step 4): Peukert-corrected capacity, depth of discharge, voltage sag."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Battery:
    cells_s: int
    cells_p: int
    capacity_ah: float  # pack capacity
    v_nom: float  # pack nominal
    mass: float
    c_cont: float
    ir_cell: float  # per cell [ohm]
    v_min_cell: float = 3.0
    name: str = ""
    dims: tuple = (0.0, 0.0, 0.0)

    @property
    def r_pack(self) -> float:
        return self.cells_s * self.ir_cell / max(self.cells_p, 1)

    @property
    def i_max(self) -> float:
        return self.c_cont * self.capacity_ah

    @property
    def energy_wh(self) -> float:
        return self.capacity_ah * self.v_nom

    def loaded_voltage(self, power: float) -> tuple[float, float]:
        """Terminal voltage and current delivering `power`: V = V_nom - I R, P = V I."""
        V0, R = self.v_nom, self.r_pack
        disc = V0 * V0 - 4.0 * R * power
        if disc < 0:  # cannot deliver this power
            return V0 / 2.0, V0 / (2.0 * R)
        I = (V0 - disc**0.5) / (2.0 * R) if R > 0 else power / V0
        return V0 - I * R, I

    def peukert_capacity(self, current: float, k: float) -> float:
        """Usable capacity at a constant current; never larger than rated (1 h rate)."""
        i_1h = self.capacity_ah
        if current <= i_1h or k <= 1.0:
            return self.capacity_ah
        return self.capacity_ah * (i_1h / current) ** (k - 1.0)

    def endurance(self, power: float, dod: float, k: float) -> float:
        """Time [s] to use `dod` of the Peukert-corrected capacity at constant power."""
        _, I = self.loaded_voltage(power)
        if I <= 0:
            return float("inf")
        return dod * self.peukert_capacity(I, k) / I * 3600.0


def simple_endurance(capacity_ah: float, v_nom: float, power: float, dod: float = 0.8) -> float:
    """PLAN formula: t = 0.8 C V_nom / P_total [s]."""
    return dod * capacity_ah * v_nom / power * 3600.0
