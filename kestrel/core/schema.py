"""Pydantic parameter schema for the configuration files.

``config/requirements.yaml`` and ``config/materials.yaml`` are validated here, so
a typo or a missing value fails loudly at load time instead of silently changing
a result three modules later.
"""

from __future__ import annotations

from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Environment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rho: float = Field(1.225, gt=0, description="air density [kg/m^3]")
    g: float = Field(9.80665, gt=0, description="gravity [m/s^2]")
    temperature_k: float = Field(288.15, gt=0)
    mu: float = Field(1.789e-5, gt=0, description="dynamic viscosity [Pa s]")
    p_atm: float = Field(101325.0, gt=0)
    hot_day_temperature_k: float = Field(308.15, gt=0)

    @property
    def nu(self) -> float:
        """Kinematic viscosity [m^2/s]."""
        return self.mu / self.rho


class Requirement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    quantity: str = Field(description="design_state key that is checked")
    comparator: Literal["<=", ">=", "between", "true", "abs_le"]
    target: Union[float, list[float], bool]
    unit: str
    verified_by: str
    reference: Optional[float] = Field(None, description="centre value for abs_le")
    note: str = ""

    def check(self, value) -> tuple[bool, float]:
        """Return (pass, margin).  Margin > 0 means the requirement is met."""
        if value is None:
            return False, float("nan")
        if self.comparator == "true":
            ok = bool(value)
            return ok, 1.0 if ok else -1.0
        v = float(value)
        if self.comparator == "<=":
            t = float(self.target)
            return v <= t, (t - v) / abs(t) if t else t - v
        if self.comparator == ">=":
            t = float(self.target)
            return v >= t, (v - t) / abs(t) if t else v - t
        if self.comparator == "between":
            lo, hi = self.target  # type: ignore[misc]
            margin = min(v - lo, hi - v) / max(abs(hi - lo), 1e-12)
            return lo <= v <= hi, margin
        if self.comparator == "abs_le":
            t = float(self.target)
            err = abs(v - float(self.reference or 0.0))
            return err <= t, (t - err) / t
        raise ValueError(self.comparator)


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mass: float = Field(gt=0, description="[kg]")
    diameter: float = Field(gt=0, description="[m]")
    thickness: float = Field(gt=0, description="[m]")
    friction_coefficient: float = Field(0.5, gt=0, description="pad-to-payload friction")


class DesignInputs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n_rotors: int = 4
    blades: int = 2
    seed_auw: float = Field(gt=0)
    k_margin: float = Field(ge=0, description="wiring, fasteners, glue")
    k_dyn: float = Field(ge=1.0)
    sf_static: float = Field(ge=1.0)
    tip_clearance_ratio: float = Field(gt=0)
    wheelbase_max: float = Field(gt=0, description="500 mm class upper bound [m]")
    convergence_tol: float = Field(gt=0)
    max_iterations: int = Field(ge=1)
    cruise_speed: float = Field(gt=0)
    wind_speed: float = Field(ge=0)
    avionics_power: float = Field(ge=0, description="[W]")
    depth_of_discharge: float = Field(gt=0, le=1)
    peukert_k: float = Field(ge=1.0)
    figure_of_merit_seed: float = Field(gt=0, le=1)
    esc_efficiency: float = Field(gt=0, le=1)
    gripper_safety_factor: float = Field(ge=1.0)
    downwash_limit_ratio: float = Field(gt=0)
    drop_height: float = Field(gt=0)
    fairing_bonded: bool = False
    printed_knockdown: float = Field(gt=0, le=1)
    arm_thrust_loss_target: float = Field(gt=0)
    fea_tolerance: float = Field(gt=0)
    cfd_tolerance: float = Field(gt=0)
    bemt_tolerance: float = Field(gt=0)
    cad_mass_tolerance: float = Field(gt=0)
    cad_part_mass_tolerance: float = Field(0.25, gt=0, description="CAD vs sizing-module mass, per part group")
    a_z_seed: float = Field(ge=0, description="vertical acceleration seed before M6 [m/s^2]")
    a_xy_seed: float = Field(ge=0, description="lateral acceleration seed before M6 [m/s^2]")
    blower_power_seed: float = Field(25.0, ge=0, description="gripper blower power before M5 [W]")
    esc_current_margin: float = Field(1.2, ge=1.0, description="ESC continuous rating / peak motor current")
    printed_wall_min: float = Field(0.0012, gt=0, description="minimum printed wall [m]")
    canopy_clearance: float = Field(0.004, ge=0, description="gap between canopy and internal parts [m]")
    disk_clearance: float = Field(0.010, ge=0, description="plan-view gap between prop disk and canopy [m]")
    tail_angle_max_deg: float = Field(20.0, gt=0, description="max canopy closure half-angle for attached flow")
    landing_load_factor: float = Field(3.0, ge=1.0, description="limit landing load / weight")
    leg_load_angle_deg: float = Field(15.0, ge=0, description="landing force inclination from vertical")
    leg_break_ratio: float = Field(2.2, ge=1.0, description="leg breaking load / limit landing load")
    bpf_clearance: float = Field(0.10, ge=0, description="blade-pass vs f1 separation in the hover band")
    gripper_model: dict[str, float | str] = Field(default_factory=dict, description="loss factors and vortex-gripper assumptions")
    seed_masses: dict[str, float] = Field(description="first-iteration part masses [kg], replaced by M2-M7")
    seed_dims: dict[str, float] = Field(description="first-iteration dimensions [m], replaced by M2-M5")
    payload: Payload


class Requirements(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project: str
    environment: Environment
    requirements: dict[str, Requirement]
    design_inputs: DesignInputs

    @field_validator("requirements")
    @classmethod
    def _ids(cls, v):
        expected = {f"R{i}" for i in range(1, 13)}
        missing = expected - set(v)
        if missing:
            raise ValueError(f"missing requirements: {sorted(missing)}")
        return v


class Material(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    kind: Literal["composite", "printed", "metal", "polymer"]
    rho: float = Field(gt=0, description="density [kg/m^3]")
    E: float = Field(gt=0, description="Young's modulus [Pa]")
    G: Optional[float] = Field(None, gt=0, description="shear modulus [Pa]")
    nu: float = Field(0.3, ge=0, lt=0.5)
    sigma_t: float = Field(gt=0, description="tensile strength [Pa]")
    sigma_c: Optional[float] = Field(None, gt=0)
    tau: Optional[float] = Field(None, gt=0, description="shear strength [Pa]")
    bearing: Optional[float] = Field(None, gt=0, description="bearing strength [Pa]")
    hdt_c: Optional[float] = Field(None, description="heat deflection temperature [C]")
    infill_factor: float = Field(1.0, gt=0, le=1)
    allowed: bool = True
    source: str = ""
    # laminate ply data (composites only)
    E1: Optional[float] = None
    E2: Optional[float] = None
    G12: Optional[float] = None
    nu12: Optional[float] = None
    t_ply: Optional[float] = None
    layup_deg: Optional[list[float]] = None
    available_t: Optional[list[float]] = Field(None, description="stock sheet thicknesses [m]")
    friction: Optional[float] = Field(None, description="friction coefficient against CF tube")

    @property
    def G_eff(self) -> float:
        return self.G if self.G else self.E / (2.0 * (1.0 + self.nu))


class Materials(BaseModel):
    model_config = ConfigDict(extra="forbid")
    materials: dict[str, Material]
    assignments: dict[str, str] = Field(description="part -> material key")

    @field_validator("assignments")
    @classmethod
    def _known(cls, v, info):
        mats = info.data.get("materials", {})
        for part, key in v.items():
            if key not in mats:
                raise ValueError(f"{part}: unknown material {key}")
            if not mats[key].allowed:
                raise ValueError(f"{part}: material {key} is not allowed (creep / heat)")
        return v
