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


class Electronics(BaseModel):
    """M9 inputs: conductor-sizing standard, fab limits, ADC and regulator design rules."""

    model_config = ConfigDict(extra="forbid")
    ipc_k_external: float = Field(gt=0, description="IPC-2221 constant, outer layers (A in mil^2)")
    ipc_k_internal: float = Field(gt=0, description="IPC-2221 constant, inner layers")
    dT_conductor: float = Field(gt=0, description="allowed conductor temperature rise [K]")
    copper_pdb_oz: float = Field(gt=0, description="PDB outer copper [oz/ft^2]")
    copper_fc_oz: float = Field(gt=0, description="FC outer copper [oz/ft^2]")
    oz_thickness: float = Field(gt=0, description="copper thickness per oz/ft^2 [m]")
    cell_v_max: float = Field(gt=0, description="LiPo full-charge cell voltage [V]")
    cell_v_min: float = Field(gt=0, description="LiPo cut-off cell voltage [V]")
    current_design_factor: float = Field(ge=1.0, description="design current / worst-case module current")
    adc_vref: float = Field(gt=0, description="MCU ADC full scale [V]")
    adc_headroom: float = Field(gt=0, le=1, description="fraction of the ADC range used at the design maximum")
    adc_filter_fc: float = Field(gt=0, description="anti-alias RC corner on the sense inputs [Hz]")
    adc_filter_c: float = Field(gt=0, description="anti-alias capacitor [F]")
    sense_gains: list[float] = Field(description="available current-sense amplifier gains [V/V]")
    shunt_values: list[float] = Field(description="stocked shunt resistances [ohm]")
    vbat_divider_bottom: float = Field(gt=0, description="battery-voltage divider bottom resistor [ohm]")
    vbat_overrange: float = Field(ge=1.0, description="divider full scale / full-charge pack voltage")
    bec_v_out: float = Field(gt=0, description="avionics bus voltage [V]")
    bec_v_ref: float = Field(gt=0, description="buck feedback reference [V] (LMR33630)")
    bec_f_sw: float = Field(gt=0, description="buck switching frequency [Hz] (LMR33630A)")
    bec_i_rated: float = Field(gt=0, description="buck rated output current [A]")
    bec_fb_bottom: float = Field(gt=0, description="feedback divider bottom resistor [ohm]")
    bec_load_factor: float = Field(ge=1.0, description="BEC design current / (avionics_power / V_out)")
    bec_k_ind: float = Field(gt=0, le=1, description="inductor ripple / rated converter current")
    bec_v_ripple: float = Field(gt=0, description="output ripple limit [V]")
    bec_step_dv: float = Field(gt=0, description="allowed dip on a design-current load step [V]")
    bec_crossover_ratio: float = Field(gt=0, lt=1, description="loop crossover / switching frequency")
    bec_en_v_th: float = Field(gt=0, description="buck EN rising threshold [V]")
    bec_en_bottom: float = Field(gt=0, description="EN (UVLO) divider bottom resistor [ohm]")
    bec_uvlo_cell: float = Field(gt=0, description="BEC start-up threshold per cell [V]")
    bec_efficiency: float = Field(gt=0, le=1, description="BEC efficiency for its input current [-]")
    bec_cout_unit: float = Field(gt=0, description="output MLCC nominal value [F]")
    bec_cin_unit: float = Field(gt=0, description="input MLCC nominal value [F]")
    cin_irms_unit: float = Field(gt=0, description="RMS ripple rating per input MLCC [A]")
    or_diode_vf: float = Field(gt=0, description="OR-ing Schottky forward drop at the FC load [V]")
    rds_temp_factor: float = Field(ge=1.0, description="RDS(on) at the design junction / at 25 C")
    bay_clearance: float = Field(ge=0, description="board edge to arm-tube end in the stack bay [m]")
    stack_clearance: float = Field(ge=0, description="min. gap between a part and the next board or plate in the stack [m]")
    stack_spacer_d: float = Field(gt=0, description="outer diameter of the M3 round spacers of the stack [m]")
    mlcc_dc_bias_derating: float = Field(gt=0, le=1, description="effective / nominal MLCC capacitance")
    fc_3v3_load: float = Field(gt=0, description="FC 3.3 V rail load [A] (assumption)")
    fc_5v_logic_load: float = Field(gt=0, description="FC 5 V logic load through the OR diodes [A]")
    t_ambient: float = Field(description="air temperature inside the canopy [C]")
    tj_max: float = Field(gt=0, description="design junction temperature limit [C]")
    mosfet_vgs_drive: float = Field(gt=0, description="|Vgs| at which RDS(on) is specified [V]")
    vgs_abs_limit: float = Field(gt=0, description="keep |Vgs| below this [V]")
    gate_pullup: float = Field(gt=0, description="P-FET gate-source resistor [ohm]")
    fuse_factor: float = Field(ge=1.0, description="fuse rating / max channel current")
    fuse_ratings: list[float] = Field(description="standard fuse ratings [A]")
    led_current: float = Field(gt=0, description="status LED current [A]")
    led_vf: dict[str, float] = Field(description="LED forward voltage per colour [V]")
    hse_frequency: float = Field(gt=0, description="MCU crystal frequency [Hz]")
    crystal_cl: float = Field(gt=0, description="crystal load capacitance [F]")
    c_stray: float = Field(ge=0, description="board + pin stray capacitance per crystal pin [F]")
    i2c_rise_time: float = Field(gt=0, description="I2C fast-mode rise-time limit [s]")
    i2c_bus_capacitance: float = Field(gt=0, description="board + cable bus capacitance [F]")
    i2c_sink_current: float = Field(gt=0, description="I2C V_OL sink current [A]")
    usb_cc_rd: float = Field(gt=0, description="USB-C sink pull-down Rd [ohm] (USB-C spec)")
    stack_pattern: float = Field(gt=0, description="FC/PDB stack hole pattern [m] (30.5 mm standard)")
    stack_hole_d: float = Field(gt=0, description="stack clearance hole [m]")
    hole_keepout: float = Field(gt=0, description="copper keep-out ring around a stack hole [m]")
    edge_margin: float = Field(gt=0, description="hole keep-out to board edge [m]")
    fab_min_track: float = Field(gt=0, description="[m]")
    fab_min_clearance: float = Field(gt=0, description="[m]")
    fab_via_drill: float = Field(gt=0, description="[m]")
    fab_via_pad: float = Field(gt=0, description="[m]")
    board_thickness: float = Field(gt=0, description="[m]")
    fr4_density: float = Field(gt=0, description="[kg/m^3]")
    copper_coverage: float = Field(gt=0, le=1, description="copper area / board area per layer")
    placement_density: float = Field(gt=0, le=1, description="courtyard area / usable board area")
    component_areal_mass: float = Field(gt=0, description="component mass per courtyard area [kg/m^2]")
    courtyard_gap: float = Field(ge=0, description="gap between courtyards when packing [m]")
    pdb_aspect_max: float = Field(ge=1.0, description="max PDB length / width")


class Frame(BaseModel):
    """Truss arms and box-girder hub (PLAN §7, truss frame): trade grid, code limits and joint data."""
    model_config = ConfigDict(extra="forbid")
    n_bays: list[int] = Field(min_length=1)
    h_root: list[float] = Field(min_length=1, description="truss depth at the hub [m]")
    taper: list[float] = Field(min_length=1, description="h_tip / h_root")
    b_root: list[float] = Field(min_length=1, description="top-chord spacing at the hub [m]")
    K_eff: float = Field(1.0, gt=0)
    slenderness_c: float = Field(200.0, gt=0)
    slenderness_t: float = Field(300.0, gt=0)
    embed_min: float = Field(3.0, gt=0)
    gusset_overlap_min: float = Field(0.0125, gt=0, description="[m] minimum bonded gusset overlap")
    socket_wall_min: float = Field(gt=0)
    adhesive_tau_cf: float = Field(gt=0, description="[Pa]")
    adhesive_tau_printed: float = Field(gt=0, description="[Pa]")
    strip_widths: list[float] = Field(min_length=1)
    airfoil_tc: float = Field(gt=0, lt=1)
    airfoil_chords: list[float] = Field(min_length=1)
    printed_min_thickness: float = Field(gt=0)
    bolt_d: float = Field(gt=0)
    canopy_cp_peak: float = Field(gt=0)
    canopy_rib_speed: float = Field(gt=0)
    rib_t: float = Field(gt=0)
    rib_depth_min: float = Field(gt=0)
    cruise_fraction: float = Field(0.5, ge=0, le=1, description="share of flight time at cruise speed")
    pod_rim_to_wall: float = Field(gt=0, description="motor-pod floor rim beyond the motor radius / printed wall")
    pod_saddle_len_to_motor_d: float = Field(gt=0, description="pod saddle length along the arm / motor diameter")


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
    printed_knockdown: float = Field(gt=0, le=1)
    arm_thrust_loss_target: float = Field(gt=0)
    fea_tolerance: float = Field(gt=0)
    fea_solver_tolerance: float = Field(1e-3, gt=0, description="same model, CalculiX vs the M4 DSM")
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
    frame: Frame
    gripper_model: dict[str, float | str] = Field(default_factory=dict, description="loss factors and vortex-gripper assumptions")
    seed_masses: dict[str, float] = Field(description="first-iteration part masses [kg], replaced by M2-M7")
    seed_dims: dict[str, float] = Field(description="first-iteration dimensions [m], replaced by M2-M5")
    payload: Payload
    electronics: Optional[Electronics] = Field(None, description="M9 PCB sizing inputs")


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
