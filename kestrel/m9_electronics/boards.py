"""Circuit definitions of the two M9 boards (the "template" the KiCad files are generated from).

Every value printed on a part comes from ``pcb_params`` (M9).  Pin maps follow the KiCad 9
library symbols; the STM32H743 pin functions are checked against the symbol's alternate
functions in tests/test_m9_electronics.py.  Edit this file (or M9), never the generated
.kicad_sch / .kicad_pcb.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from . import equations as eq
from . import kicad_lib as kl

PAD_BIG = "Connector_Wire:SolderWirePad_1x01_SMD_5x10mm"     # battery leads
PAD_PWR = "Connector_Wire:SolderWirePad_1x01_SMD_3x6mm"      # ESC / gripper power leads
PAD_SIG = "Connector_Wire:SolderWirePad_1x01_SMD_1.5x3mm"    # ESC / gripper signal leads
HOLE = "MountingHole:MountingHole_3.2mm_M3"
FP = {"R0603": "Resistor_SMD:R_0603_1608Metric", "R0402": "Resistor_SMD:R_0402_1005Metric",
      "C0603": "Capacitor_SMD:C_0603_1608Metric", "C0402": "Capacitor_SMD:C_0402_1005Metric",
      "C1206": "Capacitor_SMD:C_1206_3216Metric", "C1210": "Capacitor_SMD:C_1210_3225Metric",
      "C0805": "Capacitor_SMD:C_0805_2012Metric", "LED0603": "LED_SMD:LED_0603_1608Metric"}

# PX4 quad-X motor order; board edge that faces each arm (board edges face the arms, 45 deg to the body axes)
MOTOR_EDGES = {"M1": "top", "M3": "left", "M2": "bottom", "M4": "right"}
# PX4 "Quadrotor X" motor positions, body frame (x forward, y left, z up), angle from +x counter-clockwise
# seen from above: M1 front right, M2 rear left, M3 front left, M4 rear right
PX4_MOTOR_ANGLE = {"M1": 315.0, "M2": 135.0, "M3": 45.0, "M4": 225.0}
# outward normal of each board edge in the board's y-up frame (KiCad STEP export: x right, y up, z up)
EDGE_ANGLE_YUP = {"right": 0.0, "top": 90.0, "left": 180.0, "bottom": 270.0}


def board_yaw_deg() -> float:
    """Rotation [deg] about body +z of the board's y-up frame that points every ESC edge at its motor arm.

    Raises if the edges in MOTOR_EDGES do not follow the motor positions by one rigid rotation.
    """
    yaws = {round((PX4_MOTOR_ANGLE[m] - EDGE_ANGLE_YUP[e]) % 360.0, 9) for m, e in MOTOR_EDGES.items()}
    if len(yaws) != 1:
        raise ValueError(f"MOTOR_EDGES is not a rotation of the PX4 motor positions: {sorted(yaws)}")
    return yaws.pop()


def px4_board_rotation(yaw_deg: float) -> int:
    """PX4 SENS_BOARD_ROT for a board whose arrow (forward) points at its top edge.

    PX4 yaw is clockwise seen from above (z down); ROTATION_YAW_45 * k = k for k = 0..7.
    """
    fwd = (EDGE_ANGLE_YUP["top"] + yaw_deg) % 360.0          # board arrow in the body frame, CCW from +x
    cw = (-fwd) % 360.0
    k = cw / 45.0
    if abs(k - round(k)) > 1e-9:
        raise ValueError(f"board yaw {yaw_deg} deg is not a multiple of 45 deg")
    return int(round(k)) % 8


@dataclass
class Comp:
    ref: str
    symbol: str
    footprint: str
    value: str
    pins: dict[str, Optional[str]]            # symbol pin number -> net (None = no-connect)
    block: str = ""
    side: str = "F"
    anchor: tuple = ("xy", 0.0, 0.0)          # ("xy", u, v) in [-1, 1], ("pad", ref, pad), ("edge", name)
    pad_nets: dict[str, str] = field(default_factory=dict)  # footprint pads without a symbol pin
    fields: dict[str, str] = field(default_factory=dict)
    nc_rest: bool = False                     # unlisted visible pins become no-connects (MCU)
    fixed_xy: Optional[tuple[float, float]] = None   # [m] board coordinates, for mounting holes
    # [A] current of a pour-only (battery-class) pad that leaves its pour layer: sizes its layer-change
    # vias (kicad_build.pour_links); pads not listed carry signal or sense current only (one via)
    pad_current: dict[str, float] = field(default_factory=dict)
    # (own pad, ref, pad): of the rotations that place the part equally well, take the one that puts
    # its own pad nearest the other part's pad (series power path: source side towards the source)
    orient: tuple = ()


@dataclass
class Board:
    name: str
    title: str
    layers: int
    comps: list[Comp] = field(default_factory=list)
    netclasses: dict[str, dict] = field(default_factory=dict)
    zones: list[dict] = field(default_factory=list)
    block_notes: dict[str, list[str]] = field(default_factory=dict)   # calculation provenance printed per block
    # reviewed ERC violations that the circuit intends: {"type": KiCad ERC type, "pins": [[ref, pin], ...],
    # "reason": ...}; kicad_build.erc writes each one found as a KiCad ERC exclusion carrying the reason
    erc_accepted: list[dict] = field(default_factory=list)
    _count: dict[str, int] = field(default_factory=dict)

    def add(self, prefix: str, symbol: str, footprint: str, value: str, pins: dict, **kw) -> Comp:
        self._count[prefix] = self._count.get(prefix, 0) + 1
        part = kw.pop("part", None)
        c = Comp(f"{prefix}{self._count[prefix]}", symbol, footprint, value, pins, **kw)
        if part:
            c.fields.update({"MPN": str(part.get("mpn") or ""), "Manufacturer": str(part.get("manufacturer") or ""),
                             "Datasheet": str(part.get("source_url") or ""),
                             "Data status": str(part.get("data_status") or "")})
        self.comps.append(c)
        return c

    def nets(self) -> list[str]:
        return sorted({n for c in self.comps for n in list(c.pins.values()) + list(c.pad_nets.values()) if n})


# ------------------------------------------------------------------------------ formatting
def fmt(v: float, unit: str) -> str:
    """Engineering notation the way it is printed on schematics: 4.7k, 100n, 0.5m."""
    if v == 0:
        return "0"
    for p, s in ((1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "u"), (1e-9, "n"), (1e-12, "p")):
        if abs(v) >= p * 0.9999:
            x = v / p
            txt = f"{x:.3g}"
            return f"{txt}{s}" + (unit if unit not in ("R", "F") or s == "" else "")
    return f"{v:.3g}{unit}"


def R(v: float) -> str:
    return fmt(v, "R").replace("R", "") if v >= 1 else f"{v * 1e3:g}m"


def C(v: float) -> str:
    return fmt(v, "F").replace("F", "") + "F" if v < 1 else fmt(v, "F")


def _rc(b: Board, prefix: str, pkg: str, value: str, a: str, z: str, **kw) -> Comp:
    sym = {"R": "Device:R", "C": "Device:C", "L": "Device:L", "F": "Device:Fuse", "FB": "Device:FerriteBead_Small"}[prefix]
    return b.add(prefix, sym, FP.get(pkg, pkg), value, {"1": a, "2": z}, **kw)


def _pad(b: Board, fp: str, value: str, net: str, **kw) -> Comp:
    return b.add("J", "Connector:Conn_01x01_Pin", fp, value, {"1": net}, **kw)


def _holes(b: Board, p: dict) -> None:
    h = p["boards"]["stack_pattern"] / 2
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        b.add("H", "Mechanical:MountingHole", HOLE, "M3", {}, block="holes", fixed_xy=(sx * h, sy * h))


# ------------------------------------------------------------------------------ PDB
def pdb(p: dict) -> Board:
    pw = p["power"]
    bec, sn, gr, cond = pw["bec"], pw["sense"], pw["gripper"], pw["conductors"]
    b = Board("kestrel_pdb", "KESTREL-B power distribution and gripper board", layers=2)
    # battery input, protection, battery current and voltage sense (BAT- on the bottom, in the ground pour)
    bat = _pad(b, PAD_BIG, "BAT+", "VBAT_IN", block="battery", anchor=("xy", -0.55, -0.55))
    _pad(b, PAD_BIG, "BAT-", "GND", block="battery", side="B", anchor=("xy", -0.55, -0.55))
    b.add("D", "Diode:SMAJ20A", pw["tvs"]["kicad_footprint"], "SMAJ20A", {"1": "VBAT_IN", "2": "GND"},
          block="battery", part=pw["tvs"], anchor=("xy", -0.4, -0.4))
    s = sn["battery"]
    # the shunt's VBAT_IN pad faces BAT+, so the VBAT_IN pour between them does not enclose its VBAT pad
    b.add("R", "Device:R", s["shunt"]["kicad_footprint"], R(s["R"]), {"1": "VBAT_IN", "2": "VBAT"}, block="battery",
          part=s["shunt"], anchor=("xy", -0.3, -0.3), orient=("1", bat.ref, "1"))
    amp = b.add("U", s["amp"]["kicad_symbol"], s["amp"]["kicad_footprint"], s["amp"]["mpn"],
                {"2": "VBAT_IN", "3": "VBAT", "5": "+5V", "4": "GND", "6": "GND", "7": "GND", "8": "ISENSE"},
                block="battery", part=s["amp"], anchor=("xy", -0.2, -0.45), side="B")
    _rc(b, "C", "C0603", "100nF", "+5V", "GND", block="battery", side="B", anchor=("pad", amp.ref, "5"))
    vb = sn["vbat"]
    _rc(b, "R", "R0603", R(vb["R_top"]), "VBAT", "VSENSE", block="battery", side="B", anchor=("pad", amp.ref, "8"))
    _rc(b, "R", "R0603", R(vb["R_bottom"]), "VSENSE", "GND", block="battery", side="B", anchor=("pad", amp.ref, "8"))

    # 5 V buck converter.  Ground currents that leave the top layer for the bottom ground pour (they size
    # the layer-change vias): the power ground pin carries the low-side switch current, at most the
    # design output current; each input capacitor the whole input ripple current; each output
    # capacitor at most the inductor ripple (peak to peak, above its RMS value)
    u = b.add("U", "Regulator_Switching:LMR33630ADDA", bec["part"]["kicad_footprint"], "LMR33630ADDA",
              {"2": "VBAT", "3": "BEC_EN", "6": "BEC_VCC", "1": "GND", "7": "BEC_BOOT", "8": "BEC_SW", "5": "BEC_FB",
               "4": None}, block="bec", part=bec["part"], anchor=("xy", -0.45, 0.45),
              pad_current={"1": bec["i_design"]})
    for _ in range(bec["n_cin"]):
        _rc(b, "C", "C1210", C(bec["C_in_unit"]), "VBAT", "GND", block="bec", anchor=("pad", u.ref, "2"),
            fields={"Rating": "50 V X7R"}, pad_current={"2": bec["I_cin_rms"]})
    _rc(b, "C", "C0603", "100nF", "VBAT", "GND", block="bec", anchor=("pad", u.ref, "2"), fields={"Rating": "50 V X7R"},
        pad_current={"2": bec["I_cin_rms"]})
    _rc(b, "C", "C0603", "100nF", "BEC_BOOT", "BEC_SW", block="bec", anchor=("pad", u.ref, "7"))
    _rc(b, "C", "C0603", "1uF", "BEC_VCC", "GND", block="bec", anchor=("pad", u.ref, "6"))
    b.add("L", "Device:L", bec["inductor"]["kicad_footprint"], fmt(bec["L"], "H"), {"1": "BEC_SW", "2": "+5V"},
          block="bec", part=bec["inductor"], anchor=("pad", u.ref, "8"))
    for _ in range(bec["n_cout"]):
        _rc(b, "C", "C1206", C(bec["C_out_unit"]), "+5V", "GND", block="bec", anchor=("xy", -0.6, 0.3),
            fields={"Rating": "25 V X5R"}, pad_current={"2": bec["ripple"]})
    _rc(b, "R", "R0603", R(bec["R_fb_top"]), "+5V", "BEC_FB", block="bec", side="B", anchor=("pad", u.ref, "5"),
        fields={"Tolerance": "1 %"})
    _rc(b, "R", "R0603", R(bec["R_fb_bottom"]), "BEC_FB", "GND", block="bec", side="B", anchor=("pad", u.ref, "5"),
        fields={"Tolerance": "1 %"})
    _rc(b, "R", "R0603", R(bec["R_en_top"]), "VBAT", "BEC_EN", block="bec", side="B", anchor=("pad", u.ref, "3"))
    _rc(b, "R", "R0603", R(bec["R_en_bottom"]), "BEC_EN", "GND", block="bec", side="B", anchor=("pad", u.ref, "3"))
    led_r = eq.led_resistor(bec["V_out"], 2.1, 0.002)
    _rc(b, "R", "R0603", R(led_r), "+5V", "LED_PWR", block="bec", side="B", anchor=("xy", -0.3, 0.6))
    b.add("D", "Device:LED", FP["LED0603"], "green", {"1": "GND", "2": "LED_PWR"}, block="bec", side="B",
          anchor=("xy", -0.3, 0.6))

    # gripper channel: fuse, current sense, high-side load switch
    f = gr["fuse"] or {"kicad_footprint": "Fuse:Fuse_1206_3216Metric"}
    b.add("F", "Device:Fuse", f["kicad_footprint"], f"{gr['fuse_rating']:g}A", {"1": "VBAT", "2": "GRIP_IN"},
          block="grip", part=gr["fuse"], anchor=("xy", 0.45, 0.25))
    g = sn["gripper"]
    b.add("R", "Device:R", g["shunt"]["kicad_footprint"], R(g["R"]), {"1": "GRIP_IN", "2": "GRIP_SH"}, block="grip",
          part=g["shunt"], anchor=("xy", 0.45, 0.4))
    ga = b.add("U", g["amp"]["kicad_symbol"], g["amp"]["kicad_footprint"], g["amp"]["mpn"],
               {"2": "GRIP_IN", "3": "GRIP_SH", "5": "+5V", "4": "GND", "6": "GND", "7": "GND", "8": "GRIP_ISENSE"},
               block="grip", side="B", part=g["amp"], anchor=("xy", 0.45, 0.4))
    _rc(b, "C", "C0603", "100nF", "+5V", "GND", block="grip", side="B", anchor=("pad", ga.ref, "5"))
    q = b.add("Q", "Transistor_FET:FDS9435A", gr["pfet"]["kicad_footprint"], "FDS9435A",
              {"1": "GRIP_SH", "4": "GRIP_GATE", "5": "GRIP_OUT"}, block="grip", part=gr["pfet"],
              anchor=("xy", 0.45, 0.55))
    gt = gr["gate"]
    _rc(b, "R", "R0603", R(gt["R_gs"]), "GRIP_GATE", "GRIP_SH", block="grip", side="B", anchor=("pad", q.ref, "4"))
    _rc(b, "R", "R0603", R(gt["R_s"]), "GRIP_GATE", "GRIP_DRV", block="grip", side="B", anchor=("pad", q.ref, "4"))
    b.add("Q", "Transistor_FET:2N7002", gr["nfet"]["kicad_footprint"], "2N7002",
          {"1": "GRIP_EN", "3": "GRIP_DRV", "2": "GND"}, block="grip", side="B", part=gr["nfet"],
          anchor=("pad", q.ref, "4"))
    _rc(b, "R", "R0603", "100k", "GRIP_EN", "GND", block="grip", side="B", anchor=("pad", q.ref, "4"),
        fields={"Purpose": "gripper off at power-up"})
    _pad(b, PAD_PWR, "GRIP+", "GRIP_OUT", block="grip", anchor=("xy", 0.7, 0.7))
    _pad(b, PAD_PWR, "GRIP-", "GND", block="grip", side="B", anchor=("xy", 0.7, 0.7))
    _pad(b, PAD_SIG, "GRIP_S", "GRIP_PWM", block="grip", anchor=("xy", 0.6, 0.75))
    _pad(b, PAD_SIG, "GRIP_G", "GND", block="grip", anchor=("xy", 0.6, 0.75))

    # four ESC: power and signal pads on the edge that faces each arm; the return (-) pads sit on the
    # bottom side, in the ground pour, so the full motor current needs no vias
    for m, edge in MOTOR_EDGES.items():
        _pad(b, PAD_PWR, f"{m}+", "VBAT", block=f"esc_{m}", anchor=("edge", edge))
        _pad(b, PAD_PWR, f"{m}-", "GND", block=f"esc_{m}", side="B", anchor=("edge", edge))
        _pad(b, PAD_SIG, f"{m}_S", m, block=f"esc_{m}", anchor=("edge", edge))
        _pad(b, PAD_SIG, f"{m}_G", "GND", block=f"esc_{m}", anchor=("edge", edge))

    # FC connectors (Pixhawk power-connector pinout, then the PDB signal connector); vertical, because
    # the cables run up the stack to the FC above.  Each POWER ground pin is sized for the whole 5 V
    # design current returning from the FC (one of the two pins may be all that makes contact)
    b.add("J", "Connector:Conn_01x06_Pin", "Connector_JST:JST_GH_BM06B-GHS-TBT_1x06-1MP_P1.25mm_Vertical", "POWER",
          {"1": "+5V", "2": "+5V", "3": "ISENSE", "4": "VSENSE", "5": "GND", "6": "GND"}, block="conn",
          anchor=("xy", 0.1, -0.15), fields={"MPN": "BM06B-GHS-TBT", "Manufacturer": "JST"},
          pad_current={"5": bec["i_design"], "6": bec["i_design"]})
    b.add("J", "Connector:Conn_01x08_Pin", "Connector_JST:JST_GH_BM08B-GHS-TBT_1x08-1MP_P1.25mm_Vertical", "FC_SIG",
          {"1": "M1", "2": "M2", "3": "M3", "4": "M4", "5": "GRIP_PWM", "6": "GRIP_EN", "7": "GRIP_ISENSE", "8": "GND"},
          block="conn", anchor=("xy", 0.1, 0.15), fields={"MPN": "BM08B-GHS-TBT", "Manufacturer": "JST"})
    _holes(b, p)
    v_fs = p["fc"]["v_fs"]
    b.block_notes = {
        "battery": [f"Shunt {R(s['R'])} Ohm x gain {s['G']:g} V/V = {s['V_per_A'] * 1e3:.1f} mV/A: full scale "
                    f"{s['I_fs']:.1f} A at {v_fs:.2f} V (I_batt,max {s['I_design']:.1f} A from M2), "
                    f"{s['P_design']:.2f} W in the shunt",
                    f"Divider {R(vb['R_top'])}/{R(vb['R_bottom'])}: {pw['V_max']:.1f} V -> {vb['V_adc_at_vmax']:.2f} V; "
                    f"PX4 BAT1_V_DIV = {vb['ratio']:.3f}, BAT1_A_PER_V = {s['A_per_V']:.2f}"],
        "bec": [f"L >= {bec['L_min'] * 1e6:.2f} uH ({pw['V_max']:.1f} V in, {bec['f_sw'] / 1e3:.0f} kHz, ripple "
                f"{bec['k_ind']:g} x {bec['I_rated']:g} A) -> {bec['L'] * 1e6:g} uH; I_pk {bec['i_peak']:.2f} A "
                f"vs Isat {bec['isat']:g} A",
                f"C_out = max(ripple {bec['C_out_ripple'] * 1e6:.1f} uF, load step {bec['C_out_step'] * 1e6:.1f} uF) "
                f"/ DC bias {bec['dc_bias']:g} -> {bec['n_cout']} x {bec['C_out_unit'] * 1e6:g} uF; "
                f"C_in I_rms {bec['I_cin_rms']:.2f} A -> {bec['n_cin']} x {bec['C_in_unit'] * 1e6:g} uF",
                f"FB {R(bec['R_fb_top'])}/{R(bec['R_fb_bottom'])} -> {bec['V_out']:.2f} V; "
                f"EN {R(bec['R_en_top'])}/{R(bec['R_en_bottom'])} -> starts at {bec['V_start']:.2f} V"],
        "grip": [f"I_grip,max {gr['I_max']:.2f} A (M5 blower at cut-off): shunt {R(g['R'])} Ohm x {g['G']:g} V/V, "
                 f"fuse {gr['fuse_rating']:g} A",
                 f"P-FET {gr['P'] * 1e3:.0f} mW at R_on,hot -> Tj {gr['Tj']:.0f} C; |Vgs| {gt['vgs_at_vmin']:.1f} V "
                 f"at cut-off, {gt['vgs_at_vmax']:.1f} V at full charge"],
        "conn": [f"IPC-2221, dT {cond['dT']:g} K, {cond['oz_pdb']:g} oz, one layer per net: battery pour >= "
                 f"{cond['w_trunk'] * 1e3:.1f} mm wide, ESC branch {cond['w_esc'] * 1e3:.2f} mm, gripper "
                 f"{cond['w_grip'] * 1e3:.2f} mm, 5 V {cond['w_5v_pdb'] * 1e3:.2f} mm"],
    }

    fab = p["boards"]["fab"]
    b.netclasses = {
        "Default": {"track": cond["w_signal"], "clearance": fab["clearance"], "via_d": fab["via_pad"],
                    "via_drill": fab["via_drill"], "nets": []},
        "Battery": {"track": cond["w_trunk"], "clearance": max(fab["clearance"], 0.2e-3), "via_d": 1.0e-3,
                    "via_drill": 0.5e-3, "nets": ["VBAT_IN", "VBAT", "GND"]},
        "Gripper": {"track": cond["w_grip"], "clearance": fab["clearance"], "via_d": 0.8e-3, "via_drill": 0.4e-3,
                    "nets": ["GRIP_IN", "GRIP_SH", "GRIP_OUT"]},
        "5V": {"track": cond["w_5v_pdb"], "clearance": fab["clearance"], "via_d": 0.8e-3, "via_drill": 0.4e-3,
               "nets": ["+5V", "BEC_SW"]},
    }
    # power pours: battery net on the top layer, ground on the bottom (IPC widths are minima)
    b.zones = [{"net": "VBAT", "layer": "F.Cu", "region": "board", "priority": 0},
               {"net": "GND", "layer": "B.Cu", "region": "board", "priority": 0},
               {"net": "VBAT_IN", "layer": "F.Cu", "region": "net", "priority": 2},
               {"net": "+5V", "layer": "F.Cu", "region": "net", "priority": 1},
               {"net": "GRIP_OUT", "layer": "F.Cu", "region": "net", "priority": 1}]
    return b


# ------------------------------------------------------------------------------ FC
MCU_SYMBOL = "MCU_ST_STM32H7:STM32H743VITx"
# pin name -> (net, alternate function the pin must offer, or "" for GPIO / power)
MCU_MAP = {
    "PH0": ("HSE_IN", "RCC_OSC_IN"), "PH1": ("HSE_OUT", "RCC_OSC_OUT"),
    "PA13": ("SWDIO", "DEBUG_JTMS-SWDIO"), "PA14": ("SWCLK", "DEBUG_JTCK-SWCLK"),
    "PA11": ("USB_DM", "USB_OTG_FS_DM"), "PA12": ("USB_DP", "USB_OTG_FS_DP"), "PA9": ("VBUS_SENSE", "USB_OTG_FS_VBUS"),
    "PA5": ("IMU_SCK", "SPI1_SCK"), "PA6": ("IMU_MISO", "SPI1_MISO"), "PD7": ("IMU_MOSI", "SPI1_MOSI"),
    # chip selects are plain GPIO, so each goes to a free pin on the MCU edge its BMI088 pad faces:
    # CS_ACC (pad 14, top row) on PE2, left edge near the top; CS_GYRO (pad 5, bottom row, which only
    # escapes south between its 0.5 mm pitch GND neighbours) on PB2, pin 36 of the bottom edge right
    # below it (on PE3 it had to cross the whole MCU centre and was the one net Freerouting left open)
    "PE2": ("IMU_CS_ACC", ""), "PB2": ("IMU_CS_GYRO", ""), "PE4": ("IMU_INT_ACC", ""), "PE5": ("IMU_INT_GYRO", ""),
    "PB10": ("SCL2", "I2C2_SCL"), "PB11": ("SDA2", "I2C2_SDA"),
    "PB6": ("TX1", "USART1_TX"), "PB7": ("RX1", "USART1_RX"), "PB8": ("SCL1", "I2C1_SCL"), "PB9": ("SDA1", "I2C1_SDA"),
    "PD5": ("TX2", "USART2_TX"), "PD6": ("RX2", "USART2_RX"), "PD3": ("CTS2", "USART2_CTS"), "PD4": ("RTS2", "USART2_RTS"),
    "PC6": ("TX6", "USART6_TX"), "PC7": ("RX6", "USART6_RX"),
    "PE8": ("TX7", "UART7_TX"), "PE7": ("RX7", "UART7_RX"),
    "PC8": ("SD_D0", "SDMMC1_D0"), "PC9": ("SD_D1", "SDMMC1_D1"), "PC10": ("SD_D2", "SDMMC1_D2"),
    "PC11": ("SD_D3", "SDMMC1_D3"), "PC12": ("SD_CK", "SDMMC1_CK"), "PD2": ("SD_CMD", "SDMMC1_CMD"),
    "PE9": ("M1", "TIM1_CH1"), "PE11": ("M2", "TIM1_CH2"), "PE13": ("M3", "TIM1_CH3"), "PE14": ("M4", "TIM1_CH4"),
    "PD12": ("GRIP_PWM", "TIM4_CH1"), "PD13": ("GRIP_EN", ""),
    "PC0": ("VSENSE_ADC", "ADC1_INP10"), "PC1": ("ISENSE_ADC", "ADC1_INP11"), "PC4": ("GRIP_IS_ADC", "ADC1_INP4"),
    "PE10": ("LED_R_K", ""), "PE12": ("LED_G_K", ""), "PE15": ("LED_B_K", ""),
    "NRST": ("NRST", ""), "BOOT0": ("BOOT0", ""),
    "VDD": ("+3V3", ""), "VBAT": ("+3V3", ""), "VDDA": ("+3V3", ""), "VREF+": ("+3V3", ""),
    "VSS": ("GND", ""), "VSSA": ("GND", ""),
}


def mcu_pins() -> dict[str, Optional[str]]:
    """Pin number -> net for the STM32H743VITx; the two VCAP pins get their own nets."""
    out: dict[str, Optional[str]] = {}
    vcap = 0
    for pin in kl.pins(MCU_SYMBOL):
        if pin.hidden:
            continue
        if pin.name == "VCAP":
            vcap += 1
            out[pin.number] = f"VCAP{vcap}"
        elif pin.name in MCU_MAP:
            out[pin.number] = MCU_MAP[pin.name][0]
    return out


def fc(p: dict) -> Board:
    f, pw = p["fc"], p["power"]
    b = Board("kestrel_fc", "KESTREL-B flight controller (PX4, STM32H743)", layers=4)
    pins = mcu_pins() if kl.available() else {}
    mcu = b.add("U", MCU_SYMBOL, f["mcu"]["kicad_footprint"], "STM32H743VIT6", pins, block="mcu", part=f["mcu"],
                anchor=("xy", 0.0, 0.0), nc_rest=True)
    num = {}
    if kl.available():
        for pin in kl.pins(MCU_SYMBOL):
            num.setdefault(pin.name, []).append(pin.number)
    first = lambda name: num.get(name, ["1"])[0]  # noqa: E731

    # decoupling, one capacitor at each supply pin (bottom side, under the pin)
    for n in num.get("VDD", []):
        _rc(b, "C", "C0402", "100nF", "+3V3", "GND", block="mcu_dec", side="B", anchor=("pad", mcu.ref, n))
    _rc(b, "C", "C0805", "10uF", "+3V3", "GND", block="mcu_dec", side="B", anchor=("pad", mcu.ref, first("VDD")))
    _rc(b, "C", "C0402", "100nF", "+3V3", "GND", block="mcu_dec", side="B", anchor=("pad", mcu.ref, first("VBAT")))
    _rc(b, "C", "C0402", "1uF", "+3V3", "GND", block="mcu_dec", side="B", anchor=("pad", mcu.ref, first("VDDA")))
    _rc(b, "C", "C0402", "100nF", "+3V3", "GND", block="mcu_dec", side="B", anchor=("pad", mcu.ref, first("VREF+")))
    for k, n in enumerate(num.get("VCAP", []), 1):
        _rc(b, "C", "C0603", "2.2uF", f"VCAP{k}", "GND", block="mcu_dec", side="B", anchor=("pad", mcu.ref, n))
    _rc(b, "C", "C0402", "100nF", "NRST", "GND", block="mcu_dec", side="B", anchor=("pad", mcu.ref, first("NRST")))
    _rc(b, "R", "R0402", "10k", "BOOT0", "GND", block="mcu_dec", side="B", anchor=("pad", mcu.ref, first("BOOT0")))
    b.add("SW", "Switch:SW_Push", f["button"]["kicad_footprint"], "BOOT", {"1": "BOOT0", "2": "+3V3"}, block="ui",
          part=f["button"], anchor=("xy", 0.55, -0.75))
    # HSE crystal and load capacitors
    b.add("Y", "Device:Crystal_GND24", f["crystal"]["kicad_footprint"], fmt(f["hse"], "Hz"),
          {"1": "HSE_IN", "3": "HSE_OUT", "2": "GND", "4": "GND"}, block="xtal", part=f["crystal"],
          anchor=("pad", mcu.ref, first("PH0")))
    for net in ("HSE_IN", "HSE_OUT"):
        _rc(b, "C", "C0402", C(f["C_xtal"]), net, "GND", block="xtal", anchor=("pad", mcu.ref, first("PH0")),
            fields={"Dielectric": "C0G"})

    # IMU on SPI1 (bottom side, under the MCU = board centre)
    imu = b.add("U", "Sensor_Motion:BMI088", f["imu"]["kicad_footprint"], "BMI088",
                {"14": "IMU_CS_ACC", "5": "IMU_CS_GYRO", "8": "IMU_SCK", "9": "IMU_MOSI", "15": "IMU_MISO",
                 "10": "IMU_MISO", "7": "GND", "3": "+3V3_S", "4": "GND", "11": "+3V3_S", "6": "GND",
                 "16": "IMU_INT_ACC", "1": None, "12": "IMU_INT_GYRO", "13": None},
                block="imu", side="B", part=f["imu"], anchor=("xy", 0.0, 0.0))
    b.erc_accepted.append({
        "type": "pin_to_pin", "pins": [[imu.ref, "10"], [imu.ref, "15"]],
        "reason": "BMI088 SDO2 (gyro) and SDO1 (accel) share IMU_MISO: output pins in the KiCad symbol, but each is "
                  "high-impedance while its own chip select is high (SPI mode), so only one drives the line"})
    for pn in ("3", "11"):
        _rc(b, "C", "C0402", "100nF", "+3V3_S", "GND", block="imu", side="B", anchor=("pad", imu.ref, pn))
    # barometer on I2C2 (PS high = I2C, CSB low = address 0x77)
    baro = b.add("U", "Sensor_Pressure:MS5611-01BA", f["baro"]["kicad_footprint"], "MS5611-01BA03",
                 {"2": "+3V3_S", "6": None, "7": "SDA2", "8": "SCL2", "4": "GND", "1": "+3V3_S", "3": "GND"},
                 block="baro", side="B", part=f["baro"], anchor=("xy", 0.5, 0.45))
    _rc(b, "C", "C0402", "100nF", "+3V3_S", "GND", block="baro", side="B", anchor=("pad", baro.ref, "1"))
    for net in ("SCL2", "SDA2", "SCL1", "SDA1"):
        _rc(b, "R", "R0402", R(f["R_i2c"]), net, "+3V3", block="i2c", side="B", anchor=("pad", baro.ref, "8"))
    # sensor supply branch
    _rc(b, "FB", "Inductor_SMD:L_0603_1608Metric", "220R@100MHz", "+3V3", "+3V3_S", block="imu", side="B",
        part=f["ferrite"], anchor=("xy", 0.25, 0.1))
    _rc(b, "C", "C0603", "1uF", "+3V3_S", "GND", block="imu", side="B", anchor=("xy", 0.25, 0.1))

    # power: PDB 5 V or USB VBUS through Schottky OR, 3.3 V LDO
    for src in ("+5V", "VBUS"):
        b.add("D", "Diode:PMEG2010AET", f["or_diode"]["part"]["kicad_footprint"], "PMEG2010AET",
              {"1": src, "3": "+5V_FC"}, block="power", part=f["or_diode"]["part"], anchor=("xy", -0.55, -0.3))
    ldo = f["ldo"]["part"]
    lu = b.add("U", ldo["kicad_symbol"], ldo["kicad_footprint"], ldo["mpn"],
               {"6": "+5V_FC", "4": "+5V_FC", "3": "GND", "1": "+3V3"}, block="power", part=ldo,
               anchor=("xy", -0.55, -0.15))
    _rc(b, "C", "C0603", "1uF", "+5V_FC", "GND", block="power", anchor=("pad", lu.ref, "6"))
    _rc(b, "C", "C0805", "10uF", "+3V3", "GND", block="power", anchor=("pad", lu.ref, "1"))

    # USB device port on a 4-pin JST-GH header (Holybro Pixhawk baseboard USB pinout: VBUS, DM, DP, GND), with ESD
    # protection and VBUS sense.  A header instead of a USB-C receptacle: the receptacle's shell holes broke the
    # fab hole clearance, and a header needs no CC pull-downs (the cable's USB plug side is a legacy device port).
    b.add("J", f["usb"]["kicad_symbol"], f["usb"]["kicad_footprint"], "USB",
          {"1": "VBUS", "2": "USB_DM", "3": "USB_DP", "4": "GND"}, block="usb", side="B", part=f["usb"],
          anchor=("edge", "left", 0.0))
    b.add("U", "Power_Protection:USBLC6-2SC6", f["esd"]["kicad_footprint"], "USBLC6-2SC6",
          {"1": "USB_DP", "6": "USB_DP", "3": "USB_DM", "4": "USB_DM", "5": "VBUS", "2": "GND"}, block="usb",
          side="B", part=f["esd"], anchor=("xy", -0.55, 0.0))
    _rc(b, "R", "R0402", R(f["vbus_div"]["R_top"]), "VBUS", "VBUS_SENSE", block="usb", side="B",
        anchor=("xy", -0.5, 0.2))
    _rc(b, "R", "R0402", R(f["vbus_div"]["R_bottom"]), "VBUS_SENSE", "GND", block="usb", side="B",
        anchor=("xy", -0.5, 0.2))

    # microSD on SDMMC1 (4-bit), pull-ups within the SD-spec 10-100 kOhm range
    b.add("J", "Connector:Micro_SD_Card", f["sd"]["kicad_footprint"], "microSD",
          {"1": "SD_D2", "2": "SD_D3", "3": "SD_CMD", "4": "+3V3", "5": "SD_CK", "6": "GND", "7": "SD_D0",
           "8": "SD_D1", "9": "GND"}, block="sd", side="B", part=f["sd"],
          anchor=("edge", "bottom"))
    for net in ("SD_D0", "SD_D1", "SD_D2", "SD_D3", "SD_CMD"):
        _rc(b, "R", "R0402", "47k", net, "+3V3", block="sd", side="B", anchor=("xy", 0.0, 0.55))
    _rc(b, "C", "C0603", "10uF", "+3V3", "GND", block="sd", side="B", anchor=("xy", 0.2, 0.55))

    # battery / gripper sense inputs: anti-alias RC at the ADC
    flt = pw["sense"]["filter"]
    for src, dst in (("VSENSE", "VSENSE_ADC"), ("ISENSE", "ISENSE_ADC"), ("GRIP_ISENSE", "GRIP_IS_ADC")):
        _rc(b, "R", "R0402", R(flt["R"]), src, dst, block="adc", anchor=("xy", 0.5, 0.0))
        _rc(b, "C", "C0402", C(flt["C"]), dst, "GND", block="adc", anchor=("xy", 0.5, 0.0))

    # status LEDs, active low
    for col, k in (("red", "LED_R_K"), ("green", "LED_G_K"), ("blue", "LED_B_K")):
        a = f"LED_{col[0].upper()}_A"
        _rc(b, "R", "R0402", R(f["R_led"][col]), "+3V3", a, block="ui", anchor=("xy", -0.55, -0.75))
        b.add("D", "Device:LED", FP["LED0603"], col, {"1": k, "2": a}, block="ui", anchor=("xy", -0.55, -0.75))

    # Pixhawk connector standard: JST-GH for power, telemetry, GPS, RC and the PDB link, JST-SH for debug.
    # Edge slots (between the stack holes) per side: top F POWER, top B GPS + DEBUG, bottom F PDB,
    # bottom B microSD, right F TELEM1, right B RC, left B USB (JST-GH 4).
    gh = "Connector_JST:JST_GH_SM0{n}B-GHS-TB_1x0{n}-1MP_P1.25mm_Horizontal"
    sh = "Connector_JST:JST_SH_SM0{n}B-SRSS-TB_1x0{n}-1MP_P1.00mm_Horizontal"
    conns = [("POWER", 6, gh, "GHS", {"1": "+5V", "2": "+5V", "3": "ISENSE", "4": "VSENSE", "5": "GND", "6": "GND"},
              "F", ("edge", "top", 0.0)),
             ("PDB", 8, gh, "GHS", {"1": "M1", "2": "M2", "3": "M3", "4": "M4", "5": "GRIP_PWM", "6": "GRIP_EN",
                                    "7": "GRIP_ISENSE", "8": "GND"}, "F", ("edge", "bottom", 0.0)),
             ("GPS", 6, gh, "GHS", {"1": "+5V", "2": "TX1", "3": "RX1", "4": "SCL1", "5": "SDA1", "6": "GND"},
              "B", ("edge", "top", -0.30)),
             ("TELEM1", 6, gh, "GHS", {"1": "+5V", "2": "TX2", "3": "RX2", "4": "CTS2", "5": "RTS2", "6": "GND"},
              "F", ("edge", "right", 0.0)),
             ("RC", 4, gh, "GHS", {"1": "+5V", "2": "TX6", "3": "RX6", "4": "GND"}, "B", ("edge", "right", 0.0)),
             ("DEBUG", 6, sh, "SRSS", {"1": "+3V3", "2": "TX7", "3": "RX7", "4": "SWDIO", "5": "SWCLK", "6": "GND"},
              "B", ("edge", "top", 0.55))]
    for name, n, fp, series, pm, side, anchor in conns:
        b.add("J", f"Connector:Conn_01x0{n}_Pin", fp.format(n=n), name, pm, block="conn", side=side,
              anchor=anchor, fields={"MPN": f"SM0{n}B-{series}-TB", "Manufacturer": "JST"})
    _holes(b, p)
    ld = f["ldo"]
    b.block_notes = {
        "power": [f"{ld['part']['mpn']}: P = ({ld['V_in']:.2f} V - 3.3 V) x {f['load_3v3']:g} A = {ld['P']:.2f} W -> "
                  f"Tj {ld['Tj']:.0f} C, coolest of {len(ld['options'])} packages"],
        "xtal": [f"C = 2 (C_L - C_stray) = 2 ({f['crystal_cl'] * 1e12:g} - {f['c_stray'] * 1e12:g}) pF "
                 f"-> {C(f['C_xtal'])} (E12)"],
        "i2c": [f"R_max = t_r / (0.8473 C_b) = {f['i2c_t_rise'] * 1e9:g} ns / (0.8473 x {f['i2c_c_bus'] * 1e12:g} pF) "
                f"-> {R(f['R_i2c'])} (E24 below)"],
        "adc": [f"R = 1 / (2 pi f_c C) -> {R(flt['R'])} x {C(flt['C'])}: f_c = {flt['f_c']:.0f} Hz"],
    }

    fab = p["boards"]["fab"]
    cond = pw["conductors"]
    b.netclasses = {
        "Default": {"track": cond["w_signal"], "clearance": fab["clearance"], "via_d": fab["via_pad"],
                    "via_drill": fab["via_drill"], "nets": []},
        "Power": {"track": max(cond["w_5v_fc"], cond["w_signal"]), "clearance": fab["clearance"],
                  "via_d": fab["via_pad"], "via_drill": fab["via_drill"],
                  "nets": ["+5V", "+5V_FC", "VBUS", "+3V3", "+3V3_S", "GND"]},
    }
    b.zones = [{"net": "GND", "layer": "In1.Cu", "region": "board", "priority": 0},
               {"net": "+3V3", "layer": "In2.Cu", "region": "board", "priority": 0},
               {"net": "GND", "layer": "F.Cu", "region": "board", "priority": 0},
               {"net": "GND", "layer": "B.Cu", "region": "board", "priority": 0}]
    return b


# ------------------------------------------------------------------------------ helpers
def courtyard_area(b: Board) -> tuple[float, int]:
    """Sum of courtyard areas [m^2] and the number of footprints that could not be read."""
    if not kl.available():
        return 0.0, len(b.comps)
    area, missing = 0.0, 0
    for c in b.comps:
        try:
            area += kl.courtyard_area(c.footprint)
        except (OSError, KeyError, ValueError):
            missing += 1
    return area, missing


def expand_hidden(c: Comp) -> dict[str, Optional[str]]:
    """Pin map including hidden pins stacked on a visible pin (same position and name)."""
    out = dict(c.pins)
    if not kl.available() or not c.pins:
        return out
    ps = kl.pins(c.symbol)
    vis = {(p.x, p.y): p for p in ps if not p.hidden}
    for p in ps:
        if p.hidden and p.etype != "no_connect" and p.number not in out:
            v = vis.get((p.x, p.y))
            if v is not None and v.number in out:
                out[p.number] = out[v.number]
    return out
