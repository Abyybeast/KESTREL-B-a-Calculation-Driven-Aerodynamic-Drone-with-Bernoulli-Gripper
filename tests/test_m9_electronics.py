"""M9 electronics: every sizing equation against a hand calculation, then the board model.

Hand calculations are written out next to each reference value.  Tests that need the KiCad
libraries skip when they are not installed; the netlist round trip through kicad-cli is
marked ``external``.
"""

import json
import math
import os
import shutil

import pytest

from kestrel.m9_electronics import equations as eq
from kestrel.m9_electronics import kicad_lib as kl
from kestrel.m9_electronics import placement, sexp

needs_kicad = pytest.mark.skipif(not kl.available(), reason="KiCad 9 libraries not installed")
OZ = 34.79e-6  # [m] copper thickness of 1 oz/ft^2


# ------------------------------------------------------------------ preferred values
def test_e_series():
    assert len(eq.e_values(12, 1.0, 10.0)) == 13               # 1.0 ... 8.2 and 10
    assert eq.e_round(4650.0, 24) == pytest.approx(4700.0)     # |ln(4.7/4.65)| = 0.011 < |ln(4.3/4.65)|
    assert eq.e_round(40000.0, 96) == pytest.approx(40200.0)   # 4.02 is the E96 value next to 4.0
    assert eq.e_round(81000.0, 24, "up") == pytest.approx(82000.0)
    assert eq.e_round(81000.0, 24, "down") == pytest.approx(75000.0)
    with pytest.raises(ValueError):
        eq.e_round(0.0)


# ------------------------------------------------------------------ IPC-2221
def test_ipc2221_width_hand_calc():
    # I = k dT^0.44 A^0.725, k = 0.048 (outer), dT = 20 K, I = 10 A
    # 20^0.44 = exp(0.44 ln 20) = exp(1.318122) = 3.736400; k 20^0.44 = 0.179347
    # A = (10 / 0.179347)^(1/0.725): ln 55.7579 = 4.021019, / 0.725 = 5.546233,
    # exp(5.546233) = e^5.5 x e^0.046233 = 244.6919 x 1.047318 = 256.27 mil^2
    assert eq.ipc2221_area_mil2(10.0, 20.0, 0.048) == pytest.approx(256.27, rel=2e-4)
    # 2 oz = 69.58 um = 2.739370 mil  ->  w = 256.27 / 2.739370 = 93.55 mil = 2.3762 mm
    w = eq.ipc2221_width(10.0, 20.0, 0.048, 2 * OZ)
    assert w == pytest.approx(2.3762e-3, rel=5e-4)
    assert eq.ipc2221_current(w, 2 * OZ, 20.0, 0.048) == pytest.approx(10.0, rel=1e-9)


def test_via_current_hand_calc():
    # IPC-2221 on the plated barrel of a via (IPC-2152 rates a via like a conductor of the same
    # cross-section): drill d = 0.3 mm, plating t = 20 um (IPC-6012 Class 2 minimum average)
    # A = pi t (d - t) = pi x 20e-6 x 280e-6 = 1.759292e-8 m^2 = 1.759292e-8 / (25.4e-6)^2 = 27.2691 mil^2
    assert eq.PLATING_IPC6012_CLASS2 == pytest.approx(20e-6)
    assert eq.via_barrel_area(0.3e-3, 20e-6) == pytest.approx(1.759292e-8, rel=1e-6)
    # inner-layer k = 0.024, dT = 20 K: 20^0.44 = 3.736400; 27.2691^0.725 = exp(0.725 x ln 27.2691)
    # = exp(0.725 x 3.305755) = exp(2.396672) = 10.98656  ->  I = 0.024 x 3.736400 x 10.98656 = 0.98520 A
    assert eq.via_current(0.3e-3, 20e-6, 20.0, 0.024) == pytest.approx(0.98520, rel=1e-4)
    # vias per pad: ceil(I / I_via), at least one
    assert eq.via_count(1.8, 0.98520) == 2          # 1.8 / 0.98520 = 1.827
    assert eq.via_count(2 * 0.98520, 0.98520) == 2  # exactly two vias' worth: two, not three
    assert eq.via_count(0.0, 0.98520) == 1          # sense and signal pads: one via


# ------------------------------------------------------------------ sensing
def test_shunt_select_hand_calc():
    shunts = [(0.0005, 3.0, "a"), (0.001, 3.0, "b"), (0.002, 3.0, "c")]
    # 50 A: 2 mOhm dissipates 5 W > 3 W -> out.  0.5 mOhm x 100 = 0.05 V/A -> 2.5 V <= 2.805 V;
    # 1 mOhm x 50 = 0.05 V/A as well -> tie, the lower R wins (half the loss).  x200 / x100 overflow.
    s = eq.shunt_select(50.0, 2.805, [20, 50, 100, 200], shunts)
    assert (s["R"], s["G"], s["id"]) == (0.0005, 100, "a")
    assert s["V_per_A"] == pytest.approx(0.05)
    assert s["I_fs"] == pytest.approx(56.1)          # 2.805 / 0.05
    assert s["P_design"] == pytest.approx(1.25)      # 50^2 x 0.5e-3
    with pytest.raises(ValueError):
        eq.shunt_select(500.0, 2.805, [20], shunts)


def test_dividers_and_filter():
    # 4S at 4.20 V x 1.25 over-range = 21.0 V into 3.3 V: R_top = 10k (21/3.3 - 1) = 53.64k -> E24 up 56k
    r = eq.e_round(eq.divider_top(10e3, 21.0, 3.3), 24, "up")
    assert eq.divider_top(10e3, 21.0, 3.3) == pytest.approx(53636.4, rel=1e-5)
    assert r == pytest.approx(56e3)
    assert eq.divider_out(21.0, 56e3, 10e3) == pytest.approx(3.18182, rel=1e-5)   # 21 x 10 / 66
    assert eq.rc_resistor(1600.0, 100e-9) == pytest.approx(994.72, rel=1e-5)     # 1 / (2 pi 1600 1e-7)


# ------------------------------------------------------------------ buck converter
def test_buck_hand_calc():
    # 4S full charge 16.8 V -> 5 V, 400 kHz, ripple 0.3 x 3 A = 0.9 A
    # L = 5 (16.8 - 5) / (16.8 x 400e3 x 0.9) = 59 / 6.048e6 = 9.7553 uH
    assert eq.buck_inductance(16.8, 5.0, 400e3, 0.9) == pytest.approx(9.7553e-6, rel=1e-4)
    # with 10 uH: dI = 59 / (16.8 x 400e3 x 10e-6) = 59 / 67.2 = 0.87798 A
    di = eq.buck_ripple(16.8, 5.0, 400e3, 10e-6)
    assert di == pytest.approx(0.87798, rel=1e-4)
    # C_ripple = dI / (8 f dV) = 0.87798 / (8 x 400e3 x 0.02) = 13.72 uF
    assert eq.buck_cout_ripple(di, 400e3, 0.02) == pytest.approx(13.718e-6, rel=1e-3)
    # C_step = I / (2 pi f_c dV) = 1.8 / (2 pi x 40e3 x 0.25) = 28.648 uF
    assert eq.buck_cout_step(1.8, 40e3, 0.25) == pytest.approx(28.648e-6, rel=1e-4)
    # D at 13.2 V = 0.378788; I_rms = 1.8 sqrt(0.378788 x 0.621212) = 1.8 x 0.485085 = 0.873153 A
    assert eq.buck_duty(13.2, 5.0) == pytest.approx(0.378788, rel=1e-5)
    assert eq.buck_cin_rms(1.8, 5.0 / 13.2) == pytest.approx(0.873153, rel=1e-5)


# ------------------------------------------------------------------ thermal and switches
def test_thermal_hand_calc():
    assert eq.ldo_dissipation(4.6, 3.3, 0.3) == pytest.approx(0.39)               # 1.3 V x 0.3 A
    assert eq.junction_temperature(0.39, 90.0, 50.0) == pytest.approx(85.1)      # 50 + 0.39 x 90
    assert eq.conduction_loss(2.5, 0.075) == pytest.approx(0.46875)               # 2.5^2 x 0.075


def test_pmos_gate_hand_calc():
    # k_lo = 10 / 13.2 = 0.757576, k_hi = 15 / 16.8 = 0.892857, k_mid = 0.825216
    # R_s = 100k (1 / 0.825216 - 1) = 21.18k -> E24 nearest 22k (|ln 22/21.18| = 0.038 < |ln 20/21.18| = 0.057)
    # k = 100 / 122 = 0.819672 -> |Vgs| = 10.820 V at 13.2 V, 13.770 V at 16.8 V
    g = eq.pmos_gate_series(13.2, 16.8, 10.0, 15.0, 100e3)
    assert g["R_s"] == pytest.approx(22e3)
    assert g["vgs_at_vmin"] == pytest.approx(10.8197, rel=1e-4)
    assert g["vgs_at_vmax"] == pytest.approx(13.7705, rel=1e-4)
    assert g["ok"]
    with pytest.raises(ValueError):
        eq.pmos_gate_series(6.0, 25.2, 10.0, 15.0, 100e3)        # 6S-like spread: no ratio fits both


def test_fuse_led_crystal_i2c():
    ratings = [1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6.3]
    assert eq.fuse_rating(2.5611, 1.5, ratings) == 4                # need 3.84 A
    assert eq.led_resistor(5.0, 2.1, 0.002) == pytest.approx(1500)  # 1450 -> E24 up
    assert eq.led_resistor(3.3, 2.0, 0.002) == pytest.approx(680)   # 650 -> E24 up
    assert eq.crystal_load_caps(10e-12, 3e-12) == pytest.approx(15e-12)   # 2 (10 - 3) = 14 pF -> E12 15 pF
    r_min, r_max = eq.i2c_pullup_range(300e-9, 150e-12, 3.3, 0.4, 3e-3)
    assert r_min == pytest.approx(966.67, rel=1e-4)                 # (3.3 - 0.4) / 3 mA
    assert r_max == pytest.approx(2360.4, rel=1e-4)                 # 300 ns / (0.8473 x 150 pF)
    assert eq.i2c_pullup(300e-9, 150e-12, 3.3, 0.4, 3e-3) == pytest.approx(2200)


# ------------------------------------------------------------------ boards
def test_board_geometry_and_mass():
    # 30.5 + 3.2 + 2 x 0.6 + 2 x 0.5 = 35.9 mm
    assert eq.stack_board_side(30.5e-3, 3.2e-3, 0.6e-3, 0.5e-3) == pytest.approx(35.9e-3)
    assert eq.stack_bay_side(43.8e-3, 2e-3) == pytest.approx(39.8e-3)          # 43.8 - 2 x 2
    # 35.9 mm square: A = 1.288810e-3 m^2; laminate 1.28881e-3 x 1.6e-3 x 1850 = 3.81488 g
    # copper 2 layers x A x 0.6 x 69.58 um x 8960 = 0.96419 g; parts 1e-3 m^2 x 3.5 kg/m^2 = 3.5 g
    m = eq.board_mass(35.9e-3, 35.9e-3, 1.6e-3, 1850.0, [2 * OZ] * 2, 0.6, 1e-3, 3.5)
    assert m["laminate"] == pytest.approx(3.81488e-3, rel=1e-5)
    assert m["copper"] == pytest.approx(0.96419e-3, rel=1e-4)
    assert m["parts"] == pytest.approx(3.5e-3)
    assert m["total"] == pytest.approx(m["laminate"] + m["copper"] + m["parts"])


# ------------------------------------------------------------------ KiCad file handling
def test_board_yaw_and_px4_rotation():
    from kestrel.m9_electronics import boards as bd

    # top edge (90 deg in the y-up frame) must face M1 at 315 deg: yaw = 315 - 90 = 225 deg;
    # left 180 -> M3 45: 45 - 180 = -135 = 225; bottom 270 -> M2 135: -135 = 225; right 0 -> M4 225
    assert bd.board_yaw_deg() == pytest.approx(225.0)
    # board arrow (top edge) then points at 90 + 225 = 315 deg CCW = 45 deg clockwise -> ROTATION_YAW_45 = 1
    assert bd.px4_board_rotation(225.0) == 1
    assert bd.px4_board_rotation(0.0) == 6                 # arrow at 90 deg CCW = 270 deg CW (ROTATION_YAW_270)
    with pytest.raises(ValueError):
        bd.px4_board_rotation(10.0)


def test_sexp_round_trip():
    text = '(a "quoted \\"x\\" \\\\ y" (b 1 2.5) (c (d "")) bare)'
    tree = sexp.parse(text)
    assert tree[1] == 'quoted "x" \\ y' and isinstance(tree[1], sexp.Q)
    assert sexp.find(tree, "b") == ["b", "1", "2.5"]
    assert sexp.parse(sexp.dumps(tree)) == tree


def test_placement_rotation_matches_pcbnew():
    # values read back from pcbnew 9 (JST-GH pad 1 at (-3.125, -1.85), see placement.py)
    assert placement.rotate(-3.125, -1.85, 90.0, "F") == pytest.approx((-1.85, 3.125))
    assert placement.rotate(-3.125, -1.85, 0.0, "B") == pytest.approx((-3.125, 1.85))
    assert placement.rotate(-3.125, -1.85, 90.0, "B") == pytest.approx((1.85, 3.125))
    assert placement.rect_at((-1, -2, 3, 4), 90.0, "F") == pytest.approx((-2, -3, 4, 1))


@pytest.fixture(scope="module")
def params(ctx_min):
    """M9 on the reference fixture with the synthetic catalog."""
    import kestrel.m9_electronics as m9
    from kestrel.core.reference_state import reference_state

    st = reference_state()
    summary = m9.run(st, ctx_min)
    return st, summary


def test_m9_runs_on_reference(params):
    st, summary = params
    p = st["pcb_params"]
    assert summary["checks"] == len(st["electronics_checks"])
    # 4S: V_max = 16.8 V, V_min = 13.2 V; battery sense full scale above I_batt_max
    assert p["power"]["V_max"] == pytest.approx(16.8) and p["power"]["V_min"] == pytest.approx(13.2)
    s = p["power"]["sense"]["battery"]
    assert s["I_fs"] >= s["I_design"]
    assert st["px4_params"]["BAT1_N_CELLS"] == 4
    assert st["px4_params"]["SENS_BOARD_ROT"] == 1
    assert st["px4_params"]["BAT1_A_PER_V"] == pytest.approx(1.0 / s["V_per_A"])
    hub = st["hub_params"]
    assert p["boards"]["stack_bay_side"] == pytest.approx(hub["side"] - hub["t_web"] - 2 * 0.002)
    for c in st["electronics_checks"]:
        assert set(c) >= {"name", "value", "limit", "comparator", "unit", "pass"}


def test_fc_usb_is_a_jst_gh_header(params):
    """FC USB port: 4-pin JST-GH, Holybro Pixhawk baseboard USB pinout (1 VBUS, 2 DM, 3 DP, 4 GND), no CC nets."""
    from kestrel.m9_electronics import boards as bd

    st, _ = params
    b = bd.fc(st["pcb_params"])
    usb = [c for c in b.comps if c.block == "usb" and c.ref.startswith("J")]
    assert len(usb) == 1
    j = usb[0]
    assert j.fields["MPN"] == "SM04B-GHS-TB" and "JST_GH_SM04B" in j.footprint
    assert j.pins == {"1": "VBUS", "2": "USB_DM", "3": "USB_DP", "4": "GND"}
    assert not {"CC1", "CC2"} & set(b.nets())


@needs_kicad
def test_mcu_pin_functions_exist(ctx_min):
    """Every STM32 pin the FC uses offers the peripheral function the net needs."""
    from kestrel.m9_electronics import boards as bd

    by_name = {p.name: p for p in kl.pins(bd.MCU_SYMBOL)}
    for name, (net, alt) in bd.MCU_MAP.items():
        assert name in by_name, name
        if alt:
            assert alt in by_name[name].alternates, f"{name} has no {alt} (net {net})"


@needs_kicad
def test_board_pin_maps_and_placement(params):
    """Every connected pin exists in its symbol, and both boards fit the outline M9 reports."""
    from kestrel.m9_electronics import boards as bd
    from kestrel.m9_electronics import kicad_sch

    st, _ = params
    p = st["pcb_params"]
    for b in (bd.pdb(p), bd.fc(p)):
        for c in b.comps:
            kicad_sch._pin_nets(c)                       # raises on an unmapped or unknown pin
            assert kl.courtyard_area(c.footprint) > 0
        key = "pdb" if "pdb" in b.name else "fc"
        side = p["boards"][f"{key}_side"] * 1e3
        res = placement.place(b, side, side, p["boards"]["edge_margin"] * 1e3, p["boards"]["courtyard_gap"] * 1e3)
        assert res.unplaced == []
        lim = side / 2 - p["boards"]["edge_margin"] * 1e3 + 1e-6
        for it in res.items:
            if it.fixed_xy is None:
                x0, y0, x1, y1 = placement.rect_at(it.courtyard, it.rot, it.side)
                assert -lim <= it.x + x0 and it.x + x1 <= lim and -lim <= it.y + y0 and it.y + y1 <= lim, it.ref


@needs_kicad
def test_pdb_pour_links_and_shunt_orientation(params):
    """The battery class is carried by pours (track wider than every pad); each of its SMD pads on a layer
    without its net's pour gets vias to that pour, ceil(I_pad / I_via) of them; the shunt faces BAT+."""
    from kestrel.m9_electronics import boards as bd
    from kestrel.m9_electronics import kicad_build as kb

    st, _ = params
    p = json.loads(json.dumps(st["pcb_params"], default=float))
    cond, bec = p["power"]["conductors"], p["power"]["bec"]
    assert cond["I_via"] == pytest.approx(eq.via_current(cond["via_drill"], cond["via_plating"], cond["dT"],
                                                         cond["k_int"]))
    nl = lambda b: {(c.ref, pin): "/" + net for c in b.comps for pin, net in c.pins.items() if net}  # noqa: E731
    assert kb.pour_only_nets(bd.fc(p), nl(bd.fc(p))) == set()
    b = bd.pdb(p)
    netlist = nl(b)
    assert kb.pour_only_nets(b, netlist) == {"/GND", "/VBAT", "/VBAT_IN"}
    side = p["boards"]["pdb_side"] * 1e3
    res = placement.place(b, side, side, p["boards"]["edge_margin"] * 1e3, p["boards"]["courtyard_gap"] * 1e3)
    items = {it.ref: it for it in res.items}
    shunt = next(c for c in b.comps if c.orient)
    own, ref, num = shunt.orient
    other = next(n for n in items[shunt.ref].pads if n != own)
    tgt = items[ref].pad_world(num)
    d = lambda n: math.dist(items[shunt.ref].pad_world(n), tgt)  # noqa: E731
    assert d(own) < d(other)
    zs, _ = kb.zones(b, res, netlist)
    links, notes = kb.pour_links(b, res, netlist, zs, p)
    assert links and notes == []
    for lk in links:
        assert lk["net"] in {"/GND", "/VBAT", "/VBAT_IN"} and lk["to"] != lk["layer"]
        assert lk["vias"] == max(1, math.ceil(lk["current"] / cond["I_via"] - 1e-9))
        assert lk["stub_w"] >= p["boards"]["fab"]["track"] * 1e3 - 1e-9
    buck = next(c for c in b.comps if c.pad_current.get("1") == bec["i_design"])
    lk = next(lk for lk in links if (lk["ref"], lk["pad"]) == (buck.ref, "1"))
    assert lk["current"] == pytest.approx(bec["i_design"], abs=1e-4)


@pytest.mark.external
@needs_kicad
@pytest.mark.skipif(shutil.which(os.environ.get("KICAD_CLI", "kicad-cli")) is None, reason="kicad-cli not installed")
def test_schematic_netlist_round_trip(params, tmp_path):
    """The generated schematic, read back by KiCad, has exactly the connectivity of boards.py."""
    from kestrel.m9_electronics import boards as bd
    from kestrel.m9_electronics import kicad_build, kicad_sch

    st, _ = params
    p = json.loads(json.dumps(st["pcb_params"], default=float))
    for b in (bd.pdb(p), bd.fc(p)):
        sch = tmp_path / f"{b.name}.kicad_sch"
        sch.write_text(kicad_sch.build(b)[0], encoding="utf-8")
        assert kicad_build.verify_netlist(b, kicad_build.export_netlist(sch)) == []
        erc = kicad_build.erc(sch)
        # the only accepted ERC error: BMI088 SDO1/SDO2 (output pins in the KiCad symbol, tri-state
        # in SPI mode) share MISO
        assert erc["errors"] <= (1 if b.name == "kestrel_fc" else 0), erc
        assert math.isfinite(erc["warnings"])
