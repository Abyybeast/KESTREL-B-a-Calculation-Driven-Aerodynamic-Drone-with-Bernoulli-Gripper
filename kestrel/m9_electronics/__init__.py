"""Module 9 — electronics: power distribution + gripper board (PDB) and PX4 flight controller (FC).

Runs once the airframe loop has converged.  Every electrical value on the two KiCad boards
comes from here: conductor widths (IPC-2221) from the M2/M5 currents, shunt and amplifier
gain from the ADC range, battery divider, 5 V buck converter (L, C_out, C_in, feedback and
UVLO dividers), gripper load switch (P-FET loss, gate divider, fuse), FC 3.3 V regulator
choice by junction temperature, crystal load capacitors, I2C pull-ups and the board
outlines from the 30.5 mm stack pattern and the bay inside the hub box girder (between the web faces).

Writes ``pcb_params`` (consumed by scripts/build_pcb.py through outputs/pcb/pcb_params.json)
plus ``electronics_checks`` (each a value, a limit and pass/fail).  The KiCad files
themselves are built by scripts/build_pcb.py with KiCad's own Python (pcbnew).
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from kestrel.core import paths, plotting
from kestrel.core.context import Context
from kestrel.core.io import load_catalog
from kestrel.core.state import DesignState

from . import equations as eq

SOURCE = "m9_electronics"


def _check(name: str, value: float, limit: float, comparator: str, unit: str, note: str = "") -> dict:
    ok = value <= limit if comparator == "<=" else value >= limit
    return {"name": name, "value": float(value), "limit": float(limit), "comparator": comparator, "unit": unit,
            "pass": bool(ok), "note": note}


def _row(cat: pd.DataFrame, pid: str) -> dict:
    r = cat.loc[cat["id"] == pid]
    if r.empty:
        raise KeyError(f"electronics catalog has no part {pid!r}")
    d = r.iloc[0].to_dict()
    return {k: (None if (isinstance(v, float) and math.isnan(v)) else v) for k, v in d.items()}


def _part(row: dict) -> dict:
    """The fields the KiCad builder needs from a catalog row."""
    return {k: row.get(k) for k in ("id", "mpn", "manufacturer", "kicad_symbol", "kicad_footprint", "source_url",
                                    "data_status")}


def size_power(state: DesignState, ctx: Context, cat: pd.DataFrame) -> dict:
    el = ctx.di.electronics
    n_s = int(state["battery_cells"][0])
    v_max, v_min = n_s * el.cell_v_max, n_s * el.cell_v_min
    f = el.current_design_factor
    i_batt = f * float(state["I_batt_max"])
    i_esc = f * float(state["I_motor_max"])
    i_grip = f * float(state["P_blower"]) / v_min
    i_hover = float(state["P_hover_gripper"]) / float(state["battery_v_nom"])
    t2, t1 = el.copper_pdb_oz * el.oz_thickness, el.copper_fc_oz * el.oz_thickness
    k, dT = el.ipc_k_external, el.dT_conductor

    # ---- 5 V buck converter (BEC) -------------------------------------------------
    i_load = ctx.di.avionics_power / el.bec_v_out
    i_bec = el.bec_load_factor * i_load
    ripple_target = el.bec_k_ind * el.bec_i_rated
    L_min = eq.buck_inductance(v_max, el.bec_v_out, el.bec_f_sw, ripple_target)
    inductors = cat[cat["category"] == "inductor"].sort_values("value")
    ok_L = inductors[inductors["value"] >= L_min * (1 - 1e-6)]
    ind = _row(cat, (ok_L if not ok_L.empty else inductors).iloc[0 if not ok_L.empty else -1]["id"])
    L = float(ind["value"])
    ripple = eq.buck_ripple(v_max, el.bec_v_out, el.bec_f_sw, L)
    i_peak = el.bec_i_rated + ripple / 2.0
    c_rip = eq.buck_cout_ripple(ripple, el.bec_f_sw, el.bec_v_ripple)
    c_step = eq.buck_cout_step(i_bec, el.bec_crossover_ratio * el.bec_f_sw, el.bec_step_dv)
    c_eff = max(c_rip, c_step)
    n_cout = math.ceil(c_eff / el.mlcc_dc_bias_derating / el.bec_cout_unit)
    duty = eq.buck_duty(v_min, el.bec_v_out)
    i_cin = eq.buck_cin_rms(i_bec, duty)
    n_cin = max(1, math.ceil(i_cin / el.cin_irms_unit))
    r_fb = eq.e_round(eq.divider_top(el.bec_fb_bottom, el.bec_v_out, el.bec_v_ref), 96)
    v_out_act = el.bec_v_ref * (1 + r_fb / el.bec_fb_bottom)
    v_start = n_s * el.bec_uvlo_cell
    r_en = eq.e_round(eq.divider_top(el.bec_en_bottom, v_start, el.bec_en_v_th), 24)
    v_start_act = el.bec_en_v_th * (1 + r_en / el.bec_en_bottom)
    i_bec_in = i_bec * el.bec_efficiency**-1 * el.bec_v_out / v_min
    bec = {"part": _part(_row(cat, "lmr33630adda")), "i_load": i_load, "i_design": i_bec, "L_min": L_min, "L": L,
           "inductor": _part(ind), "ripple": ripple, "i_peak": i_peak, "isat": float(ind["i_max"]),
           "C_out_ripple": c_rip, "C_out_step": c_step, "n_cout": n_cout, "C_out_unit": el.bec_cout_unit,
           "duty_vmin": duty, "I_cin_rms": i_cin, "n_cin": n_cin, "C_in_unit": el.bec_cin_unit,
           "R_fb_top": r_fb, "R_fb_bottom": el.bec_fb_bottom, "V_out": v_out_act,
           "R_en_top": r_en, "R_en_bottom": el.bec_en_bottom, "V_start": v_start_act, "I_in_vmin": i_bec_in,
           "f_sw": el.bec_f_sw, "I_rated": el.bec_i_rated, "k_ind": el.bec_k_ind, "dc_bias": el.mlcc_dc_bias_derating}

    # ---- current and voltage sensing ----------------------------------------------
    v_fs = el.adc_vref * el.adc_headroom
    shunts = cat[(cat["category"] == "shunt") & cat["value"].isin(el.shunt_values)]
    sh = [(float(r.value), float(r.p_max_w), r.id) for r in shunts.itertuples()]
    amps = cat[cat["category"] == "current_sense"]
    gains = [g for g in el.sense_gains if (amps["value"] == g).any()]
    sense = {}
    for name, i_d in (("battery", i_batt), ("gripper", i_grip)):
        s = eq.shunt_select(i_d, v_fs, gains, sh)
        s["amp"] = _part(_row(cat, amps.loc[amps["value"] == s["G"], "id"].iloc[0]))
        s["shunt"] = _part(_row(cat, s["id"]))
        s["I_design"] = i_d
        s["P_hover"] = eq.conduction_loss(i_hover if name == "battery" else i_grip, s["R"])
        sense[name] = s
    r_vb = eq.e_round(eq.divider_top(el.vbat_divider_bottom, el.vbat_overrange * v_max, el.adc_vref), 24, "up")
    v_div = (r_vb + el.vbat_divider_bottom) / el.vbat_divider_bottom
    r_filt = eq.e_round(eq.rc_resistor(el.adc_filter_fc, el.adc_filter_c), 24)
    sense["vbat"] = {"R_top": r_vb, "R_bottom": el.vbat_divider_bottom, "ratio": v_div,
                     "V_adc_at_vmax": v_max / v_div}
    sense["filter"] = {"R": r_filt, "C": el.adc_filter_c, "f_c": 1.0 / (2 * math.pi * r_filt * el.adc_filter_c)}
    sense["px4"] = {"BAT1_V_DIV": v_div, "BAT1_A_PER_V": sense["battery"]["A_per_V"],
                    "BAT1_N_CELLS": n_s}

    # ---- gripper load switch --------------------------------------------------------
    pf = _row(cat, "fds9435a")
    r_hot = float(pf["r_on_ohm"]) * el.rds_temp_factor
    p_fet = eq.conduction_loss(i_grip, r_hot)
    tj_fet = eq.junction_temperature(p_fet, float(pf["rth_ja_kw"]), el.t_ambient)
    gate = eq.pmos_gate_series(v_min, v_max, el.mosfet_vgs_drive, el.vgs_abs_limit, el.gate_pullup)
    i_fuse = eq.fuse_rating(f * float(state["P_blower"]) / v_min, el.fuse_factor, el.fuse_ratings)
    fuses = cat[(cat["category"] == "fuse") & np.isclose(cat["value"].astype(float), i_fuse)]
    fuse = _row(cat, fuses.iloc[0]["id"]) if not fuses.empty else None
    tvs = _row(cat, "smaj20a")
    grip = {"pfet": _part(pf), "R_on_hot": r_hot, "P": p_fet, "Tj": tj_fet, "gate": gate,
            "nfet": _part(_row(cat, "n2n7002")), "fuse_rating": i_fuse, "fuse": _part(fuse) if fuse else None,
            "I_max": i_grip}

    # ---- conductors -----------------------------------------------------------------
    cond = {
        "t_cu_pdb": t2, "t_cu_fc": t1, "dT": dT, "oz_pdb": el.copper_pdb_oz, "oz_fc": el.copper_fc_oz,
        # one layer per net on the 2-layer PDB (battery pour on top, ground pour on the bottom),
        # so each pour carries the full current
        "w_trunk": eq.ipc2221_width(i_batt, dT, k, t2),
        "w_esc": eq.ipc2221_width(i_esc, dT, k, t2),
        "w_grip": eq.ipc2221_width(i_grip, dT, k, t2),
        "w_bec_in": eq.ipc2221_width(i_bec_in, dT, k, t2),
        "w_5v_pdb": eq.ipc2221_width(i_bec, dT, k, t2),
        "w_5v_fc": eq.ipc2221_width(i_bec, dT, k, t1),
        "w_3v3_fc": eq.ipc2221_width(el.fc_3v3_load, dT, k, t1),
        "w_signal": el.fab_min_track,
        **via_rules(el),
    }
    checks = [
        _check("ESC branch current vs ESC rating", i_esc, float(_esc_rating(state, ctx)), "<=", "A"),
        _check("BEC design current vs LMR33630 rating", i_bec, el.bec_i_rated, "<=", "A"),
        _check("BEC inductor peak current vs Isat (unverified)", i_peak, float(ind["i_max"]), "<=", "A"),
        _check("BEC feedback: output voltage error", abs(v_out_act - el.bec_v_out) / el.bec_v_out, 0.02, "<=", "-"),
        _check("BEC input voltage vs LMR33630 VIN max", v_max, float(_row(cat, "lmr33630adda")["v_max"]), "<=", "V"),
        _check("Battery shunt loss at max battery current vs rating", sense["battery"]["P_design"],
               float(_row(cat, sense["battery"]["id"])["p_max_w"]), "<=", "W"),
        _check("Battery sense at max battery current vs ADC range", sense["battery"]["V_per_A"] * i_batt, v_fs, "<=", "V"),
        _check("Gripper sense at max gripper current vs ADC range", sense["gripper"]["V_per_A"] * i_grip, v_fs, "<=", "V"),
        _check("Battery divider at full charge vs ADC range", v_max / v_div, v_fs, "<=", "V"),
        _check("Pack voltage vs INA240 common mode (unverified)", v_max, float(sense["battery"]["amp"] and
               _row(cat, sense["battery"]["amp"]["id"])["v_max"]), "<=", "V"),
        _check("Gripper P-FET junction temperature", tj_fet, el.tj_max, "<=", "C"),
        _check("Gripper P-FET |Vgs| at the cut-off voltage", gate["vgs_at_vmin"], el.mosfet_vgs_drive, ">=", "V"),
        _check("Gripper P-FET |Vgs| at full charge", gate["vgs_at_vmax"], el.vgs_abs_limit, "<=", "V"),
        _check("Gripper current vs P-FET rating", i_grip, float(pf["i_max"]), "<=", "A"),
        _check("TVS stand-off vs full-charge pack voltage", float(tvs["v_max"]), v_max, ">=", "V"),
    ]
    if fuse:
        checks.append(_check("Gripper fuse voltage rating (unverified)", float(fuse["v_max"]), v_max, ">=", "V"))
    return {"V_max": v_max, "V_min": v_min, "n_cells": n_s, "I_batt": i_batt, "I_esc": i_esc, "I_grip": i_grip,
            "I_hover": i_hover, "bec": bec, "sense": sense, "gripper": grip, "conductors": cond,
            "tvs": _part(tvs)}, checks


def via_rules(el) -> dict:
    """The fab via and the current one via carries (``conductors`` keys, read by scripts/build_pcb.py).

    Layer-change vias of the pour-only PDB nets are counted from this: IPC-2221 applied to the plated
    barrel with the inner-layer constant (the barrel is buried in laminate; IPC-2152 rates a via like
    a conductor of equal cross-section, so this is the conservative value), plating per IPC-6012 Class 2.
    """
    t = eq.PLATING_IPC6012_CLASS2
    return {"k_ext": el.ipc_k_external, "k_int": el.ipc_k_internal, "via_drill": el.fab_via_drill,
            "via_pad": el.fab_via_pad, "via_plating": t,
            "I_via": eq.via_current(el.fab_via_drill, t, el.dT_conductor, el.ipc_k_internal)}


def _esc_rating(state: DesignState, ctx: Context) -> float:
    av = load_catalog("avionics", ctx.catalog_dir)
    r = av.loc[av["id"] == state.get("esc_id")]
    return float(r["i_cont_a"].iloc[0]) if not r.empty else float("nan")


def size_fc(state: DesignState, ctx: Context, cat: pd.DataFrame) -> tuple[dict, list]:
    el = ctx.di.electronics
    v_in = el.bec_v_out - el.or_diode_vf
    ldos = []
    for r in cat[cat["category"] == "ldo"].itertuples():
        p = eq.ldo_dissipation(v_in, float(r.value), el.fc_3v3_load)
        ldos.append({"id": r.id, "P": p, "Tj": eq.junction_temperature(p, float(r.rth_ja_kw), el.t_ambient),
                     "i_max": float(r.i_max)})
    ok = [d for d in ldos if d["Tj"] <= el.tj_max and d["i_max"] >= el.fc_3v3_load]
    pick = min(ok or ldos, key=lambda d: d["Tj"])
    diode = _row(cat, "pmeg2010aet")
    r_vbus = eq.e_round(eq.divider_top(el.vbat_divider_bottom, el.bec_v_out, el.adc_vref * el.adc_headroom), 24)
    fc = {
        "ldo": {**pick, "part": _part(_row(cat, pick["id"])), "V_in": v_in, "options": ldos},
        "or_diode": {"part": _part(diode), "I": el.fc_5v_logic_load},
        "mcu": _part(_row(cat, "stm32h743vit6")), "imu": _part(_row(cat, "bmi088")),
        "baro": _part(_row(cat, "ms5611")), "esd": _part(_row(cat, "usblc6_2sc6")),
        "usb": _part(_row(cat, "jst_gh_4")), "sd": _part(_row(cat, "microsd_molex")),
        "crystal": _part(_row(cat, "crystal_8m")), "ferrite": _part(_row(cat, "ferrite_blm18")),
        "button": _part(_row(cat, "button_b3u")),
        "C_xtal": eq.crystal_load_caps(el.crystal_cl, el.c_stray),
        "R_i2c": eq.i2c_pullup(el.i2c_rise_time, el.i2c_bus_capacitance, 3.3, 0.4, el.i2c_sink_current),
        "R_led": {c: eq.led_resistor(3.3, vf, el.led_current) for c, vf in el.led_vf.items()},
        "vbus_div": {"R_top": r_vbus, "R_bottom": el.vbat_divider_bottom},
        "hse": el.hse_frequency, "crystal_cl": el.crystal_cl, "c_stray": el.c_stray,
        "i2c_t_rise": el.i2c_rise_time, "i2c_c_bus": el.i2c_bus_capacitance, "load_3v3": el.fc_3v3_load,
        "v_fs": el.adc_vref * el.adc_headroom,
    }
    c_eff = fc["C_xtal"] / 2 + el.c_stray
    checks = [
        _check("FC 3.3 V regulator junction temperature", pick["Tj"], el.tj_max, "<=", "C",
               f"{pick['id']} chosen of {len(ldos)} candidates"),
        _check("FC OR-diode current vs rating", el.fc_5v_logic_load, float(diode["i_max"]), "<=", "A"),
        _check("Crystal effective load capacitance error", abs(c_eff - el.crystal_cl) / el.crystal_cl, 0.10, "<=", "-"),
    ]
    return fc, checks


def size_boards(state: DesignState, ctx: Context, cat: pd.DataFrame) -> tuple[dict, list]:
    el = ctx.di.electronics
    s_min = eq.stack_board_side(el.stack_pattern, el.stack_hole_d, el.hole_keepout, el.edge_margin)
    hub = state["hub_params"]
    inner = float(hub["side"]) - float(hub["t_web"])        # web centrelines -> web faces
    bay = eq.stack_bay_side(inner, el.bay_clearance)
    boards = {"stack_side_min": s_min, "stack_bay_side": bay, "hub_inner_side": inner,
              "stack_pattern": el.stack_pattern, "hole_d": el.stack_hole_d, "hole_keepout": el.hole_keepout,
              "edge_margin": el.edge_margin,
              "rotation_deg": 45.0,
              "fab": {"track": el.fab_min_track, "clearance": el.fab_min_clearance, "via_drill": el.fab_via_drill,
                      "via_pad": el.fab_via_pad, "thickness": el.board_thickness},
              "placement_density": el.placement_density, "courtyard_gap": el.courtyard_gap}
    checks = [_check("FC (30.5 mm stack) fits the hub box (between the webs)", s_min, bay, "<=", "m",
                     "board edges face the arms, turned with the box (45 deg to the body axes)")]
    return boards, checks


def run(state: DesignState, ctx: Context) -> dict:
    el = ctx.di.electronics
    if el is None:
        raise ValueError("requirements.yaml has no design_inputs.electronics section")
    cat = load_catalog("electronics", ctx.catalog_dir)
    power, c1 = size_power(state, ctx, cat)
    fc, c2 = size_fc(state, ctx, cat)
    boards, c3 = size_boards(state, ctx, cat)
    params = {"power": power, "fc": fc, "boards": boards}

    # board outlines from the placement (KiCad footprints), else from the courtyard-area estimate;
    # masses from laminate, copper and courtyard area
    from . import boards as bd
    from . import kicad_lib as kl
    from . import placement as pl
    mass, layouts = {}, {}
    for name, builder in (("pdb", bd.pdb), ("fc", bd.fc)):
        b = builder(params)
        area, missing = bd.courtyard_area(b)
        est = max(boards["stack_side_min"], math.sqrt(area / (2 * el.placement_density)))
        unplaced: list = []
        if kl.available():
            res = pl.place(b, boards["stack_side_min"] * 1e3, boards["stack_bay_side"] * 1e3,
                           el.edge_margin * 1e3, el.courtyard_gap * 1e3)
            side, unplaced = res.side * 1e-3, res.unplaced
            layouts[name] = (b, res)
        else:
            side = est
        boards[f"{name}_side"] = side
        boards[f"{name}_side_estimate"] = est
        boards[f"{name}_unplaced"] = unplaced
        t_cu = [power["conductors"]["t_cu_pdb"]] * 2 if name == "pdb" else [power["conductors"]["t_cu_fc"]] * 4
        m = eq.board_mass(side, side, el.board_thickness, el.fr4_density, t_cu, el.copper_coverage, area,
                          el.component_areal_mass)
        mass[name] = {**m, "side": side, "side_estimate": est, "courtyard_area": area, "footprints_missing": missing,
                      "n_parts": len(b.comps), "n_unplaced": len(unplaced)}
        label = "PDB" if name == "pdb" else "FC"
        how = "greedy placement of the KiCad footprints" if layouts.get(name) else "courtyard-area estimate"
        c3.append(_check(f"{label} outline fits the hub box", side, boards["stack_bay_side"], "<=", "m", how))
        c3.append(_check(f"{label}: parts that did not fit", len(unplaced), 0, "<=", "-",
                         ", ".join(unplaced) if unplaced else "all placed"))
    cond = power["conductors"]
    c3.append(_check("Battery trunk width (full current in one 2 oz pour, IPC-2221) vs PDB width", cond["w_trunk"],
                     boards["pdb_side"] - 2 * el.edge_margin, "<=", "m",
                     "the top pour must stay this wide across the battery-input section"))
    if kl.available():
        pk = max(max(q.w, q.h) for q in kl.pads(bd.PAD_PWR)) * 1e-3
        c3.append(_check("ESC branch width (full current, one layer) vs ESC wire-pad length", cond["w_esc"], pk, "<=",
                         "m", bd.PAD_PWR.split(":")[1]))
    if kl.available():
        cy = kl.courtyard(bd.HOLE)
        c3.append(_check("Stack spacer OD vs mounting-hole keep-out (courtyard) diameter", el.stack_spacer_d,
                         min(cy[2] - cy[0], cy[3] - cy[1]) * 1e-3, "<=", "m", bd.HOLE.split(":")[1]))
    stack = state.get("pcb_stack") or {}
    if stack.get("placed"):
        # from the FreeCAD assembly (M7): component heights measured on the KiCad STEP models
        c3.append(_check("Board stack fits between the plates (slack after the minimum gaps)", stack["slack"] * 1e-3,
                         0.0, ">=", "m", f"{len(stack['boards'])} boards, spacers "
                         + " / ".join(f"{x:.1f}" for x in stack["spacer_lengths"]) + " mm"))
    yaw = bd.board_yaw_deg()
    boards["yaw_deg"] = yaw
    replaced = _replaced_mass(ctx)
    m_new = mass["pdb"]["total"] + mass["fc"]["total"]
    checks = c1 + c2 + c3
    if replaced > 0:
        checks.append(_check("Custom boards vs the bought FC + power module they replace (|dm|)",
                             abs(m_new - replaced), 0.010, "<=", "kg",
                             f"boards {m_new * 1e3:.1f} g vs catalog {replaced * 1e3:.1f} g"))

    s = state.set
    s("pcb_params", params, "SI", SOURCE, "inputs of scripts/build_pcb.py (also outputs/pcb/pcb_params.json)")
    s("pcb_mass", mass, "kg", SOURCE, "laminate + copper + parts (courtyard area x areal mass)")
    s("m_pcb", m_new, "kg", SOURCE, "PDB + FC estimate; M1 still books the bought FC + power module")
    s("electronics_checks", checks, "-", SOURCE)
    px4 = {**power["sense"]["px4"], "SENS_BOARD_ROT": bd.px4_board_rotation(yaw)}
    s("px4_params", px4, "-", SOURCE,
      "BAT1_* for the PX4 parameter file; SENS_BOARD_ROT for the FC turned with the stack (arrow = top edge)")
    out = paths.OUTPUTS / "pcb"
    out.mkdir(parents=True, exist_ok=True)
    (out / "pcb_params.json").write_text(json.dumps(params, indent=1, default=float))
    if ctx.plots:
        _plots(state, ctx, params, checks)
        if layouts:
            _placement_plot(layouts)
    n_fail = sum(not c["pass"] for c in checks)
    return {"checks": len(checks), "failed": n_fail, "BEC_L_uH": power["bec"]["L"] * 1e6,
            "shunt_mohm": power["sense"]["battery"]["R"] * 1e3, "gain": power["sense"]["battery"]["G"],
            "pdb_side_mm": boards["pdb_side"] * 1e3, "fc_side_mm": boards["fc_side"] * 1e3,
            "bay_mm": boards["stack_bay_side"] * 1e3,
            "m_pcb_g": m_new * 1e3}


def _replaced_mass(ctx: Context) -> float:
    av = load_catalog("avionics", ctx.catalog_dir)
    m = 0.0
    for cat_name in ("fc", "pm"):
        rows = av[av["category"] == cat_name]
        ids = [i for i in ("matek_h7a3_slim", "holybro_pm02_v3") if i in set(rows["id"])]
        if ids:
            m += float(rows.loc[rows["id"] == ids[0], "mass_kg"].iloc[0])
    return m


# ---------------------------------------------------------------------------------- plots
def _plots(state: DesignState, ctx: Context, p: dict, checks: list) -> None:
    el = ctx.di.electronics
    pw, cond = p["power"], p["power"]["conductors"]
    # 1. IPC-2221 conductor width vs current
    fig, ax = plotting.figure(size=(6.6, 4.2))
    i = np.linspace(0.1, 1.1 * pw["I_batt"], 300)
    for oz, ls in ((1.0, "-"), (2.0, "--")):
        ax.plot(i, [eq.ipc2221_width(x, el.dT_conductor, el.ipc_k_external, oz * el.oz_thickness) * 1e3 for x in i],
                ls, label=f"outer layer, {oz:.0f} oz, dT = {el.dT_conductor:.0f} K")
    pts = [("battery trunk", pw["I_batt"], cond["w_trunk"]), ("ESC branch", pw["I_esc"], cond["w_esc"]),
           ("gripper", pw["I_grip"], cond["w_grip"]), ("5 V bus", pw["bec"]["i_design"], cond["w_5v_pdb"])]
    for j, (lab, x, w) in enumerate(pts):
        ax.plot(x, w * 1e3, "o", color=plotting.color(j + 2), ms=7, label=f"{lab}: {x:.1f} A, {w * 1e3:.2f} mm")
    ax.set_xlabel("Current [A]")
    ax.set_ylabel("Conductor width [mm]")
    ax.set_title("IPC-2221 conductor width on the PDB (one outer layer per net)")
    ax.legend(fontsize=7.5, loc="upper left")
    plotting.save(fig, "conductor_width", SOURCE)

    # 2. battery current budget
    fig, ax = plotting.figure(size=(6.6, 3.8))
    n = ctx.di.n_rotors
    items = [(f"ESC {k + 1}", pw["I_esc"]) for k in range(n)] + [("gripper", pw["I_grip"]),
                                                                 ("5 V BEC input", pw["bec"]["I_in_vmin"])]
    y = np.arange(len(items))
    ax.barh(y, [v for _, v in items], color=[plotting.color(0)] * n + [plotting.color(1), plotting.color(2)])
    ax.set_yticks(y, [k for k, _ in items])
    ax.axvline(pw["I_batt"] / n, color="k", ls=":", lw=1, label=f"$I_{{batt,max}}$ / {n} = {pw['I_batt'] / n:.1f} A")
    ax.set_xlabel("Current at cut-off voltage [A]")
    ax.set_title(f"Battery current budget ($I_{{batt,max}}$ = {pw['I_batt']:.1f} A from M2)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0)
    plotting.save(fig, "current_budget", SOURCE)

    # 3. BEC ripple vs input voltage
    b = pw["bec"]
    fig, (a1, a2) = plotting.figure(1, 2, size=(9.6, 3.8))
    vin = np.linspace(pw["V_min"] * 0.95, pw["V_max"], 100)
    a1.plot(vin, [eq.buck_ripple(v, el.bec_v_out, el.bec_f_sw, b["L"]) for v in vin], label=f"L = {b['L'] * 1e6:.0f} uH")
    a1.axhline(el.bec_k_ind * el.bec_i_rated, color="k", ls="--", lw=1, label=f"target {el.bec_k_ind:g} x $I_{{rated}}$")
    a1.set_xlabel("Pack voltage [V]")
    a1.set_ylabel("Inductor ripple [A pk-pk]")
    a1.set_title("5 V buck: inductor ripple")
    a1.legend(fontsize=8)
    c_nom = b["n_cout"] * b["C_out_unit"]
    a2.bar(["ripple", "load step", "fitted\n(effective)"], [b["C_out_ripple"] * 1e6, b["C_out_step"] * 1e6,
           c_nom * el.mlcc_dc_bias_derating * 1e6], color=[plotting.color(0), plotting.color(1), plotting.color(4)])
    a2.set_ylabel("Output capacitance [uF]")
    a2.set_title(f"$C_{{out}}$: {b['n_cout']} x {b['C_out_unit'] * 1e6:.0f} uF (x{el.mlcc_dc_bias_derating} DC bias)")
    a2.grid(axis="x", alpha=0)
    plotting.save(fig, "bec_design", SOURCE)

    # 4. sense transfer
    fig, ax = plotting.figure(size=(6.6, 4.0))
    v_fs = el.adc_vref * el.adc_headroom
    for j, name in enumerate(("battery", "gripper")):
        s = pw["sense"][name]
        x = np.linspace(0, s["I_fs"], 50)
        ax.plot(x, s["V_per_A"] * x, color=plotting.color(j),
                label=f"{name}: {s['R'] * 1e3:g} mOhm x {s['G']:g} V/V")
        ax.plot(s["I_design"], s["V_per_A"] * s["I_design"], "o", color=plotting.color(j))
    ax.axhline(v_fs, color="k", ls="--", lw=1, label=f"ADC limit {el.adc_headroom:.0%} of {el.adc_vref} V")
    ax.set_xscale("log")
    ax.set_xlim(0.1, None)
    ax.set_xlabel("Current [A]")
    ax.set_ylabel("ADC input [V]")
    ax.set_title("Current sense transfer (markers: design maximum)")
    ax.legend(fontsize=8)
    plotting.save(fig, "sense_transfer", SOURCE)

    # 5. checks
    fig, ax = plotting.figure(size=(7.6, 0.32 * len(checks) + 1.2))
    marg = []
    for c in checks:
        v, lim = c["value"], c["limit"]
        if lim == 0:
            m = 1.0 if c["pass"] else -1.0
        else:
            m = (lim - v) / abs(lim) if c["comparator"] == "<=" else (v - lim) / abs(lim)
        marg.append(max(min(m, 1.0), -1.0))
    y = np.arange(len(checks))
    ax.barh(y, marg, color=[plotting.color(4) if c["pass"] else plotting.color(6) for c in checks])
    ax.set_yticks(y, [c["name"] for c in checks], fontsize=7)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Margin (limit - value) / limit [-], clipped at +-1")
    ax.set_title("M9 electrical design checks")
    ax.invert_yaxis()
    ax.grid(axis="y", alpha=0)
    plotting.save(fig, "electrical_checks", SOURCE)


def _placement_plot(layouts: dict) -> None:
    """Courtyard map of both boards, top and bottom side (what scripts/build_pcb.py puts in KiCad)."""
    from matplotlib.patches import Rectangle

    from .placement import rect_at
    fig, axs = plotting.figure(len(layouts), 2, size=(9.6, 4.6 * len(layouts)))
    axs = np.atleast_2d(axs)
    for row, (name, (b, res)) in enumerate(layouts.items()):
        h = res.side / 2
        for col, side in enumerate("FB"):
            ax = axs[row, col]
            ax.add_patch(Rectangle((-h, -h), res.side, res.side, fill=False, lw=1.6, ec="k"))
            for it in res.items:
                if not it.placed or (it.side != side and not it.both):
                    continue
                x0, y0, x1, y1 = rect_at(it.courtyard, it.rot, it.side)
                own = it.side == side
                colour = plotting.color(6) if it.ref.startswith("H") else plotting.color(0 if own else 7)
                ax.add_patch(Rectangle((it.x + x0, it.y + y0), x1 - x0, y1 - y0, fc=colour,
                                       alpha=0.45 if own else 0.15, ec="k", lw=0.5))
                if own and (x1 - x0) * (y1 - y0) > 6:
                    ax.text(it.x, it.y, it.ref, fontsize=5.5, ha="center", va="center")
            ax.set_xlim(-h - 1.5, h + 1.5)
            ax.set_ylim(h + 1.5, -h - 1.5)
            ax.set_aspect("equal")
            ax.set_xlabel("x [mm]")
            ax.set_ylabel("y [mm]")
            ax.set_title(f"{b.name.removeprefix('kestrel_').upper()}: {'top' if side == 'F' else 'bottom'} side, {res.side:.1f} mm square", fontsize=9)
    plotting.save(fig, "placement", SOURCE)
