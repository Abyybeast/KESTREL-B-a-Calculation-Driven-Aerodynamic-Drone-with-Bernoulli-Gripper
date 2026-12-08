"""Design report writer: Markdown (for the repository), self-contained HTML and PDF.

The PDF is printed from the HTML with a headless Chromium when one is installed;
otherwise a figures-only PDF is assembled with matplotlib.
"""

from __future__ import annotations

import base64
import datetime as dt
import html
import os
import shutil
import subprocess
from pathlib import Path

from kestrel.core import paths
from kestrel.core.context import Context
from kestrel.core.state import DesignState

FIGURES = [
    ("m1_mass", "mass_budget", "Mass budget by part"),
    ("m2_propulsion", "pareto", "Propulsion search: endurance vs all-up mass, Pareto front"),
    ("m2_propulsion", "thrust_power_vs_rpm", "Rotor thrust and power vs rpm (BEMT)"),
    ("m2_propulsion", "motor_map", "Motor efficiency map with hover and full-throttle points"),
    ("m2_propulsion", "induced_velocity", "Induced velocity along the blade (hover)"),
    ("m3_aero", "arm_download", "Blade arm download in the rotor slipstream, segment by segment"),
    ("m3_aero", "power_vs_speed", "Electrical power vs forward speed"),
    ("m3_aero", "drag_breakdown", "Drag breakdown at cruise"),
    ("m4_structure", "arm_trade", "Frame trade: moulded CF vs printed blade arm over the geometry grid"),
    ("m4_structure", "arm_blade", "The chosen blade arm: chord, wall stress and deflection along the span"),
    ("m4_structure", "campbell", "Campbell diagram of the blade arm"),
    ("m4_structure", "safety_factors", "Static safety factors"),
    ("m5_gripper", "lift_vs_gap", "Gripper lift vs gap"),
    ("m5_gripper", "gap_pressure", "Pressure distribution in the gap"),
    ("m5_gripper", "blower_operating_point", "Blower operating point"),
    ("m5_gripper", "bernoulli_vs_vortex", "Bernoulli vs vortex gripper (PLAN 5f)"),
    ("m6_dynamics", "*", "Flight dynamics"),
    ("m7_cad", "*", "CAD"),
    ("m9_electronics", "current_budget", "Battery current budget"),
    ("m8_verify", "payload_capacity", "Payload capacity: every limit, the smallest governs"),
    ("m9_electronics", "conductor_width", "IPC-2221 conductor widths on the PDB"),
    ("m9_electronics", "bec_design", "5 V buck converter design"),
    ("m9_electronics", "sense_transfer", "Current-sense transfer"),
    ("m9_electronics", "electrical_checks", "M9 electrical design checks"),
    ("m9_electronics", "placement", "Board placement (courtyards, top and bottom)"),
    ("m9_electronics", "pdb_render_top", "Power / gripper board, KiCad 3D render (top)"),
    ("m9_electronics", "fc_render_top", "Flight controller, KiCad 3D render (top)"),
    ("m9_electronics", "fc_render_bottom", "Flight controller, KiCad 3D render (bottom)"),
    ("m8_verify", "requirement_margins", "Requirement margins"),
    ("m8_verify", "sensitivity_tornado", "Sensitivity study"),
    ("m8_verify", "convergence", "AUW convergence"),
]


def _figures() -> list[tuple[Path, str]]:
    out = []
    for mod, name, cap in FIGURES:
        d = paths.PLOTS / mod
        if name == "*":
            for p in sorted(d.glob("*.png")) if d.exists() else []:
                out.append((p, f"{cap}: {p.stem.replace('_', ' ')}"))
        elif (d / f"{name}.png").exists():
            out.append((d / f"{name}.png", cap))
    return out


def _pcb_build() -> dict:
    f = paths.OUTPUTS / "pcb" / "build_report.json"
    try:
        import json
        return json.loads(f.read_text()) if f.exists() else {}
    except (OSError, ValueError):
        return {}


def _g(state, k, f="{:.3g}", scale=1.0, unit=""):
    v = state.get(k)
    if v is None:
        return "—"
    try:
        return (f.format(float(v) * scale) + (" " + unit if unit else "")).strip()
    except (TypeError, ValueError):
        return str(v)


def summary_rows(state: DesignState) -> list[tuple[str, str]]:
    gd = state.get("gripper_dims") or {}
    rows = [
        ("All-up mass (payload excluded)", _g(state, "m_auw", "{:.3f}", unit="kg")),
        ("Prop / motor / battery", f"{state.get('prop_id', '—')} / {state.get('motor_id', '—')} / {state.get('battery_id', '—')}"),
        ("ESC", str(state.get("esc_id", "—"))),
        ("Wheelbase (motor-to-motor)", _g(state, "L_wheelbase", "{:.0f}", 1000, "mm")),
        ("Hover: rpm / throttle / power", f"{_g(state, 'rpm_hover', '{:.0f}')} rpm / {_g(state, 'throttle_hover', '{:.2f}')} / "
                                          f"{_g(state, 'P_hover', '{:.0f}', unit='W')}"),
        ("Endurance gripper off / on", f"{_g(state, 't_hover', '{:.1f}', 1 / 60)} / {_g(state, 't_hover_gripper', '{:.1f}', 1 / 60)} min"),
        ("Thrust / weight (with payload)", _g(state, "tw_ratio", "{:.2f}")),
        ("Figure of merit (BEMT)", _g(state, "FM_bemt", "{:.3f}")),
        ("Hub body frontal area / C_D", f"{_g(state, 'body_frontal_area', '{:.0f}', 1e6, 'mm²')} / "
                                       f"{_g(state, 'CD_body', '{:.2f}')}"),
        ("Minimum-power speed / cruise pitch", f"{_g(state, 'V_min_power', '{:.2f}', unit='m/s')} / "
                                               f"{_g(state, 'theta_cruise', '{:.1f}', 57.29578, 'deg')}"),
        ("Cruise power over the minimum (R7)", _g(state, "cruise_power_excess", "{:.1f}", 100, "%")),
        ("Frame: blade arms", _arm_text(state)),
        ("Frame: hub box girder", _hub_text(state)),
        ("Payload capacity (governing limit)", _payload_text(state)),
        ("Payload the structure allows (landing gear)", _g(state, "payload_limit_structure", "{:.2f}", unit="kg")),
        ("Tip deflection / f1 / f1 ratio", f"{_g(state, 'delta_tip', '{:.3f}', 1000, 'mm')} / {_g(state, 'f1_arm', '{:.0f}', unit='Hz')}"
                                           f" / {_g(state, 'f1_ratio', '{:.2f}')}"),
        ("Plates (box flanges)", _g(state, "plate_t", "{:.1f}", 1000, "mm CF laminate, top and base")),
        ("Minimum static SF", f"{_g(state, 'SF_min', '{:.2f}')} ({_note(state, 'SF_min')})"),
        ("Gripper", f"{state.get('gripper_type', '—')}, blower {state.get('blower_id', '—')}, R_g {_g(state, 'R_g', '{:.1f}', 1000, 'mm')}"
                    f", h* {_g(state, 'h_star', '{:.2f}', 1000, 'mm')}"),
        ("Gripper peak lift / required", f"{_g(state, 'F_peak', '{:.2f}', unit='N')} / {_g(state, 'F_required', '{:.2f}', unit='N')}"),
        ("Gripper mass / power", f"{_g(state, 'm_gripper', '{:.0f}', 1000, 'g')} / {_g(state, 'P_blower', '{:.1f}', unit='W')}"),
        ("Stability margins (roll)", _margins(state)),
        ("Wind 8 m/s position error", _g(state, "wind_pos_error", "{:.3f}", unit="m")),
    ]
    if gd:
        rows.append(("Gripper disc / fairing height", f"{gd.get('disc_t', 0) * 1000:.1f} mm / {gd.get('fairing_h', 0) * 1000:.0f} mm"))
    return rows


def _arm_text(state) -> str:
    a = state.get("arm") or {}
    if not a:
        return "—"
    return (f"option {a.get('key', '?')} ({a.get('material', '')}): NACA 00{round(a['tc'] * 100):02d} blade, chord "
            f"{a['c_root'] * 1000:.0f} -> {a['c_tip'] * 1000:.0f} mm (vertical), wall {a['t_wall'] * 1000:.2f} mm, "
            f"{a['L'] * 1000:.0f} mm from the root clamp, root socket {a['L_socket'] * 1000:.0f} mm "
            f"({a.get('socket_governs', '')}), {a['m_blade'] * 1000:.1f} g blade + {a['m_socket'] * 1000:.1f} g socket "
            f"per arm; SF strength {a['SF_strength']:.1f}, buckling {a['SF_buckling']:.1f}")


def _hub_text(state) -> str:
    h = state.get("hub_params") or {}
    if not h:
        return "—"
    return (f"{h['side'] * 1000:.0f} mm square (turned to face the arms), {h['h_box'] * 1000:.0f} mm deep, webs "
            f"{h['t_web'] * 1000:.1f} mm, root clamp at {h.get('r_root', float('nan')) * 1000:.0f} mm, "
            f"min SF {h.get('SF_min', float('nan')):.1f}")


def _payload_text(state) -> str:
    pc = state.get("payload_capacity") or {}
    if not pc.get("limits"):
        return "—"
    return f"{pc['m_max']:.3f} kg, set by {pc['governing']}"


def payload_lines(state) -> list[str]:
    """Markdown: every payload limit of the design, smallest first (kestrel.m8_verify.payload)."""
    pc = state.get("payload_capacity") or {}
    if not pc.get("limits"):
        return []
    L = ["\n## Payload capacity: how much the vehicle can lift\n",
         f"Design payload {pc.get('m_payload_design', float('nan')) * 1000:.0f} g. Each limit is the payload at "
         "which one requirement or one structural check is met exactly; the smallest governs. The frame limit is "
         "the strength of the structure; it is only reached if the motors could give that thrust.\n",
         "| Limit | Payload [kg] | How |", "|---|---|---|"]
    how = pc.get("how") or {}
    for k, v in pc["limits"].items():
        mark = " **(governs)**" if k == pc["governing"] else ""
        L.append(f"| {k}{mark} | {v:.3f} | {how.get(k, '')} |")
    return L


def trade_lines(state) -> list[str]:
    """Markdown: why the arm is built the way it is (M4 trade over the blade options)."""
    tt = state.get("arm_trade") or {}
    bp = tt.get("best_per_option") or {}
    if not bp:
        return []
    L = ["\n## Frame trade: how to build the blade arms\n",
         "Each option was sized over the geometry grid (root chord, taper, thickness ratio) for the same loads "
         "and checks; J is the mission-averaged equivalent mass: arm, socket, pod, hub webs and plates plus hover "
         "download and cruise drag converted to mass through the marginal power costs of the M3 trim model.\n",
         "| Option | Meets all checks | Root chord | Taper | t/c | Wall | Hub box | Arm mass | Download | "
         "Cruise drag (4 arms) | J |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(bp):
        b = bp[k]
        L.append(f"| {b['option']} | {b.get('n_ok', 0)} of {b.get('n_evaluated', '?')} | {b['c_root'] * 1000:.0f} mm | "
                 f"{b['taper']:.2f} | {b['tc']:.2f} | {b['t_wall'] * 1000:.2f} mm | "
                 f"{b.get('hub_side', float('nan')) * 1000:.0f} mm | {b['mass_arm'] * 1000:.1f} g | "
                 f"{b['download']:.3f} N | {b['D_cruise']:.3f} N | {b['J'] * 1000:.1f} g-eq"
                 + ("" if b["ok"] else " (fails)") + " |")
    L.append(f"\nChosen: {_note(state, 'arm_option')}.")
    if tt.get("grid_edge"):
        L.append(f"The chosen point lies on the edge of the grid ({', '.join(tt['grid_edge'])}); the optimum may lie "
                 "beyond it.")
    return L


def _note(state, key) -> str:
    e = state.values.get(key)
    return (e.note or "") if e is not None else ""


def _margins(state) -> str:
    m = state.get("margins")
    if not isinstance(m, dict) or not m:
        return "—"
    r = m.get("roll", next(iter(m.values())))
    if not isinstance(r, dict):
        return "—"
    return f"GM {r.get('GM_dB', float('nan')):.1f} dB, PM {r.get('PM_deg', float('nan')):.0f} deg, f_c {r.get('f_c_hz', float('nan')):.1f} Hz"


def _cc_val(c, k):
    v = c.get(k)
    return "—" if v is None else f"{v:.4g}"


def _sens_rows(state) -> list[dict]:
    sens = state.get("sensitivity") or {}
    rows = sens.get("rows") or []
    keep = ("t_hover", "t_hover_gripper", "tw_ratio", "throttle_hover", "V_min_power", "cruise_power_excess",
            "delta_tip", "f1_ratio")
    out = []
    for r in rows:
        if r["output"] in keep and abs(r["change"]) > 1e-4:
            out.append(r)
    return out


def markdown(state: DesignState, ctx: Context, figs) -> str:
    mat = state.get("requirements_matrix") or []
    cc = state.get("cross_checks") or []
    hist = state.history or []
    L = []
    L.append("# KESTREL-B — Design Report\n")
    if ctx.req.author:
        L.append(f"by {ctx.req.author}\n")
    L.append(f"Generated {dt.datetime.now().strftime('%Y-%m-%d %H:%M')} by `scripts/run_pipeline.py` "
             f"(iteration {state.iteration}). All values SI unless stated. Requirement targets are provisional (PLAN §1).\n")
    n_pass = sum(r["pass"] for r in mat)
    L.append(f"**Requirements met: {n_pass} of {len(mat)}.** "
             f"Design closed: **{'yes' if state.get('design_closed') else 'no'}**.\n")
    conv = state.meta.get("converged")
    if conv is not None:
        L.append(f"AUW loop: {'converged' if conv else 'NOT converged'} after {len(hist)} iteration(s) "
                 f"(tolerance {ctx.di.convergence_tol:.0%}).\n")
    L.append("## Design summary\n\n| Item | Value |\n|---|---|")
    L += [f"| {a} | {b} |" for a, b in summary_rows(state)]
    L += trade_lines(state)
    L += payload_lines(state)
    L.append("\n## Requirements matrix\n\n| ID | Requirement | Value | Target | Status | Computed by |\n|---|---|---|---|---|---|")
    for r in mat:
        L.append(f"| {r['id']} | {r['text']} | {r['value_str']} {r['unit']} | {r['target']} | "
                 f"{'PASS' if r['pass'] else '**FAIL**'} | {r['source']} |")
    L.append("\n## Cross-method checks\n\n| Check | Method A | Method B | Error | Tolerance | Status | Note |\n|---|---|---|---|---|---|---|")
    for c in cc:
        err = "—" if c["error"] is None else (f"{c['error']:.1%}" if c.get("kind", "rel") == "rel" else f"{c['error']:.3f}")
        tol = f"{c['tolerance']:.0%}" if c.get("kind", "rel") == "rel" else f"{c['tolerance']:.3f}"
        L.append(f"| {c['check']} | {c['a']} = {_cc_val(c, 'value_a')} | {c['b']} = {_cc_val(c, 'value_b')} | {err} | {tol} | "
                 f"{c['status']} | {c.get('note', '')} |")
    sr = _sens_rows(state)
    if sr:
        L.append("\n## Sensitivity (one input at a time)\n\n| Input | Case | Output | Value | Change | Requirement met |\n|---|---|---|---|---|---|")
        for r in sr:
            L.append(f"| {r['parameter']} | {r['level']} | {r['output']} | {r['value']:.4g} | {r['change']:+.1%} | "
                     f"{'—' if r['requirement_met'] is None else ('yes' if r['requirement_met'] else '**no**')} |")
    if hist:
        L.append("\n## AUW convergence\n\n| Iteration | m_auw [kg] | change | prop / motor / battery |\n|---|---|---|---|")
        for h in hist:
            L.append(f"| {h.get('iteration')} | {h.get('m_auw', float('nan')):.4f} | {h.get('dm_rel', float('nan')):+.2%} | "
                     f"{h.get('prop_id', '')} / {h.get('motor_id', '')} / {h.get('battery_id', '')} |")
    mt = state.get("mass_table") or []
    if mt:
        L.append("\n## Mass budget\n\n| Part | Category | Material | Count | Mass each [g] | Total [g] | Source |\n|---|---|---|---|---|---|---|")
        for p in mt:
            L.append(f"| {p.get('part')} | {p.get('category', '')} | {p.get('material', '')} | {p.get('count', 1)} | "
                     f"{1000 * p.get('mass', 0) / max(p.get('count', 1), 1):.1f} | {1000 * p.get('mass', 0):.1f} | {p.get('source', '')} |")
    ec = state.get("electronics_checks") or []
    if ec:
        L.append("\n## Electronics (M9)\n\n| Check | Value | Limit | Status | Note |\n|---|---|---|---|---|")
        for c in ec:
            sc = 1e3 if c["unit"] == "m" else 1.0
            u = "mm" if c["unit"] == "m" else c["unit"]
            L.append(f"| {c['name']} | {c['value'] * sc:.4g} {u} | {c['comparator']} {c['limit'] * sc:.4g} {u} | "
                     f"{'PASS' if c['pass'] else '**FAIL**'} | {c.get('note', '')} |")
        pm = state.get("pcb_mass") or {}
        L.append("")
        for k, lab in (("pdb", "Power / gripper board"), ("fc", "Flight controller")):
            if k in pm:
                m = pm[k]
                L.append(f"- {lab}: {m['side'] * 1e3:.1f} mm square, {m['n_parts']} parts, "
                         f"{m['total'] * 1e3:.1f} g (laminate {m['laminate'] * 1e3:.1f} g, copper {m['copper'] * 1e3:.1f} g, "
                         f"parts {m['parts'] * 1e3:.1f} g)")
        px4 = state.get("px4_params") or {}
        if px4:
            L.append("- PX4 parameters: " + ", ".join(f"{k} = {v:.4g}" for k, v in px4.items()))
        kb = _pcb_build()
        for k, r in kb.items():
            kinds = lambda rep: "; ".join(f"{n}: {v['n']}x {v['example']}" for n, v in rep.get("by_type", {}).items())  # noqa: E731
            L.append(f"- KiCad {r['board']}: ERC {r['erc']['errors']} errors / {r['erc']['warnings']} warnings, "
                     f"DRC {r['drc']['errors']} errors / {r['drc']['warnings']} warnings, schematic parity "
                     f"{'clean' if not r['drc'].get('parity') else 'see report'}, {r['drc']['unconnected']} connections "
                     "still to route")
            for lab, rep in (("ERC", r["erc"]), ("DRC", r["drc"])):
                if rep.get("by_type"):
                    L.append(f"  - {lab}: {kinds(rep)}")
            for x in r["erc"].get("excluded", []):
                L.append(f"  - ERC exclusion (reviewed, in the .kicad_pro): {x['type']} {' / '.join(x['items'])}: "
                         f"{x['reason']}")
    L.append("\n## External tools\n")
    fea, cfd, cad = state.get("fea_report") or {}, state.get("cfd_report") or {}, state.get("cad_files") or {}
    L.append(f"- FEA (CalculiX): {'ran' if fea.get('ran') else 'not run — ' + str(fea.get('reason', 'n/a'))}")
    L.append(f"- CFD (OpenFOAM): {'ran' if cfd.get('ran') else 'not run — ' + str(cfd.get('reason', 'case files only'))}")
    L.append(f"- CAD (FreeCAD): {cad.get('status', 'macro written; run it in FreeCAD to build the solids') if cad else 'not run'}")
    kb = _pcb_build()
    L.append(f"- PCB (KiCad): {'built by scripts/build_pcb.py (' + ', '.join(kb) + ')' if kb else 'run scripts/build_pcb.py'}")
    L.append("\n## Figures\n")
    for p, cap in figs:
        rel = os.path.relpath(p, paths.REPORTS)
        L.append(f"![{cap}]({rel})\n\n*{cap}*\n")
    return "\n".join(L) + "\n"


CSS = """
body{font-family:Helvetica,Arial,sans-serif;max-width:1000px;margin:24px auto;color:#000;font-size:12.5px;line-height:1.45}
h1{font-size:22px;border-bottom:2px solid #0072BD;padding-bottom:4px} h2{font-size:16px;margin-top:26px;color:#0072BD}
table{border-collapse:collapse;width:100%;margin:8px 0} th,td{border:1px solid #bbb;padding:3px 6px;text-align:left;vertical-align:top}
th{background:#f0f0f0} tr:nth-child(even) td{background:#fafafa} strong{color:#A2142F}
img{max-width:100%;border:1px solid #ccc} figure{margin:14px 0;page-break-inside:avoid} figcaption{font-style:italic;color:#333}
code{background:#f3f3f3;padding:0 3px}
@media print{h2{page-break-after:avoid} table{page-break-inside:auto} tr{page-break-inside:avoid}}
"""


def to_html(md: str, figs) -> str:
    """Markdown -> HTML with pandoc when available (images inlined), else a minimal converter."""
    pandoc = shutil.which("pandoc")
    body = None
    if pandoc:
        try:
            r = subprocess.run([pandoc, "-f", "gfm", "-t", "html5"], input=md, capture_output=True, text=True, timeout=60)
            if r.returncode == 0:
                body = r.stdout
        except (OSError, subprocess.SubprocessError):
            body = None
    if body is None:
        body = "<pre>" + html.escape(md) + "</pre>"
    for p, _ in figs:
        rel = os.path.relpath(p, paths.REPORTS)
        data = base64.b64encode(p.read_bytes()).decode()
        body = body.replace(f'src="{rel}"', f'src="data:image/png;base64,{data}"')
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>KESTREL-B Design Report</title><style>{CSS}</style></head><body>{body}</body></html>"


def _windows_browsers() -> list[str]:
    """Chrome and Edge in their standard Windows install folders (both print to PDF headless)."""
    if os.name != "nt":
        return []
    roots = [os.environ.get(k) for k in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
    rel = (("Google", "Chrome", "Application", "chrome.exe"), ("Microsoft", "Edge", "Application", "msedge.exe"))
    return [str(Path(r, *p)) for p in rel for r in roots if r]


def find_chrome() -> str | None:
    for c in (os.environ.get("CHROME_PATH"), "/opt/pw-browsers/chromium-1243/chrome-linux64/chrome", shutil.which("chromium"),
              shutil.which("chromium-browser"), shutil.which("google-chrome"), shutil.which("chrome"),
              shutil.which("msedge"), *_windows_browsers()):
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    for p in sorted(Path("/opt/pw-browsers").glob("chromium-*/chrome-linux*/chrome")) if Path("/opt/pw-browsers").exists() else []:
        return str(p)
    return None


def to_pdf(html_path: Path, pdf_path: Path, figs) -> str:
    chrome = find_chrome()
    if chrome:
        try:
            r = subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                                f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()], capture_output=True, timeout=180)
            if r.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 1000:
                return "chromium"
        except (OSError, subprocess.SubprocessError):
            pass
    import matplotlib.image as mpimg  # noqa: PLC0415
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.backends.backend_pdf import PdfPages  # noqa: PLC0415

    with PdfPages(pdf_path) as pdf:
        for p, cap in figs:
            fig = plt.figure(figsize=(8.27, 11.69))
            ax = fig.add_axes([0.05, 0.1, 0.9, 0.8])
            ax.imshow(mpimg.imread(p))
            ax.axis("off")
            fig.text(0.5, 0.05, cap, ha="center")
            pdf.savefig(fig)
            plt.close(fig)
    return "matplotlib (figures only)"


def write(state: DesignState, ctx: Context) -> dict[str, Path]:
    paths.REPORTS.mkdir(parents=True, exist_ok=True)
    figs = _figures()
    md = markdown(state, ctx, figs)
    md_p = paths.REPORTS / "kestrel_b_report.md"
    md_p.write_text(md, encoding="utf-8")
    html_p = paths.REPORTS / "kestrel_b_report.html"
    html_p.write_text(to_html(md, figs), encoding="utf-8")
    pdf_p = paths.REPORTS / "kestrel_b_report.pdf"
    how = to_pdf(html_p, pdf_p, figs)
    state.meta["report_pdf_engine"] = how
    return {"markdown": md_p, "html": html_p, "pdf": pdf_p}
