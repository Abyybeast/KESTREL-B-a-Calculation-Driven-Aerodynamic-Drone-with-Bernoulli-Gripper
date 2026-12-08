#!/usr/bin/env python
"""Build the KiCad 9 projects of the power/gripper board and the PX4 flight controller.

Reads outputs/pcb/pcb_params.json (written by M9, run_pipeline.py) and writes, per board,
outputs/pcb/<pdb|fc>/: .kicad_sch, .kicad_pcb, .kicad_pro, ERC/DRC reports (JSON), schematic
PDF, board SVGs, 3D renders and a STEP model for the FreeCAD assembly, plus
outputs/pcb/build_report.json.

The circuit lives in kestrel/m9_electronics/boards.py, the values in M9: never edit the
generated KiCad files, change the template or the model and rebuild.

Stages per board: schematic + placed board with pours (kicad_build.build), then copper routing
with Freerouting 2.x (scripts/kicad_route.py exports the Specctra DSN, Freerouting routes it
headless with the board's own net classes and KiCad rules, the session is imported and the zones
refilled), then DRC again. A net class whose track is wider than every pad it must enter (the
PDB battery trunk) is left to its copper pours and reported, never narrowed: each of its pads that
sits on a layer without its net's pour gets vias to that pour (counted from the pad current, M9),
placed by kicad_board.py on the unrouted board and, when routing runs, left out of the router's
job and placed again after the import in the copper the routes left free. The outer pours of a net
that also has an inner plane (the FC ground) are left out of the router's job too, so it takes each
pad of that net to the plane itself. After the import every pour island is stitched to its net's main
copper (kicad_route.stitch_islands), and connections a plane's fill still leaves open (the router
counts a plane as solid even where its own routes split it) go to short repair jobs that give the
router the fills as they are. Gerber, drill,
placement and BOM files are written to <board>/gerbers/ only when routing is complete and the
DRC has no errors.

    python scripts/build_pcb.py              # both boards
    python scripts/build_pcb.py --board pdb  # one board
    python scripts/build_pcb.py --no-route   # placement and pours only (as before routing existed)
    python scripts/build_pcb.py --no-export  # skip PDF / SVG / render / STEP / Gerbers
Needs KiCad 9 (kicad-cli, its symbol and footprint libraries, and a Python with pcbnew:
KICAD_PYTHON, default /usr/bin/python3). Routing needs Java 25 and the Freerouting 2.x jar
(FREEROUTING_JAR, else ~/.cache/kestrel/freerouting/freerouting.jar or ~/.kicad-mcp/freerouting.jar).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kestrel.core import paths  # noqa: E402
from kestrel.core.state import DesignState  # noqa: E402
from kestrel.m9_electronics import boards as bd  # noqa: E402
from kestrel.m9_electronics import kicad_build as kb  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcb_route  # noqa: E402

JAVA_MIN = 25          # Freerouting 2.4+ is built for Java 25


def _java() -> tuple[str | None, str]:
    java = shutil.which("java")
    if not java:
        return None, "java not found"
    r = subprocess.run([java, "-version"], capture_output=True, text=True)
    m = re.search(r'version "(\d+)', r.stderr + r.stdout)
    if not m or int(m.group(1)) < JAVA_MIN:
        return None, f"Java {JAVA_MIN}+ needed for Freerouting 2.x ({m.group(1) if m else '?'} found)"
    return java, ""


def route(name: str, out: Path, java: str, jar: Path, passes: int, timeout_s: int) -> dict:
    """Route the placed board (route_once) and place the pour-only links where the routes left room.

    A pad whose link no longer fits after routing (the routes box it in) keeps its pre-routing link
    from kicad_board.py as fixed copper, and the board is routed again from its placed state.  The set
    of such pads only grows and is finite, so this ends after at most one attempt per link pad; a
    board without pour-only links is routed once.  Returns the report of the last attempt, with every
    attempt listed under "attempts"."""
    pcb = out / f"{name}.kicad_pcb"
    rdir = out / "route"
    rdir.mkdir(exist_ok=True)
    placed = rdir / f"{name}.placed.kicad_pcb"        # the board as kicad_board.py left it
    shutil.copy(pcb, placed)
    keep: list[str] = []
    attempts = []
    try:
        while True:
            rep = route_once(name, out, java, jar, passes, timeout_s, keep)
            pl = rep.get("board", {}).get("pour_links", {})
            attempts.append({"links_before_routing": list(keep), "freerouting": rep["freerouting"],
                             "unrouted": rep.get("board", {}).get("unrouted_connections"),
                             "links_missing": pl.get("missing_pads", [])})
            new = [k for k in pl.get("missing_pads", []) if k not in keep]
            if "board" not in rep or not new:
                break
            keep += new
            shutil.copy(placed, pcb)
    finally:
        placed.unlink(missing_ok=True)
    rep["attempts"] = attempts
    return rep


def _freerouting(name: str, out: Path, java: str, jar: Path, dsn: Path, ses: Path, passes: int, timeout_s: int,
                 pour_only: dict, optimize: bool, log_name: str) -> tuple[int, str]:
    """One headless Freerouting job on ``dsn``; writes its console log to <out>/route/<log_name>."""
    rdir = out / "route"
    # the .kicad_pro next to the DSN carries KiCad's own rules (hole clearance, edge, min track)
    pro = rdir / f"{name}.kicad_pro"
    shutil.copy(out / f"{name}.kicad_pro", pro)
    cmd = pcb_route.freerouting_cmd(java, jar, dsn, ses, [pro], passes=passes, threads=1,
                                    ignore_classes=pour_only, job_timeout_s=timeout_s, optimize=optimize)
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s + 600)
    log = "\n".join(ln for ln in (p.stdout + p.stderr).splitlines()
                    if not ln.startswith(("Picked up", "NOTE: Picked up")) and "Analytics" not in ln)
    # Freerouting's console log (INFO level, a few hundred lines): kept whole, it holds the
    # pre-routing design warnings as well as the pass history
    (rdir / log_name).write_text(log + "\n", encoding="utf-8")
    pro.unlink()
    return p.returncode, log


def route_once(name: str, out: Path, java: str, jar: Path, passes: int, timeout_s: int,
               keep: list[str]) -> dict:
    """DSN export -> Freerouting -> SES import + zone refill + pour-only links + stitching, then repair
    jobs while connections stay open. ``keep``: pads ("REF.PAD") whose pre-routing pour-only link goes
    into the DSN as fixed copper (the other links are placed after the import). Writes
    <out>/route/<name>.dsn/.ses and the Freerouting log; returns the routing report."""
    pcb = out / f"{name}.kicad_pcb"
    rdir = out / "route"
    dsn, ses = rdir / f"{name}.dsn", rdir / f"{name}.ses"
    for f in (dsn, ses, rdir / f"{name}.repair.dsn", rdir / f"{name}.repair.ses", rdir / "freerouting_tail.log",
              rdir / "freerouting_repair.log"):
        f.unlink(missing_ok=True)
    r = kb.run_pcbnew([str(Path(__file__).with_name("kicad_route.py")), "export", str(pcb), str(dsn),
                 ",".join(keep)])
    exp = json.loads(r.stdout.strip().splitlines()[-1])
    classes = exp["netclasses"]
    pour_only = pcb_route.pour_only_classes(classes)
    code, log = _freerouting(name, out, java, jar, dsn, ses, passes, timeout_s, pour_only, True, "freerouting.log")
    rep = {"tool": pcb_route.jar_info(jar), "passes_max": passes, "job_timeout_s": timeout_s,
           "freerouting": pcb_route.log_summary(log), "exit_code": code,
           "pour_only_classes": {k: {"nets": classes[k]["nets"], "reason": v} for k, v in pour_only.items()},
           "outer_pours_left_out": exp.get("outer_pours_left_out", {}),
           "dsn": f"route/{dsn.name}", "ses": f"route/{ses.name}"}
    if code != 0 or not ses.exists():
        rep["error"] = f"Freerouting exited {code} without a session file"
        return rep
    # the layout spec carries the pour-only links, placed again after the import (kicad_route.py)
    r = kb.run_pcbnew([str(Path(__file__).with_name("kicad_route.py")), "import", str(pcb), str(ses),
                 str(out / f"{name}.layout.json"), ",".join(keep)])
    rep["board"] = json.loads(r.stdout.strip().splitlines()[-1])
    # the router takes a plane for solid copper, so a plane its own routes have split still looks
    # connected to it: repair jobs give it the fills as they are and route what they left open, as
    # long as each job leaves fewer connections open (a job that does not is undone)
    rep["board"]["unrouted_after_stitching"] = rep["board"]["unrouted_connections"]
    rep["repairs"] = []
    while rep["board"]["unrouted_connections"] > 0:
        rr = repair(name, out, java, jar, passes, timeout_s, pour_only, rep["board"]["unrouted_connections"])
        rep["repairs"].append(rr)
        if not rr.get("kept"):
            break
        rep["board"].update({k: rr["board"][k] for k in ("tracks", "vias", "track_length_mm",
                                                          "unrouted_connections")})
    return rep


def repair(name: str, out: Path, java: str, jar: Path, passes: int, timeout_s: int, pour_only: dict,
           before: int) -> dict:
    """One repair job (kicad_route.py export-repair / import-repair, Freerouting without the
    optimiser): kept if it leaves fewer than ``before`` connections open, else the board is restored."""
    pcb = out / f"{name}.kicad_pcb"
    rdir = out / "route"
    dsn, ses = rdir / f"{name}.repair.dsn", rdir / f"{name}.repair.ses"
    backup = rdir / f"{name}.prerepair.kicad_pcb"
    shutil.copy(pcb, backup)
    try:
        r = kb.run_pcbnew([str(Path(__file__).with_name("kicad_route.py")), "export-repair",
                     str(pcb), str(dsn)])
        islands = json.loads(r.stdout.strip().splitlines()[-1])["fill_islands"]
        code, log = _freerouting(name, out, java, jar, dsn, ses, passes, timeout_s, pour_only, False,
                                 "freerouting_repair.log")
        rr = {"fill_islands": islands, "freerouting": pcb_route.log_summary(log), "exit_code": code,
              "unrouted_before": before}
        if code != 0 or not ses.exists():
            rr["error"] = f"Freerouting exited {code} without a session file"
            shutil.copy(backup, pcb)
            return rr
        r = kb.run_pcbnew([str(Path(__file__).with_name("kicad_route.py")), "import-repair",
                     str(pcb), str(ses)])
        rr["board"] = json.loads(r.stdout.strip().splitlines()[-1])
        rr["kept"] = rr["board"]["unrouted_connections"] < before
        if not rr["kept"]:
            shutil.copy(backup, pcb)
        return rr
    finally:
        backup.unlink(missing_ok=True)


def fabrication(name: str, out: Path, layers: int) -> dict:
    """Gerbers (X2), Excellon drill files with map, placement CSV and schematic BOM in <out>/gerbers/."""
    g = out / "gerbers"
    shutil.rmtree(g, ignore_errors=True)
    g.mkdir()
    pcb, sch = out / f"{name}.kicad_pcb", out / f"{name}.kicad_sch"
    cu = ["F.Cu"] + [f"In{i}.Cu" for i in range(1, layers - 1)] + ["B.Cu"]
    lay = cu + ["F.Paste", "B.Paste", "F.SilkS", "B.SilkS", "F.Mask", "B.Mask", "Edge.Cuts"]
    kb._run([kb.KICAD_CLI, "pcb", "export", "gerbers", "--layers", ",".join(lay), "--subtract-soldermask",
             "-o", str(g) + "/", str(pcb)])
    kb._run([kb.KICAD_CLI, "pcb", "export", "drill", "--format", "excellon", "--excellon-separate-th",
             "--generate-map", "--map-format", "gerberx2", "-o", str(g) + "/", str(pcb)])
    kb._run([kb.KICAD_CLI, "pcb", "export", "pos", "--format", "csv", "--units", "mm", "--side", "both",
             "-o", str(g / f"{name}-pos.csv"), str(pcb)])
    kb._run([kb.KICAD_CLI, "sch", "export", "bom", "--group-by", "Value,Footprint",
             "-o", str(g / f"{name}-bom.csv"), str(sch)])
    return {"dir": "gerbers", "files": sorted(f.name for f in g.iterdir())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--board", choices=("pdb", "fc", "all"), default="all")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--no-route", action="store_true")
    ap.add_argument("--route-passes", type=int, default=100, help="Freerouting max. auto-routing passes")
    ap.add_argument("--route-timeout", type=int, default=1800, help="Freerouting job time budget [s]")
    a = ap.parse_args(argv)
    ok, why = kb.tools_available()
    if not ok:
        print(f"KiCad not available: {why}")
        return 2
    pfile = paths.OUTPUTS / "pcb" / "pcb_params.json"
    if not pfile.exists():
        print("outputs/pcb/pcb_params.json missing: run python scripts/run_pipeline.py first")
        return 2
    java, jar, no_route_why = None, None, "--no-route given" if a.no_route else ""
    if not a.no_route:
        java, no_route_why = _java()
        jar = pcb_route.find_jar()
        if java and jar is None:
            no_route_why = "Freerouting jar not found (set FREEROUTING_JAR)"
        if no_route_why:
            print(f"routing skipped: {no_route_why}")
    p = json.loads(pfile.read_text())
    cond = p["power"]["conductors"]
    if "I_via" not in cond:
        # a pcb_params.json written before M9 sized the vias: the same M9 rule on the current inputs
        from kestrel.core.context import Context
        from kestrel.m9_electronics import via_rules
        cond.update(via_rules(Context.default().di.electronics))
        print("pcb_params.json predates the M9 via sizing: via rules taken from config/requirements.yaml "
              "(rerun M9 to store them)")
    st = DesignState.load()
    rev = f"it{st.iteration}"
    from kestrel.core.io import load_requirements

    author = load_requirements().author
    comments = ((f"by {author}",) if author else ()) + ("Generated by scripts/build_pcb.py from outputs/pcb/pcb_params.json (M9): do not edit,",
                "change kestrel/m9_electronics/boards.py or the model and rebuild.",
                f"Design state iteration {st.iteration}; every value printed here comes from M9.")
    rfile = paths.OUTPUTS / "pcb" / "build_report.json"
    reports = json.loads(rfile.read_text()) if rfile.exists() and a.board != "all" else {}
    for key, builder in (("pdb", bd.pdb), ("fc", bd.fc)):
        if a.board not in (key, "all"):
            continue
        b = builder(p)
        out = paths.OUTPUTS / "pcb" / key
        print(f"[{key}] {b.title}: {len(b.comps)} parts")
        rep = kb.build(b, p, out, rev, comments)
        d = rep["drc"]
        print(f"[{key}] placed: {d['unconnected']} unrouted, DRC {d['errors']} errors / {d['warnings']} warnings")
        pl = rep["pcbnew"].get("pour_links", {})
        if pl.get("pads"):
            print(f"[{key}] pour-only nets: {pl['vias']} layer-change vias from {pl['pads']} pads to their pour"
                  + (f"; missing: {'; '.join(pl['missing'])}" if pl["missing"] else ""))
        if java and jar:
            rep["drc_before_routing"] = {k: d[k] for k in ("errors", "warnings", "unconnected", "by_type")}
            rep["routing"] = route(b.name, out, java, jar, a.route_passes, a.route_timeout)
            rep["drc"] = kb.drc(out / f"{b.name}.kicad_pcb")
            # pcbnew saves the project file with the board: the ERC is run again on the final .kicad_pro,
            # so the reported ERC and its exclusions are those of the files written
            rep["erc"] = kb.erc(out / f"{b.name}.kicad_sch", b.erc_accepted)
            rr = rep["routing"]
            for cls, v in rr["pour_only_classes"].items():
                print(f"[{key}]   {cls} ({', '.join(v['nets'])}): {v['reason']}")
            fr = rr["freerouting"]
            print(f"[{key}] Freerouting {rr['tool']['version']} ended {fr['state']}: {fr['unrouted']} unrouted, "
                  f"{fr['violations']} violations by its own check ({fr['preexisting_violations']} of them between "
                  f"fixed pads before routing)")
            if "board" in rr:
                print(f"[{key}] routed with Freerouting {rr['tool']['version']}: {rr['board']['tracks']} tracks, "
                      f"{rr['board']['vias']} vias, {rr['board']['track_length_mm']} mm; via drills restored "
                      f"{rr['board']['via_drills_restored'] or 'none'}")
                pl = rr["board"].get("pour_links", {})
                if pl.get("pads"):
                    print(f"[{key}] pour-only nets after routing: {pl['vias']} layer-change vias from {pl['pads']} "
                          "pads, placed in the copper the routes left free"
                          + (f" (fixed before routing, boxed in by the routes otherwise: "
                             f"{', '.join(pl['before_routing'])}; {len(rr['attempts'])} routing attempts)"
                             if pl.get("before_routing") else "")
                          + (f"; missing: {'; '.join(pl['missing'])}" if pl["missing"] else ""))
                for net, sv in rr["board"].get("stitching", {}).items():
                    print(f"[{key}] {net} pour islands: {sv['vias']} stitching vias ({sv.get('fanouts', 0)} of them "
                          f"fan-outs, {sv['via_mm'][0]}/{sv['via_mm'][1]} mm), {sv['groups_apart']} groups still apart "
                          f"({rr['board']['unrouted_before_stitching']} -> "
                          f"{rr['board'].get('unrouted_after_stitching', rr['board']['unrouted_connections'])} unrouted)")
                for i, rp in enumerate(rr.get("repairs", []), 1):
                    print(f"[{key}] repair job {i} (the fills as {rp.get('fill_islands')} islands, no optimiser): "
                          f"{rp['unrouted_before']} -> "
                          f"{rp.get('board', {}).get('unrouted_connections', '?')} unrouted, "
                          + ("kept" if rp.get("kept") else f"undone {rp.get('error', '')}".rstrip()))
            else:
                print(f"[{key}] routing failed: {rr.get('error')}")
        else:
            rep["routing"] = {"skipped": no_route_why}
        if not a.no_export:
            rep["files"] = kb.exports(b.name, out)
            plots = paths.PLOTS / "m9_electronics"
            plots.mkdir(parents=True, exist_ok=True)
            for side in ("top", "bottom"):
                f = out / f"{b.name}_render_{side}.png"
                if f.exists():
                    shutil.copy(f, plots / f"{key}_render_{side}.png")
            d = rep["drc"]
            if d["unconnected"] == 0 and d["errors"] == 0 and "board" in rep["routing"]:
                rep["fabrication"] = fabrication(b.name, out, b.layers)
            else:
                shutil.rmtree(out / "gerbers", ignore_errors=True)
                rep["fabrication"] = {"exported": False,
                                      "reason": f"{d['unconnected']} connections unrouted, {d['errors']} DRC errors: "
                                                "no Gerbers for an incomplete board"}
        e, d = rep["erc"], rep["drc"]
        print(f"[{key}] {rep['side_mm']:.1f} mm square, {rep['nets']} nets; ERC {e['errors']} errors / "
              f"{e['warnings']} warnings; DRC {d['errors']} errors / {d['warnings']} warnings, "
              f"{d['unconnected']} unrouted; pad placement error {rep['pcbnew']['pad_position_error_mm']} mm")
        fab = rep.get("fabrication", {})
        if fab:
            print(f"[{key}] fabrication: " + (f"{len(fab['files'])} files in {key}/gerbers/" if "files" in fab
                                               else fab["reason"]))
        for n in rep["zone_notes"]:
            print(f"[{key}]   {n}")
        reports[key] = rep
    rfile.write_text(json.dumps(reports, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
