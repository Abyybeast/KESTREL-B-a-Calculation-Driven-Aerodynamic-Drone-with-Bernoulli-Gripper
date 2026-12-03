"""Freerouting stage of scripts/build_pcb.py: pure-Python helpers (no pcbnew, no project imports).

Used by build_pcb.py (project Python) and kicad_route.py (KiCad's Python), so only the standard
library is imported here.

Routing rules come from the board itself: the DSN carries the M9 net classes (track width,
clearance, via) and the board's .kicad_pro carries the KiCad design rules Freerouting 2.6 reads
(hole clearance, copper-to-edge, minimum track). Nothing here narrows a width to make a net fit.
A net class whose track is wider than every pad it has to enter cannot be routed as a track at all
(the PDB battery trunk, 27 mm wide on a 36 mm board): it is carried by its copper pour, left out
of the routing job with Freerouting's ignore_net_classes, and reported.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import zipfile
from pathlib import Path

# jar location: FREEROUTING_JAR, else the first of these that exists (outside the repository)
JAR_CANDIDATES = (Path.home() / ".cache" / "kestrel" / "freerouting" / "freerouting.jar",
                  Path.home() / ".kicad-mcp" / "freerouting.jar")

_VIA_PADSTACK_RE = re.compile(r'\(padstack\s+"?Via\[[^\]]*\]_(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)_um"?')


def find_jar() -> Path | None:
    env = os.environ.get("FREEROUTING_JAR")
    if env:
        return Path(env) if Path(env).is_file() else None
    return next((p for p in JAR_CANDIDATES if p.is_file()), None)


def jar_info(jar: Path) -> dict:
    """Version (from the jar manifest) and sha256 of a Freerouting jar."""
    version = None
    with zipfile.ZipFile(jar) as z:
        for line in z.read("META-INF/MANIFEST.MF").decode(errors="replace").splitlines():
            if line.startswith("Implementation-Version:"):
                version = line.split(":", 1)[1].strip()
    h = hashlib.sha256(jar.read_bytes()).hexdigest()
    return {"jar": str(jar), "version": version, "sha256": h}


def pour_only_classes(netclasses: dict) -> dict[str, str]:
    """Net classes that cannot be routed as tracks: {class: reason}.

    ``netclasses`` is kicad_route.py's export report: per class the track width and the largest
    pad of the class (its smaller side, mm). A track wider than every pad it must enter cannot
    connect any of them within the class width; such a class is a copper pour by design.
    """
    out = {}
    for name, c in netclasses.items():
        pad = c.get("max_pad_min_side_mm", 0.0)
        if pad > 0 and c["track_mm"] > pad:
            out[name] = (f"track {c['track_mm']:.3f} mm is wider than its largest pad ({pad:.3f} mm): "
                         f"carried by the copper pour, not routed")
    return out


def site_offsets(reach: float, step: float) -> list[tuple[float, float]]:
    """Candidate via sites around a pad: offsets (dx, dy) on a square lattice of pitch ``step`` within
    ``reach`` of the pad centre (the centre itself excluded), nearest first, then counter-clockwise
    from +x (KiCad's y points down, so on screen that is clockwise)."""
    n = int(math.floor(reach / step + 1e-9))
    pts = []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            d = math.hypot(i, j) * step
            if (i or j) and d <= reach * (1 + 1e-12):
                pts.append((d, math.atan2(j, i) % (2 * math.pi), i * step, j * step))
    pts.sort()
    return [(dx, dy) for _, _, dx, dy in pts]


def grid_sites(x0: float, y0: float, x1: float, y1: float, step: float) -> list[tuple[float, float]]:
    """Stitching-via candidates in a box: the centres of the ``step`` cells that fit in it, nearest
    to the box centre first (ties: smaller y, then smaller x)."""
    nx, ny = int(math.floor((x1 - x0) / step + 1e-9)), int(math.floor((y1 - y0) / step + 1e-9))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    pts = [(x0 + (i + 0.5) * step, y0 + (j + 0.5) * step) for i in range(nx) for j in range(ny)]
    pts.sort(key=lambda p: (round(math.hypot(p[0] - cx, p[1] - cy), 9), p[1], p[0]))
    return pts


def via_drills(text: str) -> dict[int, int | None]:
    """Via diameter -> drill (both nm) from KiCad's via padstack names in a DSN or SES.

    KiCad names a via padstack "Via[0-1]_<diameter>:<drill>_um". A diameter that two padstacks
    give different drills maps to None (ambiguous).
    """
    out: dict[int, int | None] = {}
    for dia, drill in _VIA_PADSTACK_RE.findall(text or ""):
        d, h = round(float(dia) * 1000), round(float(drill) * 1000)
        out[d] = h if out.get(d, h) == h else None
    return out


def hms(seconds: int) -> str:
    s = max(0, int(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def freerouting_cmd(java: str, jar: Path, dsn: Path, ses: Path, rule_files=(), passes: int = 100,
                    threads: int = 1, ignore_classes=(), job_timeout_s: int | None = None,
                    optimize: bool = True) -> list[str]:
    """Headless Freerouting call. ``rule_files`` (.kicad_pro / .kicad_dru) follow the DSN in -de,
    Freerouting tells them apart by extension. One optimiser thread by default: the 2.x
    multi-threaded optimiser can leave clearance violations, and one thread repeats run to run.
    ``optimize=False`` skips the optimiser (a repair job that only adds the missing connections)."""
    cmd = [java, "-jar", str(jar), "-de", str(dsn), *map(str, rule_files), "-do", str(ses),
           "-mp", str(passes), "-mt", str(threads), "--gui.enabled=false",
           "--usage_and_diagnostic_data.disable_analytics=true"]
    if ignore_classes:
        cmd.append("--router.autorouter.ignore_net_classes=" + ",".join(sorted(ignore_classes)))
    if job_timeout_s:
        cmd.append(f"--router.job_timeout={hms(job_timeout_s)}")
    if not optimize:
        cmd.append("--router.optimizer.enabled=false")
    return cmd


_PASS_RE = re.compile(r"\((\d+) unrouted and (\d+) violations?\)")
_PRE_RE = re.compile(r"Board has (\d+) pre-existing clearance violation")


def log_summary(log: str) -> dict:
    """Last router/optimizer state Freerouting logged: unrouted connections and violations
    (total, and how many Freerouting already found between fixed pads before routing), whether
    the KiCad rule files were read, and the job end state. Freerouting's violations are its own
    check; KiCad's DRC after the import is the one the board is judged by."""
    log = log or ""
    m = _PASS_RE.findall(log)
    pre = _PRE_RE.findall(log)
    state = re.findall(r"finished with state: (\w+)", log)
    return {"unrouted": int(m[-1][0]) if m else None, "violations": int(m[-1][1]) if m else None,
            "preexisting_violations": int(pre[-1]) if pre else 0,
            "kicad_rules_used": sorted({os.path.basename(f) for f in
                                        re.findall(r"Using the KiCad [\w ]+?'([^']+)'", log)}),
            "state": state[-1] if state else None}
