#!/usr/bin/env python3
"""Stage 3 of scripts/build_pcb.py: Specctra DSN export and SES import for Freerouting.

Runs in KiCad's own Python (needs ``pcbnew``) and has no project imports, like kicad_board.py.

    /usr/bin/python3 scripts/kicad_route.py export <board.kicad_pcb> <out.dsn>
        Writes the DSN and prints one JSON line: per net class its track width and the largest
        pad it has to enter (min side of each pad, mm) - the input of pcb_route.pour_only_classes.
    /usr/bin/python3 scripts/kicad_route.py import <board.kicad_pcb> <in.ses>
        Replaces the board's tracks with the session's wires and vias, refills the zones, saves
        the board and prints one JSON line: tracks, vias, track length, unrouted connections.

The board's net classes come from its .kicad_pro (written by kicad_board.py from the M9 values);
nothing here changes a width or a clearance.
"""

import json
import os
import sys

import pcbnew

import pcb_route  # same folder (scripts/): standard library only


def _netclass_pads(board):
    """{class: {"track_mm", "clearance_mm", "nets": [...], "max_pad_min_side_mm"}}."""
    ns = board.GetDesignSettings().m_NetSettings
    out = {}
    for name, net in board.GetNetsByName().items():
        n = str(name)
        if not n:
            continue
        nc = ns.GetEffectiveNetClass(n)
        c = out.setdefault(nc.GetName(), {"track_mm": pcbnew.ToMM(nc.GetTrackWidth()),
                                          "clearance_mm": pcbnew.ToMM(nc.GetClearance()),
                                          "nets": [], "max_pad_min_side_mm": 0.0})
        c["nets"].append(n)
    for fp in board.GetFootprints():
        for pad in fp.Pads():
            n = pad.GetNetname()
            if not n:
                continue
            nc = ns.GetEffectiveNetClass(n).GetName()
            s = pad.GetSize(pcbnew.F_Cu) if hasattr(pad, "GetSize") else pad.GetSize()
            side = pcbnew.ToMM(min(s.x, s.y))
            if nc in out:
                out[nc]["max_pad_min_side_mm"] = max(out[nc]["max_pad_min_side_mm"], side)
    for c in out.values():
        c["nets"].sort()
    return out


def export(pcb_path, dsn_path):
    board = pcbnew.LoadBoard(pcb_path)
    if not pcbnew.ExportSpecctraDSN(board, dsn_path):
        raise SystemExit(f"ExportSpecctraDSN failed for {pcb_path}")
    print(json.dumps({"dsn": dsn_path, "netclasses": _netclass_pads(board)}))


def _restore_via_drills(board, ses_text):
    """ImportSpecctraSES stores a via drill equal to the Default class drill as 'undefined', which
    then resolves through the via's net class: a 0.6/0.3 mm Default via on a 0.8/0.4 mm class net
    comes back as 0.6/0.4 mm (0.1 mm annular ring). Put back the drill the padstack name gives."""
    drills = pcb_route.via_drills(ses_text)
    changed = {}
    for t in board.GetTracks():
        if t.GetClass() != "PCB_VIA":
            continue
        dia = int(t.GetWidth(pcbnew.F_Cu))
        want, have = drills.get(dia), int(t.GetDrillValue())
        if want and want != have and want < dia:
            t.SetDrill(want)
            k = f"{dia / 1e6:g}/{have / 1e6:g} -> {dia / 1e6:g}/{want / 1e6:g} mm"
            changed[k] = changed.get(k, 0) + 1
    return changed


def import_ses(pcb_path, ses_path):
    board = pcbnew.LoadBoard(pcb_path)
    if not pcbnew.ImportSpecctraSES(board, ses_path):
        raise SystemExit(f"ImportSpecctraSES failed for {ses_path}")
    with open(ses_path) as fh:
        drills_fixed = _restore_via_drills(board, fh.read())
    board.BuildConnectivity()
    # a DRC pass initialises the rule engine the zone filler needs (as in kicad_board.py)
    pcbnew.WriteDRCReport(board, pcb_path + ".drc_init.rpt", pcbnew.EDA_UNITS_MM, False)
    os.remove(pcb_path + ".drc_init.rpt")
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    board.BuildConnectivity()
    pcbnew.SaveBoard(pcb_path, board)
    tracks = [t for t in board.GetTracks() if t.GetClass() == "PCB_TRACK"]
    vias = [t for t in board.GetTracks() if t.GetClass() == "PCB_VIA"]
    print(json.dumps({"tracks": len(tracks), "vias": len(vias),
                      "track_length_mm": round(sum(pcbnew.ToMM(t.GetLength()) for t in tracks), 2),
                      "unrouted_connections": board.GetConnectivity().GetUnconnectedCount(False),
                      "via_drills_restored": drills_fixed}))


if __name__ == "__main__":
    cmd, a, b = sys.argv[1:4]
    {"export": export, "import": import_ses}[cmd](a, b)
