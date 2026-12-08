#!/usr/bin/env python3
"""Stage 2 of scripts/build_pcb.py: turn a layout spec (JSON) into a .kicad_pcb + .kicad_pro.

Runs in KiCad's own Python (needs ``pcbnew``); reads only the spec, so it has no project imports.
    /usr/bin/python3 scripts/kicad_board.py outputs/pcb/pdb/kestrel_pdb.layout.json outputs/pcb/pdb/kestrel_pdb.kicad_pcb
Prints one JSON line: footprints placed, worst pad-position error against the spec, zones filled,
layer-change vias of the pour-only nets placed (spec "pour_links", see kicad_route.add_pour_links).
"""

import json
import math
import os
import sys

import pcbnew

try:  # a wx assert (date stamp of WriteDRCReport, Windows) opens a dialog that hangs or traps a headless run
    import wx

    wx.DisableAsserts()
except Exception:  # pragma: no cover - KiCad without wxPython
    pass

import kicad_route  # same folder (scripts/): via-site checks against the board's own rules

FP_DIR = os.environ.get("KICAD9_FOOTPRINT_DIR", "/usr/share/kicad/footprints")
mm = pcbnew.FromMM


LAYERS = {"F.Cu": pcbnew.F_Cu, "B.Cu": pcbnew.B_Cu, "In1.Cu": pcbnew.In1_Cu, "In2.Cu": pcbnew.In2_Cu,
          "F.SilkS": pcbnew.F_SilkS, "B.SilkS": pcbnew.B_SilkS, "F.Fab": pcbnew.F_Fab}


def v2(x, y):
    return pcbnew.VECTOR2I(mm(x), mm(y))


def main(spec_path, pcb_path):
    spec = json.load(open(spec_path))
    board = pcbnew.NewBoard(pcb_path)
    board.SetCopperLayerCount(spec["layers"])
    tb = board.GetTitleBlock()
    tb.SetTitle(spec.get("title", ""))
    tb.SetRevision(spec.get("rev", ""))
    tb.SetCompany("KESTREL-B")
    if spec.get("author"):
        tb.SetComment(0, f"by {spec['author']}")
    ds = board.GetDesignSettings()
    r = spec["rules"]
    ds.SetBoardThickness(mm(spec["thickness_mm"]))
    ds.m_TrackMinWidth = mm(r["min_track"])
    ds.m_MinClearance = mm(r["min_clearance"])
    ds.m_MinThroughDrill = mm(r["via_drill"])
    ds.m_ViasMinSize = mm(r["via_pad"])
    ds.m_CopperEdgeClearance = mm(r["copper_edge"])

    ns = ds.m_NetSettings
    for c in spec["netclasses"]:
        nc = ns.GetDefaultNetclass() if c["name"] == "Default" else pcbnew.NETCLASS(c["name"])
        nc.SetTrackWidth(mm(c["track"]))
        nc.SetClearance(mm(c["clearance"]))
        nc.SetViaDiameter(mm(c["via_d"]))
        nc.SetViaDrill(mm(c["via_drill"]))
        if c["name"] != "Default":
            ns.SetNetclass(c["name"], nc)
        for pat in c["patterns"]:
            ns.SetNetclassPatternAssignment(pat, c["name"])

    for name in spec["nets"]:
        board.Add(pcbnew.NETINFO_ITEM(board, name))

    # outline
    x0, y0 = spec["origin_mm"]
    h = spec["side_mm"] / 2
    edge = pcbnew.PCB_SHAPE(board)
    edge.SetShape(pcbnew.SHAPE_T_RECT)
    edge.SetStart(v2(x0 - h, y0 - h))
    edge.SetEnd(v2(x0 + h, y0 + h))
    edge.SetLayer(pcbnew.Edge_Cuts)
    edge.SetWidth(mm(0.05))
    board.Add(edge)

    worst = 0.0
    for f in spec["footprints"]:
        fp = pcbnew.FootprintLoad(os.path.join(FP_DIR, f["lib"] + ".pretty"), f["name"])
        if fp is None:
            raise SystemExit(f"footprint {f['lib']}:{f['name']} not found")
        fp.SetFPID(pcbnew.LIB_ID(f["lib"], f["name"]))
        fp.SetReference(f["ref"])
        fp.SetValue(f["value"])
        fp.SetPath(pcbnew.KIID_PATH(f["path"]))
        board.Add(fp)
        fp.SetPosition(v2(f["x"], f["y"]))
        if f["side"] == "B":
            fp.Flip(fp.GetPosition(), pcbnew.FLIP_DIRECTION_LEFT_RIGHT)
        fp.SetOrientationDegrees(f["rot"])
        for pad in fp.Pads():
            net = f["pads"].get(pad.GetNumber())
            if net:
                pad.SetNet(board.FindNet(net))
            e = f["expect"].get(pad.GetNumber())
            if e:
                pos = pad.GetPosition()
                worst = max(worst, min(math.hypot(pcbnew.ToMM(pos.x) - x, pcbnew.ToMM(pos.y) - y) for x, y in e))
        if f["label_value"]:
            # wire pads and connectors: the function (BAT+, M1-, POWER...) on the silkscreen
            fp.Reference().SetVisible(False)
            val = fp.Value()
            val.SetLayer(pcbnew.B_SilkS if f["side"] == "B" else pcbnew.F_SilkS)
            val.SetVisible(True)
            val.SetTextSize(v2(0.8, 0.8))
            val.SetTextThickness(mm(0.12))
            val.SetPosition(fp.GetPosition())
        else:
            # dense boards: reference designators on the fabrication layer, not the silkscreen
            ref = fp.Reference()
            ref.SetLayer(pcbnew.B_Fab if f["side"] == "B" else pcbnew.F_Fab)
            ref.SetTextSize(v2(0.5, 0.5))
            ref.SetTextThickness(mm(0.08))

    for t in spec["texts"]:
        txt = pcbnew.PCB_TEXT(board)
        txt.SetText(t["text"])
        txt.SetLayer(LAYERS[t["layer"]])
        txt.SetPosition(v2(t["x"], t["y"]))
        txt.SetTextSize(v2(t["size"], t["size"]))
        txt.SetTextThickness(mm(t["size"] * 0.15))
        board.Add(txt)

    for z in spec["zones"]:
        zone = pcbnew.ZONE(board)
        zone.SetLayer(LAYERS[z["layer"]])
        zone.SetNetCode(board.FindNet(z["net"]).GetNetCode())
        zone.SetAssignedPriority(z["priority"])
        zone.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL)      # power pads: no thermal-spoke bottleneck
        zone.SetMinThickness(mm(0.2))
        zone.SetLocalClearance(mm(max(0.2, r["min_clearance"])))
        ol = zone.Outline()
        ol.NewOutline()
        for x, y in z["polygon"]:
            ol.Append(mm(x), mm(y))
        board.Add(zone)

    board.BuildConnectivity()
    # a DRC pass initialises the board's rule engine, which the zone filler needs for the hole
    # and netclass clearances
    pcbnew.WriteDRCReport(board, pcb_path + ".drc_init.rpt", pcbnew.EDA_UNITS_MM, False)
    os.remove(pcb_path + ".drc_init.rpt")
    filler = pcbnew.ZONE_FILLER(board)
    filler.Fill(board.Zones())
    board.BuildConnectivity()
    # pour-only nets (never routed): vias from each pad that sits on a layer without its net's pour to
    # that pour on another layer, then the pours again around them
    links = {"placed": 0, "missing": []}
    if spec.get("pour_links"):
        lv = spec["link_via"]
        links = kicad_route.add_pour_links(board, spec["pour_links"], lv["d"], lv["drill"], lv["reach"], lv["step"])
        kicad_route.refill(board, pcb_path)
    pcbnew.SaveBoard(pcb_path, board)
    unrouted = board.GetConnectivity().GetUnconnectedCount(False)
    print(json.dumps({"footprints": len(spec["footprints"]), "pad_position_error_mm": round(worst, 4),
                      "zones": len(spec["zones"]), "unrouted_connections": unrouted,
                      "pour_links": {"pads": len(spec.get("pour_links", [])), "vias": links["placed"],
                                     "missing": links["missing"]},
                      "copper_layers": board.GetCopperLayerCount()}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
