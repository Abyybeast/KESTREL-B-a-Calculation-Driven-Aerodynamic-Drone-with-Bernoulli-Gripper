#!/usr/bin/env python3
"""Stage 3 of scripts/build_pcb.py: Specctra DSN export and SES import for Freerouting.

Runs in KiCad's own Python (needs ``pcbnew``) and has no project imports, like kicad_board.py.

    /usr/bin/python3 scripts/kicad_route.py export <board.kicad_pcb> <out.dsn> [<keep>]
        Writes the DSN and prints one JSON line: per net class its track width and the largest
        pad it has to enter (min side of each pad, mm) - the input of pcb_route.pour_only_classes.
        The layer-change links of the pour-only nets (kicad_board.py) are left out of the DSN, so
        the router has the whole board for the signal nets, except those of the pads in <keep>
        (comma-separated REF.PAD), which go in as fixed copper.  So are the outer-layer pours of a
        net that also has an inner-layer plane (the FC ground): the router then fans each of its
        pads out to that plane, as it does for a net poured on an inner layer only (+3V3).
    /usr/bin/python3 scripts/kicad_route.py import <board.kicad_pcb> <in.ses> [<layout.json> [<keep>]]
        Takes the same links away (all but <keep>), replaces the board's unlocked tracks with the
        session's wires and vias, refills the zones, places the other links again from the layout
        spec in the copper the routing left free (add_pour_links), stitches pour islands to their
        net's main copper (stitch_islands), saves the board and prints one JSON line: tracks, vias,
        track length, pour links (with the pads whose link no longer fits), stitching vias,
        unrouted connections.
    /usr/bin/python3 scripts/kicad_route.py export-repair <board.kicad_pcb> <out.dsn>
    /usr/bin/python3 scripts/kicad_route.py import-repair <board.kicad_pcb> <in.ses>
        Repair job on a routed board whose fills left connections open: every zone goes to the
        router as its filled islands (_zones_as_fills), so the router sees the copper KiCad does and
        routes only what is missing; the import keeps every link, refills and stitches again.

Also imported by kicad_board.py for the layer-change vias of the pour-only nets (add_pour_links):
the via-site checks (Copper) read every clearance from the board's own rules.

The board's net classes come from its .kicad_pro (written by kicad_board.py from the M9 values);
nothing here changes a width or a clearance.
"""

import json
import os
import sys
from collections import deque

import pcbnew

try:  # a wx assert (date stamp of WriteDRCReport, Windows) opens a dialog that hangs or traps a headless run
    import wx

    wx.DisableAsserts()
except Exception:  # pragma: no cover - KiCad without wxPython
    pass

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


def _strip_pour_only(board, netclasses, keep=()):
    """Remove the tracks and vias of the pour-only nets (pcb_route.pour_only_classes of
    ``netclasses``, the _netclass_pads report) from the board in memory, except the links of the pads
    in ``keep`` ("REF.PAD"): a stub that starts at such a pad's centre and the via at its end.  Before
    routing the only copper these nets have besides pads and zones is the layer-change links
    kicad_board.py placed, so this takes exactly those away.  Returns (removed, vias kept)."""
    nets = {board.FindNet(n).GetNetCode() for c in pcb_route.pour_only_classes(netclasses)
            for n in netclasses[c]["nets"]}
    centres = {(pad.GetNetCode(), pad.GetPosition().x, pad.GetPosition().y)
               for fp in board.GetFootprints() for pad in fp.Pads()
               if f"{fp.GetReference()}.{pad.GetNumber()}" in set(keep) and pad.GetNetCode() in nets}
    items = [t for t in board.GetTracks() if t.GetNetCode() in nets]
    stubs = {id(t) for t in items if t.GetClass() == "PCB_TRACK"
             and (t.GetNetCode(), t.GetStart().x, t.GetStart().y) in centres}
    ends = {(t.GetNetCode(), t.GetEnd().x, t.GetEnd().y) for t in items if id(t) in stubs}
    vias = {id(t) for t in items if t.GetClass() == "PCB_VIA"
            and (t.GetNetCode(), t.GetPosition().x, t.GetPosition().y) in ends}
    gone = [t for t in items if id(t) not in stubs | vias]
    for t in gone:
        # Delete, not Remove: Remove hands the item to its Python wrapper, and collecting that wrapper
        # later leaves pcbnew returning untyped objects (GetTracks, GetDesignSettings) in KiCad 9
        board.Delete(t)
    board.BuildConnectivity()       # ratsnest without the removed items
    return len(gone), len(vias)


def _keep(arg):
    return [k for k in (arg or "").split(",") if k]


def _outer_pours_out(board):
    """Delete, in memory, the outer-layer zones of every net that also has a zone on an inner layer;
    returns {net: [layers]}.  In the DSN every zone is a plane the router counts as solid copper: a
    pad inside its net's outer pour looks connected, so the router never takes it to the inner plane
    and routes other nets across the pour, which, filled around those routes, leaves the pad on an
    island of its own (seven ground pads of the FC in the first routed build).  Without the outer
    pours each pad gets its own connection to the inner plane, like the pads of a net poured on an
    inner layer only; the outer pours stay in the .kicad_pcb and are refilled after the import."""
    zones = [z for z in board.Zones() if not z.GetIsRuleArea()]
    inner = {z.GetNetCode() for z in zones
             if any(not pcbnew.IsExternalCopperLayer(ly) for ly in z.GetLayerSet().CuStack())}
    gone = [z for z in zones if z.GetNetCode() in inner
            and all(pcbnew.IsExternalCopperLayer(ly) for ly in z.GetLayerSet().CuStack())]
    out = {}
    for z in gone:
        out.setdefault(z.GetNetname(), []).extend(board.GetLayerName(ly) for ly in z.GetLayerSet().CuStack())
        board.Delete(z)             # Delete, not Remove: see _strip_pour_only
    board.BuildConnectivity()
    return {k: sorted(v) for k, v in out.items()}


def _zones_as_fills(board):
    """Replace every zone, in memory, by one zone per filled island (outline: the island's outer
    contour; same net, layer and priority); returns how many.  The router takes a zone for solid
    copper over its whole outline, so routes across a plane that split its fill look connected to
    it; given the islands, it sees the connections the fill has left open and routes those."""
    zones = [z for z in board.Zones() if not z.GetIsRuleArea()]
    n = 0
    for z in zones:
        for ly in z.GetLayerSet().CuStack():
            fill = z.GetFilledPolysList(ly)
            for i in range(fill.OutlineCount()):
                c = fill.COutline(i)
                nz = pcbnew.ZONE(board)
                nz.SetLayer(ly)
                nz.SetNetCode(z.GetNetCode())
                nz.SetAssignedPriority(z.GetAssignedPriority())
                ol = nz.Outline()
                ol.NewOutline()
                for k in range(c.PointCount()):
                    q = c.CPoint(k)
                    ol.Append(q.x, q.y)
                board.Add(nz)
                n += 1
        board.Delete(z)             # Delete, not Remove: see _strip_pour_only
    board.BuildConnectivity()
    return n


def export_repair(pcb_path, dsn_path):
    board = pcbnew.LoadBoard(pcb_path)
    classes = _netclass_pads(board)
    n = _zones_as_fills(board)
    if not pcbnew.ExportSpecctraDSN(board, dsn_path):
        raise SystemExit(f"ExportSpecctraDSN failed for {pcb_path}")
    print(json.dumps({"dsn": dsn_path, "netclasses": classes, "fill_islands": n}))


def import_repair(pcb_path, ses_path):
    board = pcbnew.LoadBoard(pcb_path)
    if not pcbnew.ImportSpecctraSES(board, ses_path):
        raise SystemExit(f"ImportSpecctraSES failed for {ses_path}")
    with open(ses_path) as fh:
        drills_fixed = _restore_via_drills(board, fh.read())
    refill(board, pcb_path)
    before = board.GetConnectivity().GetUnconnectedCount(False)
    stitch = stitch_islands(board, pcb_path, pcbnew.ToMM(board.GetDesignSettings().m_TrackMinWidth),
                            _reach(board, {}))
    pcbnew.SaveBoard(pcb_path, board)
    print(json.dumps({**_summary(board), "unrouted_before_stitching": before, "stitching": stitch,
                      "unrouted_connections": board.GetConnectivity().GetUnconnectedCount(False),
                      "via_drills_restored": drills_fixed}))


def _reach(board, spec):
    """Fan-out reach: the pour-only links' reach from the layout spec, else a quarter of the board
    side as there (kicad_build.layout_spec)."""
    bb = board.GetBoardEdgesBoundingBox()
    return spec.get("link_via", {}).get("reach", pcbnew.ToMM(max(bb.GetWidth(), bb.GetHeight())) / 4)


def _summary(board):
    tracks = [t for t in board.GetTracks() if t.GetClass() == "PCB_TRACK"]
    vias = [t for t in board.GetTracks() if t.GetClass() == "PCB_VIA"]
    return {"tracks": len(tracks), "vias": len(vias),
            "track_length_mm": round(sum(pcbnew.ToMM(t.GetLength()) for t in tracks), 2)}


def export(pcb_path, dsn_path, keep=""):
    board = pcbnew.LoadBoard(pcb_path)
    # the pour-only links are placed again after the import, in the space the signal routes leave:
    # as fixed items in the DSN they would take corridors the router needs (a link via of the TVS
    # ground on the PDB closed the one F.Cu path of the buck switch node).  Only the links of the
    # pads in ``keep`` (boxed in by the routes of an earlier attempt, build_pcb.route) stay.
    classes = _netclass_pads(board)
    stripped, kept = _strip_pour_only(board, classes, _keep(keep))
    pours_out = _outer_pours_out(board)
    if not pcbnew.ExportSpecctraDSN(board, dsn_path):
        raise SystemExit(f"ExportSpecctraDSN failed for {pcb_path}")
    print(json.dumps({"dsn": dsn_path, "netclasses": classes, "pour_only_items_left_out": stripped,
                      "pour_only_vias_kept": kept, "outer_pours_left_out": pours_out}))


# ------------------------------------------------------------------------------ via sites
class Copper:
    """Copper and holes of a board, bucketed, for checking a via site or a track against KiCad's own
    rules: netclass clearance between nets, the board's hole clearance, hole-to-hole distance and
    copper-to-edge clearance (all read from the board, nothing set here)."""

    def __init__(self, board):
        self.board = board
        ds = board.GetDesignSettings()
        self.ns = ds.m_NetSettings
        self.min_clr = ds.m_MinClearance
        self.hole_clr = ds.m_HoleClearance
        self.h2h = ds.m_HoleToHoleMin
        self.edge_clr = ds.m_CopperEdgeClearance
        self.layers = list(board.GetEnabledLayers().CuStack())
        bb = board.GetBoardEdgesBoundingBox()
        self.box = (bb.GetX(), bb.GetY(), bb.GetRight(), bb.GetBottom())
        self.cell = max(1, bb.GetWidth() // 16)           # search buckets only, not a design value
        self.cells, self._clr = {}, {}
        self.max_clr = self.min_clr
        for pad in board.GetPads():
            self.add(pad)
        for t in board.GetTracks():
            self.add(t)

    def clearance(self, netcode):
        if netcode not in self._clr:
            name = self.board.FindNet(netcode).GetNetname() if netcode else ""
            nc = self.ns.GetEffectiveNetClass(name) if name else self.ns.GetDefaultNetclass()
            self._clr[netcode] = max(nc.GetClearance(), self.min_clr)
            self.max_clr = max(self.max_clr, self._clr[netcode])
        return self._clr[netcode]

    def _put(self, entry, bbox):
        x0, y0, x1, y1 = bbox
        for i in range(x0 // self.cell, x1 // self.cell + 1):
            for j in range(y0 // self.cell, y1 // self.cell + 1):
                self.cells.setdefault((i, j), []).append(entry)

    def add(self, item):
        cls = item.GetClass()
        if cls == "PAD":
            layers = [ly for ly in self.layers if item.IsOnLayer(ly) and item.FlashLayer(ly)]
            hole = item.GetEffectiveHoleShape() if item.HasHole() else None
            plated = item.GetAttribute() != pcbnew.PAD_ATTRIB_NPTH
        elif cls == "PCB_VIA":
            layers = [ly for ly in self.layers if item.FlashLayer(ly)]
            hole, plated = item.GetEffectiveHoleShape(), True
        elif cls in ("PCB_TRACK", "PCB_ARC"):
            layers, hole, plated = [item.GetLayer()], None, True
        else:
            return
        net = item.GetNetCode()
        self.clearance(net)
        bb = item.GetBoundingBox()
        box = (bb.GetX(), bb.GetY(), bb.GetRight(), bb.GetBottom())
        for ly in layers:
            self._put(("pad" if cls == "PAD" else "track", net, ly, item.GetEffectiveShape(ly)), box)
        if hole is not None:
            self._put(("hole", net, plated, hole), box)

    def near(self, x0, y0, x1, y1):
        seen = set()
        for i in range(x0 // self.cell, x1 // self.cell + 1):
            for j in range(y0 // self.cell, y1 // self.cell + 1):
                for e in self.cells.get((i, j), ()):
                    if id(e) not in seen:
                        seen.add(id(e))
                        yield e

    def inside(self, x, y, margin):
        x0, y0, x1, y1 = self.box
        return x0 + margin <= x <= x1 - margin and y0 + margin <= y <= y1 - margin

    def via_ok(self, pos, d, drill, net):
        """A through via of diameter ``d`` at ``pos`` keeps every rule: other-net copper on every layer
        at the pair's netclass clearance, foreign and unplated holes at the hole clearance, every hole
        at the hole-to-hole distance, the board edge at the copper-edge clearance; and it touches no pad
        (no via in or against a pad, so no solder wicking: one fab clearance even to its own net)."""
        r = d // 2
        if not self.inside(pos.x, pos.y, r + self.edge_clr):
            return False
        copper, bore = pcbnew.SHAPE_CIRCLE(pos, r), pcbnew.SHAPE_CIRCLE(pos, drill // 2)
        mine = self.clearance(net)
        reach = r + max(self.max_clr, self.hole_clr, self.h2h)
        for e in self.near(pos.x - reach, pos.y - reach, pos.x + reach, pos.y + reach):
            kind, enet, extra, shape = e
            if kind == "hole":
                if shape.Collide(bore, self.h2h):
                    return False
                if (not extra or enet != net) and shape.Collide(copper, self.hole_clr):
                    return False
            elif enet == net:
                if kind == "pad" and shape.Collide(copper, self.min_clr):
                    return False
            elif shape.Collide(copper, max(mine, self._clr[enet])):
                return False
        return True

    def track_ok(self, a, b, width, layer, net):
        """A track a-b on ``layer`` keeps the netclass clearance to other-net copper on that layer, the
        hole clearance to foreign and unplated holes and the copper-edge clearance."""
        if not (self.inside(a.x, a.y, width // 2 + self.edge_clr) and self.inside(b.x, b.y, width // 2 + self.edge_clr)):
            return False
        seg = pcbnew.SHAPE_SEGMENT(a, b, width)
        mine = self.clearance(net)
        reach = width // 2 + max(self.max_clr, self.hole_clr)
        for e in self.near(min(a.x, b.x) - reach, min(a.y, b.y) - reach, max(a.x, b.x) + reach, max(a.y, b.y) + reach):
            kind, enet, extra, shape = e
            if kind == "hole":
                if (not extra or enet != net) and shape.Collide(seg, self.hole_clr):
                    return False
            elif extra == layer and enet != net and shape.Collide(seg, max(mine, self._clr[enet])):
                return False
        return True

    def add_via(self, pos, d, drill, net, locked):
        v = pcbnew.PCB_VIA(self.board)
        v.SetPosition(pos)
        v.SetWidth(d)
        v.SetDrill(drill)
        v.SetNet(self.board.FindNet(net))
        v.SetLocked(locked)
        self.board.Add(v)
        self.add(v)
        return v

    def add_track(self, a, b, width, layer, net, locked):
        t = pcbnew.PCB_TRACK(self.board)
        t.SetStart(a)
        t.SetEnd(b)
        t.SetWidth(width)
        t.SetLayer(layer)
        t.SetNet(self.board.FindNet(net))
        t.SetLocked(locked)
        self.board.Add(t)
        self.add(t)
        return t


def _fills(board):
    """{(netcode, layer): [filled polygon sets of that net's zones on that layer]}."""
    out = {}
    for z in board.Zones():
        if z.GetIsRuleArea():
            continue
        for ly in z.GetLayerSet().CuStack():
            out.setdefault((z.GetNetCode(), ly), []).append(z.GetFilledPolysList(ly))
    return out


def refill(board, path):
    """Zone fill as in kicad_board.py: a DRC pass first initialises the rule engine the filler needs."""
    board.BuildConnectivity()
    pcbnew.WriteDRCReport(board, path + ".drc_init.rpt", pcbnew.EDA_UNITS_MM, False)
    os.remove(path + ".drc_init.rpt")
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    board.BuildConnectivity()


def add_pour_links(board, links, via_d_mm, via_drill_mm, reach_mm, step_mm):
    """Layer-change vias of the pour-only nets (spec "pour_links", sized in kestrel/m9_electronics).

    Each link is a pad whose net has no pour on the pad's layer: it gets ``vias`` vias that land in
    the net's pour on layer ``to``, each with a stub of width ``stub_w`` from the pad centre, at the
    nearest lattice sites (pcb_route.site_offsets) that keep every board rule (Copper.via_ok /
    track_ok).  Vias and stubs are locked (fixed items for any later edit or router).  Called by
    kicad_board.py on the placed board and again by import_ses on the routed one.  Needs filled
    zones; returns {"placed": n, "missing": [reason per pad], "missing_pads": ["REF.PAD", ...]}.
    """
    cu, fills = Copper(board), _fills(board)
    d, drill = pcbnew.FromMM(via_d_mm), pcbnew.FromMM(via_drill_mm)
    offsets = [(pcbnew.FromMM(x), pcbnew.FromMM(y)) for x, y in pcb_route.site_offsets(reach_mm, step_mm)]
    placed, missing, missing_pads = 0, [], []
    for lk in sorted(links, key=lambda k: (-k["current"], k["ref"], k["pad"])):
        layer, to = board.GetLayerID(lk["layer"]), board.GetLayerID(lk["to"])
        fp = board.FindFootprintByReference(lk["ref"])
        pad = next((p for p in fp.Pads() if p.GetNumber() == lk["pad"] and p.IsOnLayer(layer)), None) if fp else None
        if pad is None:
            missing.append(f"{lk['ref']}.{lk['pad']}: pad not found on {lk['layer']}")
            missing_pads.append(f"{lk['ref']}.{lk['pad']}")
            continue
        net, c, w = pad.GetNetCode(), pad.GetPosition(), pcbnew.FromMM(lk["stub_w"])
        pour = fills.get((net, to), [])
        got = []
        for dx, dy in offsets:
            pos = pcbnew.VECTOR2I(c.x + dx, c.y + dy)
            # vias of one pad one fab clearance apart (pad edge to pad edge)
            if any((pos.x - q.x) ** 2 + (pos.y - q.y) ** 2 < (d + cu.min_clr) ** 2 for q in got):
                continue
            if not any(f.Contains(pos) for f in pour):
                continue
            if not cu.via_ok(pos, d, drill, net) or not cu.track_ok(c, pos, w, layer, net):
                continue
            cu.add_track(c, pos, w, layer, net, True)
            cu.add_via(pos, d, drill, net, True)
            got.append(pos)
            if len(got) == lk["vias"]:
                break
        placed += len(got)
        if len(got) < lk["vias"]:
            missing.append(f"{lk['ref']}.{lk['pad']} ({pad.GetNetname()}): {len(got)} of {lk['vias']} vias to "
                           f"{lk['to']} fit within {reach_mm:g} mm")
            missing_pads.append(f"{lk['ref']}.{lk['pad']}")
    return {"placed": placed, "missing": missing, "missing_pads": missing_pads}


# ------------------------------------------------------------------------------ pour islands
def _components(board, net, layers):
    """Connected groups of a net's copper: pads, tracks, vias and every zone-fill island, joined where
    their shapes touch on a shared layer.  Returns a list of {"pads": n, "islands": [(layer, poly)]}."""
    items = []          # (owner, layer, shape, bbox, island-or-None)
    owners = []
    for pad in board.GetPads():
        if pad.GetNetCode() == net:
            owners.append(("pad", pad))
            for ly in layers:
                if pad.IsOnLayer(ly) and pad.FlashLayer(ly):
                    items.append((len(owners) - 1, ly, pad.GetEffectiveShape(ly), pad.GetBoundingBox(), None))
    for t in board.GetTracks():
        if t.GetNetCode() != net:
            continue
        owners.append(("track", t))
        lys = [ly for ly in layers if t.FlashLayer(ly)] if t.GetClass() == "PCB_VIA" else [t.GetLayer()]
        for ly in lys:
            items.append((len(owners) - 1, ly, t.GetEffectiveShape(ly), t.GetBoundingBox(), None))
    for z in board.Zones():
        if z.GetIsRuleArea() or z.GetNetCode() != net:
            continue
        for ly in z.GetLayerSet().CuStack():
            fill = z.GetFilledPolysList(ly)
            for i in range(fill.OutlineCount()):
                poly = pcbnew.SHAPE_POLY_SET(fill.COutline(i))
                for h in range(fill.HoleCount(i)):
                    poly.AddHole(fill.CHole(i, h))
                owners.append(("island", (ly, poly)))
                items.append((len(owners) - 1, ly, poly, poly.BBox(), poly))
    parent = list(range(len(owners)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    boxes = [(b.GetX(), b.GetY(), b.GetRight(), b.GetBottom()) for _, _, _, b, _ in items]
    for a in range(len(items)):
        oa, la, sa, _, pa = items[a]
        ax0, ay0, ax1, ay1 = boxes[a]
        for b in range(a + 1, len(items)):
            ob, lb, sb, _, pb = items[b]
            if la != lb or find(oa) == find(ob):
                continue
            bx0, by0, bx1, by1 = boxes[b]
            if bx0 > ax1 or bx1 < ax0 or by0 > ay1 or by1 < ay0:
                continue
            hit = pa.Collide(sb, 0) if pa is not None else (pb.Collide(sa, 0) if pb is not None else sa.Collide(sb, 0))
            if hit:
                parent[find(oa)] = find(ob)
    groups = {}
    for i, (kind, obj) in enumerate(owners):
        g = groups.setdefault(find(i), {"pads": 0, "pad_objs": [], "via_objs": [], "islands": [], "items": 0})
        g["items"] += 1
        if kind == "pad":
            g["pads"] += 1
            g["pad_objs"].append(obj)
        elif kind == "track" and obj.GetClass() == "PCB_VIA":
            g["via_objs"].append(obj)
        elif kind == "island":
            g["islands"].append(obj)
    return list(groups.values())


def stitch_islands(board, path, step_mm, reach_mm, rounds=4):
    """Join every fill island of a poured net (the FC ground on F.Cu, In1.Cu and B.Cu, its +3V3 plane on
    In2.Cu), and the pads and vias cut off with it, to the net's main copper (the group with the most
    pads) with a via of the net's class.  First choice, a via inside the island: sites from a
    lattice over it (pcb_route.grid_sites, nearest the island's centre first), taken where the via
    lands in the island and in main-group copper on another layer and keeps every board rule
    (Copper.via_ok).  An island too small or too crowded for that (a pad's own patch of pour fenced
    in by tracks), or a plane region the routes on its layer have cut off, gets a fan-out instead,
    as the pour-only links do: a via at the nearest lattice site around one of its pads or vias
    (pcb_route.site_offsets, within ``reach_mm``) that lands in main-group copper on another layer,
    with a stub of the net's class track width on an outer layer from that pad or via
    (Copper.via_ok / track_ok); the inner layers are left to their planes.  Where every straight
    stub is blocked, the stub may bend: the shortest path on a lattice of one track pitch (_path_fanout).  Zones are refilled after each round and the groups
    recomputed, until all are joined or a round adds nothing.  Returns per net the vias added (fan-outs
    among them) and the groups still apart."""
    layers = list(board.GetEnabledLayers().CuStack())
    poured = {}
    for z in board.Zones():
        if not z.GetIsRuleArea():
            poured.setdefault(z.GetNetCode(), set()).update(z.GetLayerSet().CuStack())
    ns = board.GetDesignSettings().m_NetSettings
    offsets = [(pcbnew.FromMM(x), pcbnew.FromMM(y)) for x, y in pcb_route.site_offsets(reach_mm, step_mm)]
    out = {}
    for net in sorted(poured):
        name = board.FindNet(net).GetNetname()
        nc = ns.GetEffectiveNetClass(name)
        d, drill, w = nc.GetViaDiameter(), nc.GetViaDrill(), nc.GetTrackWidth()
        added, fanouts, left = 0, 0, []
        for _ in range(rounds):
            groups = _components(board, net, layers)
            main = max(groups, key=lambda g: (g["pads"], g["items"]))
            left = [g for g in groups if g is not main and (g["pads"] or g["islands"])]
            if not left:
                break
            cu, n0 = Copper(board), added
            for g in left:
                how = _stitch_group(cu, g, main, net, d, drill, w, step_mm, offsets)
                added += how is not None
                fanouts += how == "fanout"
            refill(board, path)
            if added == n0:
                break
        else:
            groups = _components(board, net, layers)
            main = max(groups, key=lambda g: (g["pads"], g["items"]))
            left = [g for g in groups if g is not main and (g["pads"] or g["islands"])]
        out[name] = {"vias": added, "fanouts": fanouts, "groups_apart": len(left),
                     "via_mm": [round(pcbnew.ToMM(d), 3), round(pcbnew.ToMM(drill), 3)]}
    return out


def _stitch_group(cu, group, main, net, d, drill, w, step_mm, offsets):
    """One via that joins ``group`` to ``main``: "via" (inside an island), "fanout" (stub + via from
    one of its pads or vias) or None if neither fits."""
    step = pcbnew.FromMM(step_mm)
    mains = [(ly, p, p.BBox()) for ly, p in main["islands"]]

    def in_main(pos, not_layer):
        return any(ly != not_layer and bb.Contains(pos) and p.Contains(pos) for ly, p, bb in mains)
    for ly, poly in sorted(group["islands"], key=lambda i: -i[1].Area()):
        bb = poly.BBox()
        for x, y in pcb_route.grid_sites(bb.GetX(), bb.GetY(), bb.GetRight(), bb.GetBottom(), step):
            pos = pcbnew.VECTOR2I(int(round(x)), int(round(y)))
            if not poly.Contains(pos) or not in_main(pos, ly):
                continue
            if cu.via_ok(pos, d, drill, net):
                cu.add_via(pos, d, drill, net, False)
                return "via"
    starts = sorted(group["pad_objs"], key=lambda p: (p.GetParentFootprint().GetReference(), p.GetNumber()))
    starts += sorted(group["via_objs"], key=lambda v: (v.GetPosition().x, v.GetPosition().y))
    for item in starts:
        c = item.GetPosition()
        for ly in cu.layers:
            if not (pcbnew.IsExternalCopperLayer(ly) and item.IsOnLayer(ly) and item.FlashLayer(ly)):
                continue
            for dx, dy in offsets:
                pos = pcbnew.VECTOR2I(c.x + dx, c.y + dy)
                if in_main(pos, ly) and cu.via_ok(pos, d, drill, net) and cu.track_ok(c, pos, w, ly, net):
                    cu.add_track(c, pos, w, ly, net, False)
                    cu.add_via(pos, d, drill, net, False)
                    return "fanout"
    reach = max(max(abs(dx), abs(dy)) for dx, dy in offsets) if offsets else 0
    for item in starts:
        for ly in cu.layers:
            if pcbnew.IsExternalCopperLayer(ly) and item.IsOnLayer(ly) and item.FlashLayer(ly):
                if _path_fanout(cu, item.GetPosition(), ly, lambda q: in_main(q, ly), net, d, drill, w, reach):
                    return "fanout"
    return None


def _path_fanout(cu, c, ly, target, net, d, drill, w, reach):
    """Shortest path on layer ``ly`` from ``c`` to a via site where ``target`` holds: breadth-first over
    a square lattice anchored at ``c`` with a pitch of one track pitch (the net's class track width plus
    its clearance, so neighbouring lattice lines are as close as two tracks may run), 8 directions,
    within ``reach`` of ``c``; every segment keeps the board rules (Copper.track_ok) and the via too
    (Copper.via_ok).  Places the track (collinear steps merged) and the via; True if found."""
    pitch = w + cu.clearance(net)
    n = int(reach // pitch)
    pt = lambda k: pcbnew.VECTOR2I(c.x + k[0] * pitch, c.y + k[1] * pitch)  # noqa: E731
    prev, queue = {(0, 0): None}, deque([(0, 0)])
    while queue:
        node = queue.popleft()
        for di, dj in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)):
            nb = (node[0] + di, node[1] + dj)
            if nb in prev or max(abs(nb[0]), abs(nb[1])) > n or not cu.track_ok(pt(node), pt(nb), w, ly, net):
                continue
            prev[nb] = node
            pos = pt(nb)
            if target(pos) and cu.via_ok(pos, d, drill, net):
                path = [nb]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                path.reverse()
                corners = [path[0]] + [path[k] for k in range(1, len(path) - 1)
                                       if (path[k][0] - path[k - 1][0], path[k][1] - path[k - 1][1])
                                       != (path[k + 1][0] - path[k][0], path[k + 1][1] - path[k][1])] + [path[-1]]
                for a, b in zip(corners, corners[1:]):
                    cu.add_track(pt(a), pt(b), w, ly, net, False)
                cu.add_via(pos, d, drill, net, False)
                return True
            queue.append(nb)
    return False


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


def import_ses(pcb_path, ses_path, spec_path=None, keep=""):
    board = pcbnew.LoadBoard(pcb_path)
    # the pre-routing pour-only links are locked, so the import would keep them under the new wires
    # (export left them out of the DSN): take them away first, as export did, and place them again
    # below; the links of the ``keep`` pads were in the DSN as fixed copper and stay
    keep = _keep(keep)
    _, kept = _strip_pour_only(board, _netclass_pads(board), keep)
    if not pcbnew.ImportSpecctraSES(board, ses_path):
        raise SystemExit(f"ImportSpecctraSES failed for {ses_path}")
    with open(ses_path) as fh:
        drills_fixed = _restore_via_drills(board, fh.read())
    refill(board, pcb_path)
    spec = json.load(open(spec_path)) if spec_path else {}
    links = {"placed": 0, "missing": [], "missing_pads": []}
    todo = [lk for lk in spec.get("pour_links", []) if f"{lk['ref']}.{lk['pad']}" not in keep]
    if todo:
        lv = spec["link_via"]
        links = add_pour_links(board, todo, lv["d"], lv["drill"], lv["reach"], lv["step"])
        refill(board, pcb_path)
    before = board.GetConnectivity().GetUnconnectedCount(False)
    # the router sees a pour as one plane; filled around its tracks a pour falls into islands, which
    # stitching vias join to the net's main copper on another layer (search lattice: the fab minimum
    # track width, the finest feature the board has)
    stitch = stitch_islands(board, pcb_path, pcbnew.ToMM(board.GetDesignSettings().m_TrackMinWidth),
                            _reach(board, spec))
    pcbnew.SaveBoard(pcb_path, board)
    print(json.dumps({**_summary(board),
                      "pour_links": {"pads": len(spec.get("pour_links", [])), "vias": links["placed"] + kept,
                                     "before_routing": keep, "missing": links["missing"],
                                     "missing_pads": links["missing_pads"]},
                      "unrouted_before_stitching": before, "stitching": stitch,
                      "unrouted_connections": board.GetConnectivity().GetUnconnectedCount(False),
                      "via_drills_restored": drills_fixed}))


if __name__ == "__main__":
    cmd, a, b, *rest = sys.argv[1:]
    {"export": export, "import": import_ses, "export-repair": export_repair,
     "import-repair": import_repair}[cmd](a, b, *rest)
