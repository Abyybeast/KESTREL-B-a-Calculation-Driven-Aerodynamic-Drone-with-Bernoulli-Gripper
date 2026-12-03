"""Minimum-jerk trajectories and a time-tagged mission schedule.

p(t) = p0 + (p1 - p0) (10 s^3 - 15 s^4 + 6 s^5),  s = t / T
Peak speed 1.875 d/T and peak acceleration 5.774 d/T^2 give the duration that keeps
the move inside the velocity limit and the acceleration implied by the tilt limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

A_PEAK = 10.0 / math.sqrt(3.0)  # 5.7735
V_PEAK = 1.875


def minjerk_duration(distance: float, v_max: float, a_max: float, t_min: float = 0.5) -> float:
    if distance <= 0:
        return t_min
    return max(t_min, V_PEAK * distance / v_max, math.sqrt(A_PEAK * distance / a_max))


@dataclass
class Segment:
    t0: float
    T: float
    p0: np.ndarray
    p1: np.ndarray
    yaw: float = 0.0
    gripper: bool = False
    label: str = ""
    land: bool = False

    @property
    def t1(self) -> float:
        return self.t0 + self.T

    def at(self, t: float):
        s = min(max((t - self.t0) / self.T, 0.0), 1.0)
        d = self.p1 - self.p0
        pos = self.p0 + d * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
        vel = d * (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / self.T
        acc = d * (60 * s - 180 * s ** 2 + 120 * s ** 3) / self.T ** 2
        return pos, vel, acc


@dataclass
class Schedule:
    segments: list = field(default_factory=list)
    v_max: float = 1.5
    a_max_xy: float = 2.0
    a_max_z: float = 1.0

    @property
    def t_end(self) -> float:
        return self.segments[-1].t1 if self.segments else 0.0

    def _last(self):
        return self.segments[-1]

    def start(self, p0, gripper=False, hold=0.5, label="start"):
        p0 = np.asarray(p0, dtype=float)
        self.segments.append(Segment(0.0, hold, p0, p0.copy(), gripper=gripper, label=label))
        return self

    def move(self, p1, gripper=None, label="move", v_max=None, a_max=None, land=False):
        last = self._last()
        p1 = np.asarray(p1, dtype=float)
        d = p1 - last.p1
        dxy, dz = math.hypot(d[0], d[1]), abs(d[2])
        vmax = v_max or self.v_max
        T = max(minjerk_duration(dxy, vmax, a_max or self.a_max_xy),
                minjerk_duration(dz, min(vmax, 1.0), a_max or self.a_max_z))
        g = last.gripper if gripper is None else gripper
        self.segments.append(Segment(last.t1, T, last.p1.copy(), p1, gripper=g, label=label, land=land))
        return self

    def hold(self, T, gripper=None, label="hold", land=False):
        last = self._last()
        g = last.gripper if gripper is None else gripper
        self.segments.append(Segment(last.t1, T, last.p1.copy(), last.p1.copy(), gripper=g, label=label, land=land))
        return self

    def at(self, t: float) -> dict:
        seg = self.segments[-1]
        for s in self.segments:
            if t < s.t1:
                seg = s
                break
        p, v, a = seg.at(t)
        return {"p": p, "v_ff": v, "a_ff": a, "yaw": seg.yaw, "gripper": seg.gripper, "label": seg.label,
                "land": seg.land}

    def events(self) -> list[tuple[float, str]]:
        out, g = [], self.segments[0].gripper
        for s in self.segments:
            if s.gripper != g:
                out.append((s.t0, "gripper on" if s.gripper else "gripper off"))
                g = s.gripper
        return out
