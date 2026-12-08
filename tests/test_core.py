"""Core: units, requirement checks, design-state persistence, config validation, catalogs."""

import json
import math

import numpy as np
import pytest
from pydantic import ValidationError

from kestrel.core import units
from kestrel.core.io import CATALOG_FILES, load_catalog, load_materials, load_requirements, parse_curve
from kestrel.core.schema import Materials, Requirement
from kestrel.core.state import DesignState

from .conftest import CATALOG_MIN


def test_units():
    assert units.inch(13) == pytest.approx(0.3302)
    # Kv 1000 rpm/V = 1000 * 2 pi / 60 rad/s/V = 104.72; Kt = 1 / Kv_SI
    assert units.kv_to_si(1000) == pytest.approx(104.71976, rel=1e-6)
    assert units.kt_from_kv(1000) == pytest.approx(1 / 104.71976, rel=1e-6)
    assert units.rpm_to_rad_s(60) == pytest.approx(2 * math.pi)
    # ISA sea level: rho = 101325 / (287.05 * 288.15) = 1.2250
    assert units.air_density(101325.0, 288.15) == pytest.approx(1.2250, abs=2e-4)
    # Sutherland: 1.716e-5 (288.15/273.15)^1.5 (383.55/398.55) = 1.7894e-5
    assert units.air_viscosity(288.15) == pytest.approx(1.7894e-5, rel=1e-3)
    assert units.speed_of_sound(288.15) == pytest.approx(340.29, abs=0.05)


@pytest.mark.parametrize(
    "comp,target,ref,value,ok,margin",
    [
        ("<=", 2.0, None, 1.8, True, 0.1),
        ("<=", 2.0, None, 2.2, False, -0.1),
        (">=", 1500.0, None, 1800.0, True, 0.2),
        ("between", [0.40, 0.55], None, 0.50, True, (0.55 - 0.50) / 0.15),
        ("between", [0.40, 0.55], None, 0.60, False, (0.55 - 0.60) / 0.15),
        ("abs_le", 2.0, 10.0, 11.0, True, 0.5),
        ("abs_le", 2.0, 10.0, 7.0, False, -0.5),
    ],
)
def test_requirement_check(comp, target, ref, value, ok, margin):
    r = Requirement(text="t", quantity="q", comparator=comp, target=target, unit="-", verified_by="test", reference=ref)
    got_ok, got_margin = r.check(value)
    assert got_ok is ok
    assert got_margin == pytest.approx(margin)


def test_requirement_bool_and_missing():
    r = Requirement(text="t", quantity="q", comparator="true", target=True, unit="-", verified_by="test")
    assert r.check(True) == (True, 1.0)
    assert r.check(False)[0] is False
    assert r.check(None)[0] is False


def test_requirements_config_complete():
    req = load_requirements()
    assert sorted(req.requirements, key=lambda k: int(k[1:])) == [f"R{i}" for i in range(1, 13)]
    assert req.design_inputs.payload.mass == pytest.approx(0.1)
    assert req.environment.rho == pytest.approx(1.225)


def test_materials_reject_pla():
    mats = load_materials()
    raw = mats.model_dump()
    raw["assignments"]["leg_fin"] = "pla"
    with pytest.raises(ValidationError):
        Materials(**raw)


def test_design_state_roundtrip(tmp_path):
    st = DesignState()
    st.iteration = 3
    st.set("m_auw", np.float64(1.75), "kg", "test", "note")
    st.set("arr", np.array([1.0, np.nan]), "-", "test")
    st.set("nested", {"a": np.arange(3), "b": [np.int64(2)]}, "-", "test")
    st.history.append({"iteration": 1, "m_auw": 1.8})
    p = st.save(tmp_path / "ds.json")
    raw = json.loads(p.read_text())
    assert raw["values"]["arr"]["value"] == [1.0, None]  # NaN -> null, strict JSON
    back = DesignState.load(p)
    assert back["m_auw"] == pytest.approx(1.75)
    assert back.unit("m_auw") == "kg" and back.source("m_auw") == "test"
    assert back.values["m_auw"].iteration == 3
    assert back["nested"]["a"] == [0, 1, 2]
    assert back.history[0]["m_auw"] == 1.8
    with pytest.raises(KeyError, match="run the module"):
        _ = back["missing"]


def test_parse_curve():
    assert parse_curve("0;0.001; 0.002") == [0.0, 0.001, 0.002]
    assert parse_curve(None) == [] and parse_curve(float("nan")) == []


@pytest.mark.parametrize("name", CATALOG_FILES)
def test_catalogs_load(name):
    for d in (None, CATALOG_MIN):
        df = load_catalog(name, d)
        assert len(df) > 0
        assert df["id"].is_unique
        assert "has_source" in df.columns


def test_real_catalog_has_sources():
    for name in CATALOG_FILES:
        df = load_catalog(name)
        assert df["has_source"].all(), f"{name}: every real part must cite a source"


def test_plot_text_has_no_code_names(tmp_path):
    """Plot text: raw underscores outside $...$ are flagged; mathtext and catalog display names pass."""
    from kestrel.core import plotting

    fig, ax = plotting.figure()
    ax.plot([0, 1], [0, 1], label="$V_{mp}$ = 7.9 m/s")
    ax.set_xlabel("All-up mass $m_{AUW}$ [kg]")
    ax.set_title("m_auw [kg]")
    ax.legend()
    assert plotting.stray_underscores(fig) == ["m_auw [kg]"]
    ax.set_title("Motor map")
    assert plotting.stray_underscores(fig) == []
    plotting.plt.close(fig)

    (tmp_path / "motors.csv").write_text(
        "id,manufacturer,model,source_url\ntm_mn3508_kv580,T-Motor,MN3508 KV580,https://store.tmotor.com\n")
    assert plotting.part_name("tm_mn3508_kv580", tmp_path) == "T-Motor MN3508 KV580"
    assert plotting.part_name("unknown_part_x", tmp_path) == "unknown part x"


def test_legend_moved_off_data():
    """A legend placed over a line is moved so that it covers no data point."""
    from kestrel.core import plotting

    fig, ax = plotting.figure()
    x = np.linspace(0, 1, 50)
    ax.plot(x, x, label="diagonal")            # runs through the upper-right corner
    ax.axhline(0.5, color="k", label="limit")  # full-width line: allowed under a legend
    ax.legend(loc="upper right")
    fig.canvas.draw()
    assert plotting._covered(ax, fig.canvas.get_renderer()) > 0
    moved = plotting.unclutter_legends(fig)
    assert moved and plotting._covered(ax, fig.canvas.get_renderer()) == 0
    plotting.plt.close(fig)


def test_plot_words():
    from kestrel.core import plotting

    assert plotting.words("arm_blade") == "arm blade"
    assert plotting.words("plate_base_plate") == "base plate"
    assert plotting.words("rotor H (4)") == "rotor H (4)"
    assert plotting.words("esc") == "ESC"
