"""Machine-state readings in benchmark results, and the warning when two runs differ (QS-1109)."""

import json
from pathlib import Path
from typing import Any

import pytest
from benchmarks import compare, machine_state, run

RESULTS = Path(__file__).resolve().parents[2] / "benchmarks" / "results"


def _reading(plan: str = "High performance", mhz: int = 4500, temp: float | None = 60.0) -> Any:
    return {
        "taken": "2026-12-13T12:00:00+00:00",
        "system": "Windows",
        "power_plan": plan,
        "cpu_mhz": mhz,
        "cpu_base_mhz": 3696,
        "cpu_load_percent": 90,
        "cpu_temperature_c": temp,
    }


@pytest.mark.parametrize(
    ("output", "plan"),
    [
        (
            "Power Scheme GUID: 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c  (High performance)\n",
            "High performance",
        ),
        ("Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)", "Balanced"),
        ("something else", None),
        (None, None),
    ],
)
def test_the_power_plan_is_read_from_powercfg(output: str | None, plan: str | None) -> None:
    assert machine_state.parse_power_plan(output) == plan


def test_a_windows_reading_combines_the_base_clock_and_the_performance_counter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = {
        "MaxClockSpeed": "3696",
        "Processor Performance": "125.0",
        "LoadPercentage": "88",
        "ThermalZone": "3332",  # tenths of a kelvin: 60.05 °C
    }

    def fake_powershell(expression: str) -> str | None:
        return next((v for k, v in answers.items() if k in expression), None)

    monkeypatch.setattr(machine_state, "_powershell", fake_powershell)
    monkeypatch.setattr(machine_state, "_run", lambda *_: "GUID: x  (High performance)")
    reading = machine_state.read("Windows")
    assert reading["system"] == "Windows"
    assert reading["power_plan"] == "High performance"
    assert reading["cpu_mhz"] == 4620
    assert reading["cpu_base_mhz"] == 3696
    assert reading["cpu_load_percent"] == 88
    assert reading["cpu_temperature_c"] == 60.1


def test_a_reading_the_machine_does_not_offer_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(machine_state, "_powershell", lambda _: None)
    monkeypatch.setattr(machine_state, "_run", lambda *_: None)
    reading = machine_state.read("Windows")
    assert [reading[k] for k in ("power_plan", "cpu_mhz", "cpu_temperature_c")] == [None] * 3


def test_a_linux_reading_uses_sysfs(monkeypatch: pytest.MonkeyPatch) -> None:
    files = {
        "scaling_cur_freq": "4300000\n",
        "base_frequency": "3700000\n",
        "thermal_zone0/temp": "55000\n",
        "scaling_governor": "performance\n",
    }
    monkeypatch.setattr(
        machine_state,
        "_read_file",
        lambda path: next((v for k, v in files.items() if path.endswith(k)), None),
    )
    reading = machine_state.read("Linux")
    assert reading["power_plan"] == "performance"
    assert (reading["cpu_mhz"], reading["cpu_base_mhz"]) == (4300, 3700)
    assert reading["cpu_temperature_c"] == 55.0


def test_runs_on_the_same_settings_raise_no_warning() -> None:
    assert machine_state.differences([_reading()], [_reading(mhz=4400, temp=65.0)]) == []


@pytest.mark.parametrize(
    ("theirs", "warning"),
    [
        (_reading(plan="Balanced"), "Power plan"),
        (_reading(mhz=4000), "CPU clock: 4500 MHz vs 4000 MHz"),
        (_reading(temp=80.0), "CPU temperature: 60 °C vs 80 °C"),
    ],
)
def test_each_difference_is_named(theirs: Any, warning: str) -> None:
    found = machine_state.differences([_reading()], [theirs])
    assert len(found) == 1
    assert warning in found[0]


def test_a_run_without_readings_cannot_be_checked() -> None:
    assert "no machine-state readings" in machine_state.differences([], [_reading()])[0]


def test_missing_temperatures_are_not_a_difference() -> None:
    assert machine_state.differences([_reading(temp=None)], [_reading()]) == []


def test_the_script_writes_one_reading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(machine_state, "read", _reading)
    out = tmp_path / "state.json"
    assert machine_state.main(["--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["power_plan"] == "High performance"


def test_a_run_stores_the_host_readings_in_order(tmp_path: Path) -> None:
    paths = []
    for name, plan in (("before", "High performance"), ("after", "Balanced")):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(_reading(plan=plan)), encoding="utf-8")
        paths.append(path)
    assert [r["power_plan"] for r in run.machine_states(paths)] == ["High performance", "Balanced"]


def test_a_run_without_host_readings_takes_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(machine_state, "read", lambda: _reading(plan="performance"))
    assert [r["power_plan"] for r in run.machine_states([])] == ["performance"]


def test_compare_warns_when_the_baseline_ran_on_another_power_plan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    published = json.loads((RESULTS / "2026-11-26-cpu-complex128.json").read_text("utf-8"))
    files = {}
    for name, plan in (("new", "High performance"), ("old", "Balanced")):
        published["machine"]["state"] = [_reading(plan=plan)]
        files[name] = tmp_path / f"{name}.json"
        files[name].write_text(json.dumps(published), encoding="utf-8")
    assert compare.main([str(files["new"]), "--baseline", str(files["old"])]) == 0
    assert "Warning: the machine differed from old.json. Power plan" in capsys.readouterr().out

    assert compare.main([str(files["old"]), "--baseline", str(files["old"])]) == 0
    assert "The machine's state matches old.json's." in capsys.readouterr().out
