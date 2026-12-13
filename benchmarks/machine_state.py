"""Readings of the machine's state, for comparing benchmark runs from different days (QS-1109).

Sprint 7's rerun was 9% slower on another day with no code change. A result now records the
power plan, the CPU's clock and load, and its temperature, taken before and after the run, and
``benchmarks.compare --baseline`` warns when two runs' readings differ.

The benchmarks run in Linux (the GPU image, under WSL), which can't see Windows' power plan or
sensors, so this file uses only the standard library and is run with the host's Python:

    python benchmarks/machine_state.py --out build/state-before.json

Any reading the machine doesn't offer (a temperature without admin rights, say) is ``None``.
"""

import argparse
import datetime
import json
import platform
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = ["differences", "parse_power_plan", "read"]

CLOCK_TOLERANCE = 0.05
"""Clocks more than 5% apart are flagged: ADR-0008's threshold for a real change in speed."""

TEMPERATURE_TOLERANCE_C = 10.0
"""Temperatures more than 10 °C apart are flagged."""


def _run(*command: str) -> str | None:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def _number(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        return float(text.strip())
    except ValueError:
        return None


def parse_power_plan(powercfg_output: str | None) -> str | None:
    """Return the plan's name from ``powercfg /getactivescheme``, e.g. ``"High performance"``."""
    if not powercfg_output:
        return None
    found = re.search(r"\(([^)]+)\)\s*$", powercfg_output.strip())
    return found.group(1) if found else None


def _powershell(expression: str) -> str | None:
    return _run("powershell", "-NoProfile", "-NonInteractive", "-Command", expression)


def _windows() -> dict[str, Any]:
    base = _number(_powershell("(Get-CimInstance Win32_Processor).MaxClockSpeed"))
    # Win32_Processor's own clock is the base clock; this counter is the real one as a percentage.
    performance = _number(
        _powershell(
            r"(Get-Counter '\Processor Information(_Total)\% Processor Performance')"
            ".CounterSamples[0].CookedValue"
        )
    )
    load = _number(_powershell("(Get-CimInstance Win32_Processor).LoadPercentage"))
    kelvin_tenths = _number(
        _powershell(
            "(Get-CimInstance -Namespace root/wmi MSAcpi_ThermalZoneTemperature "
            "-ErrorAction Stop | Select-Object -First 1).CurrentTemperature"
        )
    )
    return {
        "power_plan": parse_power_plan(_run("powercfg", "/getactivescheme")),
        "cpu_mhz": round(base * performance / 100) if base and performance else None,
        "cpu_base_mhz": round(base) if base else None,
        "cpu_load_percent": round(load) if load is not None else None,
        "cpu_temperature_c": round(kelvin_tenths / 10 - 273.15, 1) if kelvin_tenths else None,
    }


def _read_file(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return None


def _linux() -> dict[str, Any]:
    khz = _number(_read_file("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"))
    base_khz = _number(_read_file("/sys/devices/system/cpu/cpu0/cpufreq/base_frequency"))
    millidegrees = _number(_read_file("/sys/class/thermal/thermal_zone0/temp"))
    governor = _read_file("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    return {
        "power_plan": governor.strip() if governor else None,
        "cpu_mhz": round(khz / 1000) if khz else None,
        "cpu_base_mhz": round(base_khz / 1000) if base_khz else None,
        "cpu_load_percent": None,
        "cpu_temperature_c": round(millidegrees / 1000, 1) if millidegrees else None,
    }


def read(system: str | None = None) -> dict[str, Any]:
    """Take one reading of this machine's state."""
    system = system or platform.system()
    readings = _windows() if system == "Windows" else _linux()
    return {
        "taken": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "system": system,
        **readings,
    }


def differences(
    ours: Sequence[Mapping[str, Any]], theirs: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Say how two runs' readings differ, in words; empty when nothing stands out.

    Each run's readings are its list of readings (before, after). A run without readings is
    itself a difference: the comparison can't be checked.
    """
    if not ours or not theirs:
        return ["One of the runs has no machine-state readings, so they can't be compared."]
    found: list[str] = []
    plans = {r.get("power_plan") for r in ours}, {r.get("power_plan") for r in theirs}
    if plans[0] != plans[1]:
        found.append(f"Power plan: {sorted(map(str, plans[0]))} vs {sorted(map(str, plans[1]))}.")

    def mean(readings: Sequence[Mapping[str, Any]], key: str) -> float | None:
        values = [r[key] for r in readings if r.get(key) is not None]
        return sum(values) / len(values) if values else None

    clock = mean(ours, "cpu_mhz"), mean(theirs, "cpu_mhz")
    if clock[0] and clock[1] and abs(clock[0] - clock[1]) > CLOCK_TOLERANCE * clock[1]:
        found.append(f"CPU clock: {clock[0]:.0f} MHz vs {clock[1]:.0f} MHz.")
    heat = mean(ours, "cpu_temperature_c"), mean(theirs, "cpu_temperature_c")
    if (
        heat[0] is not None
        and heat[1] is not None
        and abs(heat[0] - heat[1]) > (TEMPERATURE_TOLERANCE_C)
    ):
        found.append(f"CPU temperature: {heat[0]:.0f} °C vs {heat[1]:.0f} °C.")
    return found


def main(argv: Sequence[str] | None = None) -> int:
    """Write one reading as JSON."""
    parser = argparse.ArgumentParser(prog="machine_state.py", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    reading = read()
    args.out.write_text(json.dumps(reading, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(reading))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
