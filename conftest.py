"""Lightweight pytest JSON report fallback for local V&V commands.

The official pytest-json-report plugin provides the same CLI flags. This
fallback exists for environments where that optional dependency is unavailable.
It stays inactive unless --json-report is explicitly passed.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any

# Keep the Warp kernel cache repo-local so the suite runs in CI / sandboxes /
# fresh machines where the default per-user cache dir may be unwritable.
# setdefault respects an explicit WARP_CACHE_PATH; must run before any test
# imports warp (conftest is loaded before collection).
import os as _os
_os.environ.setdefault(
    "WARP_CACHE_PATH", str(Path(__file__).resolve().parent / ".warp-cache"))


_JSON_CONFIG: Any = None


def pytest_addoption(parser: Any) -> None:
    group = parser.getgroup("json-report")
    try:
        group.addoption(
            "--json-report",
            action="store_true",
            default=False,
            help="Write a pytest JSON report.",
        )
    except ValueError:
        pass
    try:
        group.addoption(
            "--json-report-file",
            action="store",
            default=".report.json",
            help="Path for the pytest JSON report.",
        )
    except ValueError:
        pass


def _json_enabled(config: Any) -> bool:
    option = getattr(config, "option", None)
    return bool(getattr(option, "json_report", False))


def _official_json_report_loaded(config: Any) -> bool:
    for name, plugin in config.pluginmanager.list_name_plugin():
        module = getattr(plugin, "__name__", "")
        if not module:
            module = getattr(plugin.__class__, "__module__", "")
        if "pytest_jsonreport" in str(name) or "pytest_jsonreport" in module:
            return True
    return False


def pytest_configure(config: Any) -> None:
    global _JSON_CONFIG
    if not _json_enabled(config) or _official_json_report_loaded(config):
        return
    _JSON_CONFIG = config
    config._vv_json_records = {}
    config._vv_json_order = []


def pytest_runtest_logreport(report: Any) -> None:
    config = _JSON_CONFIG
    if config is None or not _json_enabled(config):
        return
    records = config._vv_json_records
    if report.nodeid not in records:
        records[report.nodeid] = {"nodeid": report.nodeid}
        config._vv_json_order.append(report.nodeid)
    record = records[report.nodeid]
    phase = {
        "outcome": report.outcome,
        "duration": getattr(report, "duration", 0.0),
    }
    if getattr(report, "longrepr", None):
        phase["longrepr"] = str(report.longrepr)
    record[report.when] = phase

    if report.when == "call" or report.failed:
        record["outcome"] = report.outcome
    elif report.skipped and "outcome" not in record:
        record["outcome"] = "skipped"


def pytest_sessionfinish(session: Any, exitstatus: int) -> None:
    config = session.config
    if not _json_enabled(config):
        return
    records = getattr(config, "_vv_json_records", {})
    ordered = []
    for nodeid in getattr(config, "_vv_json_order", []):
        record = records[nodeid]
        record.setdefault("outcome", "passed")
        ordered.append(record)
    report = {
        "created": _dt.datetime.now(tz=_dt.timezone.utc).isoformat(),
        "exitcode": exitstatus,
        "summary": {
            "total": len(ordered),
            "passed": sum(1 for item in ordered if item["outcome"] == "passed"),
            "failed": sum(1 for item in ordered if item["outcome"] == "failed"),
            "skipped": sum(1 for item in ordered if item["outcome"] == "skipped"),
        },
        "tests": ordered,
    }
    path = Path(getattr(config.option, "json_report_file", ".report.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
