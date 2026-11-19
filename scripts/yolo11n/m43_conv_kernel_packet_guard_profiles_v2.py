#!/usr/bin/env python3
"""Versioned lifecycle assessor binding the current/history/cpufreq profile."""
from __future__ import annotations

import importlib.util
from pathlib import Path


def _legacy_helper():
    path = Path(__file__).resolve().with_name(
        "m43_conv_kernel_packet_guard_profiles_v1.py",
    )
    spec = importlib.util.spec_from_file_location(
        "_trusted_lifecycle_v1_dependency", path,
    )
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise RuntimeError("lifecycle v1 dependency has no loader")
    spec.loader.exec_module(module)
    return module


def assess_lifecycle(root, *, proc_root, expected_guard_sources):
    """Call frozen lifecycle logic, requiring an explicit exact new source map."""
    if not isinstance(expected_guard_sources, dict) or set(expected_guard_sources) != {
        "safety_v5.py", "watchdog_v4.py", "watchdog_v3.py",
        "throttle_sysfs_policy_v1.py",
    }:
        return {
            "classification": "UNKNOWN_BLOCKED",
            "scientific_pass": False,
            "retrieval_allowed": True,
            "uncertainties": ["unexpected current/history profile manifest"],
            "observed_process_identities": [],
        }
    return _legacy_helper().assess_lifecycle(
        root, proc_root=proc_root,
        expected_guard_sources=expected_guard_sources,
    )
