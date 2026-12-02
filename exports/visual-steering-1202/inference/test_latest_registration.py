# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""The latest AM selector must expose the migrated Sidney VLA route."""

import argparse

from robots.robotwin.robot_spec import _add_cli_args, _resolve_dashboard
from rpent.components.models.backends import select_am


def test_latest_cli_selects_pi05_as_vla_and_exposes_its_tool():
    parser = argparse.ArgumentParser()
    _add_cli_args(parser, use_dashboard=False)
    args = parser.parse_args([
        "--task-name", "place_a2b_left", "--seed", "100000",
        "--am-backend", "pi05", "--am-endpoint", "http://127.0.0.1:8000",
    ])
    model = select_am(args, "robotwin")
    assert model.backend == "pi05" and not model.is_wam
    assert _resolve_dashboard(args)["primitives"][0] == "pi05_act"
