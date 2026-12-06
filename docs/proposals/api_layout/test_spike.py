"""The spike's claims as tests (proposal only; not collected by the repo's `pytest` run, which looks in tests/).

    taskset -c 2-5,16,17 uv run --project /home/bam/robot_reach --extra test pytest -q /home/bam/robot_reach/docs/proposals/api_layout/test_spike.py
"""

from __future__ import annotations

import spike


def test_package_is_pure_and_the_check_can_fail():
    result = spike.check_purity()
    assert result["spike"] == []
    assert any("imports .arm" in line for line in result["today"])  # today's sampling.py cannot be lifted out as is
    assert len(result["mutant"]) == 3  # json, print, a write into an argument: all three caught


def test_every_generator_gives_todays_numbers():
    for label, verdict in spike.check_same_as_today():
        assert verdict == "identical" or verdict.startswith("equal to rounding"), (label, verdict)


def test_graspnet_is_two_arguments_of_the_same_functions():
    for label, verdict in spike.check_graspnet():
        assert verdict == "identical" or verdict.startswith("equal to rounding"), (label, verdict)


def test_tilt_and_roll_read_back_from_rotations():
    for label, verdict in spike.check_tilt_roll():
        assert verdict == "identical", (label, verdict)


def test_levels_over_claim_without_a_top_down_ring():
    rows = dict(spike.check_engine()[2:4])  # the Fibonacci set with no exact down
    assert any("OVER-CLAIM" in verdict for verdict in rows.values())
