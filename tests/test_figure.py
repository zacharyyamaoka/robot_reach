"""plots.figure(result, name): one picture, the same as figures(result)[name], and no other figure left open."""

import pytest

pytest.importorskip("matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import robot_reach as reach  # noqa: E402
from robot_reach.plots import figure, figures  # noqa: E402
from robot_reach.robots import rr  # noqa: E402


def test_one_figure_by_name_and_nothing_else_open():
    result = reach.analyze(rr(), reach.ReachConfig(floor_z=-0.15))
    plt.close("all")
    fig = figure(result, "shoulder (J1) × elbow (J2): slice")
    assert plt.get_fignums() == [fig.number]
    every = figures(result)
    assert fig.axes[0].get_title() == every["shoulder (J1) × elbow (J2): slice"].axes[0].get_title()
    with pytest.raises(KeyError, match="joint ranges"):
        figure(result, "no such picture")
    plt.close("all")
