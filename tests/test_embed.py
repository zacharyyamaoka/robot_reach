"""robot_reach.embed: the real viewer's scene, recorded, shows itself on a page (the docs' example gallery uses it)."""

import base64

import pytest

pytest.importorskip("viser")

import robot_reach as reach  # noqa: E402
from robot_reach.embed import PLAYER, embed, player_html  # noqa: E402
from robot_reach.robots import rr  # noqa: E402


@pytest.fixture(scope="module")
def result():
    return reach.analyze(rr(), reach.ReachConfig(floor_z=-0.15))


def test_scene_records_the_click_story(result, monkeypatch):
    monkeypatch.delenv("ROBOT_REACH_EMBED_DIR", raising=False)
    scene = embed(result, "rr", select=(0.30, 0.0, 0.20), walk=2, intro=0.1, hold=0.1)
    assert len(scene.data) > 10_000  # the map, the arm: not an empty scene
    assert scene.info["steps"] == 2 and scene.info["labels"][0][1] == "IK solution 1/2"
    html = scene._repr_html_()
    assert html.startswith('<iframe class="reach-scene"') and "srcdoc=" in html  # self-contained outside a docs build


def test_docs_build_writes_the_scene_next_to_the_shared_player(result, tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOT_REACH_EMBED_DIR", str(tmp_path))
    monkeypatch.setenv("ROBOT_REACH_EMBED_URL", "../../scenes")
    scene = embed(result, "rr docs")
    written = tmp_path / "rr_docs.b64"
    assert base64.b64decode(written.read_text()) == scene.data
    assert scene.src.startswith(f"../../scenes/{PLAYER}?scene=rr_docs.b64&initialCameraPosition=")
    assert 'src="../../scenes/' in scene._repr_html_()


def test_player_loads_only_a_plain_scene_name():
    page = player_html()
    assert "__VISER_EMBED_DATA__" in page and "XMLHttpRequest" in page
    assert r"/^[\w.-]+$/" in page  # no ../ or URLs: the player reads files next to itself only
