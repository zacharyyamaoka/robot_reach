"""Record robot_reach's REAL viewer scene into a static, embeddable viser file (no server needed to view it).

    from scene_capture import record
    record(rr.load("out/ur5e"), "page/ur5e.viser", select=(0.45, 0.0, 0.3), walk=6)

How (viser 1.1.1, `viser/infra/_infra.py`): `server.get_scene_serializer()` snapshots every scene message the
server holds and keeps recording later ones; `insert_sleep(s)` puts time between them, so a loop that steps the
viewer's own solution stepper becomes a replay. `serialize()` -> the `.viser` bytes (zstd msgpack);
`embed_html()` is viser's own `StateSerializer.as_html()` recipe (the stock 0.8 MB client + the scene as base64 in
`window.__VISER_EMBED_DATA__`), split so one copy of the client serves every page (robotmsgs.com's pattern:
`robot_msgs/website/build/build.py: viser_viewer`).

WHY the real ReachViewer and not a re-drawn scene: the doc page must show what `result.display()` shows. The
serializer drops GUI messages (`include_in_scene_serialization`), so the panels are NOT in the embed: the 3-D
scene is, and it orbits/zooms. What a static embed cannot do is anything that runs Python (click a voxel ->
solve, Compute, sliders): those stay screenshots / video.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path

CLIENT_HTML = None


def viser_client_html() -> str:
    import viser

    return (Path(viser.__file__).parent / "client" / "build" / "index.html").read_text()


def shared_player_html() -> str:
    """One copy of viser's client that loads the scene named by `?scene=` (a .viser.b64 next to it) before it
    boots. Needs http(s): a synchronous XHR from file:// is blocked by Chrome. For file:// use `embed_html`."""
    client = viser_client_html()
    loader = ("<script>(function(){var q=new URLSearchParams(location.search);var s=q.get('scene');"
              "if(!s)return;var x=new XMLHttpRequest();x.open('GET',s,false);x.send();"
              "if(x.status===200){window.__VISER_EMBED_DATA__=x.responseText.trim();}"
              "window.__VISER_EMBED_CONFIG__={darkMode:q.get('dark')==='1'};})();</script>")
    i = client.index("</head>")
    return client[:i] + loader + client[i:]


def embed_html(scene: bytes, dark: bool = False, camera: str = "") -> str:
    """Self-contained: works from file:// and in an <iframe>. StateSerializer.as_html() plus a baked camera:
    `camera` ("?initialCameraPosition=..&initialCameraLookAt=..") is written into the page's own URL before the
    client boots (history.replaceState), unless the URL already names one. WHY: the recording holds no camera,
    and viser's default view is sized for a ~2 m scene, so a 0.5 m arm would be a speck."""
    client = viser_client_html()
    cam = ""
    if camera:
        cam = ("if(location.search.indexOf('initialCamera')<0){try{history.replaceState(null,'',location.pathname+"
               f"'{camera}'+location.hash)}}catch(e){{}}}}")
    inject = (f'<script>{cam}window.__VISER_EMBED_DATA__="{base64.b64encode(scene).decode()}";'
              f"window.__VISER_EMBED_CONFIG__={{darkMode:{'true' if dark else 'false'}}};</script>")
    i = client.index("</head>")
    return client[:i] + inject + client[i:]


def camera_query(viewer) -> str:
    """?initialCameraPosition=..&initialCameraLookAt=.. for the iframe src: the house rig's home pose of this arm.
    WHY a URL param: the per-client camera is not part of the scene recording, but viser's client reads these."""
    cam = viewer.server.initial_camera
    pos = [float(v) for v in cam.position]
    look = [float(v) for v in cam.look_at]
    return ("?initialCameraPosition=" + ",".join(f"{v:.3f}" for v in pos)
            + "&initialCameraLookAt=" + ",".join(f"{v:.3f}" for v in look))


def framed_camera(viewer, distance: float = 1.5) -> str:
    """A tighter home than the house rig's (which leaves room for the GUI panel): look at the workspace's centre from
    the viewer's own home direction, `distance` x its extent away."""
    import numpy as np

    d = np.asarray(viewer.home_direction, float)
    d = d / np.linalg.norm(d)
    look = np.asarray(viewer.center, float)
    pos = look + d * max(0.35, distance * viewer.extent)
    return ("?initialCameraPosition=" + ",".join(f"{v:.3f}" for v in pos)
            + "&initialCameraLookAt=" + ",".join(f"{v:.3f}" for v in look))


def record(result, out: str | Path, *, select=None, walk: int = 0, hold: float = 1.2, intro: float = 4.0,
           color_by: str | None = None, settle: float = 0.5, extra=None, camera: str | None = None,
           distance: float = 1.0) -> dict:
    """Build the real `ReachViewer` on `result` (port 0, never opened) and record its scene. With `select` (xyz) the
    replay tells a story on its own timeline: `intro` s of the whole map, then the voxel nearest `select` is clicked
    (the scripted twin of a click) and `walk` of its (orientation, IK solution) answers are stepped, `hold` s each;
    then it loops. Writes `<out>` (.viser), `<out>.html` (self-contained player), `<out>.b64` (for a shared player)."""
    import contextlib
    import io

    from robot_reach.viewer import ReachViewer

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):  # WHY: viser's startup banner is not the page's output
        viewer = ReachViewer(result, port=0)
    n_solutions, steps = 0, 0
    try:
        if color_by is not None:
            viewer.g_color.value = color_by
        if extra is not None:  # the page's own overlay (queried points, a region box) drawn into the same scene
            extra(viewer.server.scene)
        time.sleep(settle)
        ser = viewer.server.get_scene_serializer()
        if select is not None:
            ser.insert_sleep(intro)
            viewer.select_nearest(select)
            n_solutions = len(viewer.sel_solutions or [])
            for k in range(min(walk, n_solutions)):
                ser.insert_sleep(hold)
                viewer.g_sol.value = k + 1
                viewer._show_solution()
                steps += 1
            ser.insert_sleep(hold)
        data = ser.serialize()
        query = camera or framed_camera(viewer, distance)
    finally:
        with contextlib.redirect_stdout(io.StringIO()):
            viewer.stop()
    out.write_bytes(data)
    Path(str(out) + ".html").write_text(embed_html(data, camera=query))
    Path(str(out) + ".b64").write_text(base64.b64encode(data).decode())
    return {"viser_bytes": len(data), "html_bytes": Path(str(out) + ".html").stat().st_size, "steps": steps,
            "camera": query, "solutions": n_solutions}


class ViserScene:
    """What a docs page's last expression returns: Jupyter, sphinx-gallery and mkdocs-gallery all render an
    object's `_repr_html_` (their stock "capture_repr"), so the page gets the live 3-D scene with no plugin.
    `src` is the player file relative to the page that will show it."""

    def __init__(self, src: str, height: int = 480, info: dict | None = None):
        self.src, self.height, self.info = src, height, info or {}

    def _repr_html_(self) -> str:
        return (f'<iframe class="viser-embed" src="{self.src}" style="width:100%;height:{self.height}px;'
                f'border:1px solid #d0d7de;border-radius:8px" title="robot_reach viewer: static scene"></iframe>')

    def __repr__(self) -> str:
        return f"ViserScene({self.src!r}, {self.info.get('viser_bytes', 0) / 1e3:.0f} kB scene)"


def scene(result, out_dir: str | Path, name: str, rel: str = "", **kw) -> ViserScene:
    """record() into `out_dir/<name>.viser(.html)` and return the embed for a page that sees it at `rel`."""
    import os

    out_dir = os.environ.get("DOCS_SCENE_DIR", out_dir)  # the doc build says where its pages' scenes go
    info = record(result, Path(out_dir) / f"{name}.viser", **kw)
    return ViserScene(f"{rel}{name}.viser.html", info=info)
