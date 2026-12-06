"""The viewer's 3-D scene on a web page: the REAL viewer, recorded, played back by viser's own client.

    from robot_reach.embed import embed
    embed(result, select=(0.30, 0.0, 0.20), walk=3)   # last line of a notebook cell / docs example: the scene, orbitable
    embed(reach.compare([...]))                       # the compare viewer the same way

`embed` builds the viewer `result.display()` would open (`ReachViewer`, or `CompareViewer` for a `Comparison`) on a
free port, never opens a browser, records its scene with viser's `get_scene_serializer()`, stops it and returns a
`Scene`. A `Scene` renders itself (`_repr_html_`) as an iframe: Jupyter, sphinx-gallery and mkdocs-gallery all show it
with no plugin. Optionally the recording tells a story on its own looping timeline: `intro` s of the whole map, then
the voxel nearest `select` is clicked (the scripted twin of a click) and `walk` IK solutions / `orient` orientations
are stepped, `hold` s each.

What comes along: the 3-D scene (orbit, zoom, the timeline). What does not: the GUI panels and anything that runs
Python (click -> solve, Compute); viser's serializer drops GUI messages by design. Run `result.display()` for those.

Two ways to play a scene:

- Docs (env `ROBOT_REACH_EMBED_DIR` + `ROBOT_REACH_EMBED_URL`): the scene is written to `<dir>/<name>.b64` (~150 kB)
  and the iframe points at ONE shared copy of viser's 0.8 MB client (`player_html()`, written once per site) with
  `?scene=<name>.b64` and a framed camera in its URL. Needs http(s) (a synchronous XHR; GitHub Pages is http).
- Anywhere else (a notebook): viser's own self-contained page in an `<iframe srcdoc>` (`StateSerializer.as_html()`);
  srcdoc cannot carry the camera, so it opens at viser's default view.

WHY the real viewer and not a re-drawing (docs proposal P1, accepted 2026-12-06): the page must show what
`result.display()` shows, and a second renderer would drift from it. viser is the viz extra, imported lazily.
"""

from __future__ import annotations

import base64
import contextlib
import html
import io
import os
import re
import time
from pathlib import Path

import numpy as np

ENV_DIR = "ROBOT_REACH_EMBED_DIR"  # where a docs build wants the scenes written
ENV_URL = "ROBOT_REACH_EMBED_URL"  # the shared player's folder, relative to the page that shows the scene
PLAYER = "player.html"


def client_html() -> str:
    """viser's stock client: one self-contained ~0.8 MB page (the same file `StateSerializer.as_html()` uses)."""
    import viser

    return (Path(viser.__file__).parent / "client" / "build" / "index.html").read_text()


def player_html() -> str:
    """ONE copy of viser's client that loads the scene named by `?scene=` (a base64 `.b64` next to it) before it boots;
    `?dark=1` for the dark scheme. Camera: viser reads `?initialCameraPosition=..&initialCameraLookAt=..` itself.
    WHY a synchronous XHR: the client reads `window.__VISER_EMBED_DATA__` once, at boot (robotmsgs.com's pattern)."""
    loader = ("<script>(function(){var q=new URLSearchParams(location.search);var s=q.get('scene');"
              "if(!s||!/^[\\w.-]+$/.test(s))return;var x=new XMLHttpRequest();x.open('GET',s,false);x.send();"
              "if(x.status===200){window.__VISER_EMBED_DATA__=x.responseText.trim();}"
              "window.__VISER_EMBED_CONFIG__={darkMode:q.get('dark')==='1'};})();</script>")
    client = client_html()
    i = client.index("</head>")
    return client[:i] + loader + client[i:]


def write_player(folder: str | Path) -> Path:
    """Write the shared player into `folder` (once per site). Returns its path."""
    out = Path(folder) / PLAYER
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(player_html())
    return out


class Scene:
    """A recorded viewer scene. In a notebook or a docs page it shows as the live, orbitable 3-D scene."""

    def __init__(self, data: bytes, *, name: str, camera: dict, height: int = 480, src: str | None = None,
                 info: dict | None = None):
        self.data, self.name, self.camera, self.height, self.src = data, name, camera, int(height), src
        self.info = info or {}

    @property
    def camera_query(self) -> str:
        """`initialCameraPosition=..&initialCameraLookAt=..`: viser's client reads these from its URL."""
        fmt = lambda v: ",".join(f"{float(x):.3f}" for x in v)  # noqa: E731
        return f"initialCameraPosition={fmt(self.camera['position'])}&initialCameraLookAt={fmt(self.camera['look_at'])}"

    def html(self, dark: bool = False) -> str:
        """viser's self-contained page for this scene (works from file://), the camera baked into its URL on boot."""
        cam = ("if(location.search.indexOf('initialCamera')<0){try{history.replaceState(null,'',location.pathname+'?"
               + self.camera_query + "'+location.hash)}catch(e){}}")
        inject = (f'<script>{cam}window.__VISER_EMBED_DATA__="{base64.b64encode(self.data).decode()}";'
                  f"window.__VISER_EMBED_CONFIG__={{darkMode:{'true' if dark else 'false'}}};</script>")
        client = client_html()
        i = client.index("</head>")
        return client[:i] + inject + client[i:]

    def save(self, path: str | Path) -> Path:
        """`.viser` (viser's own recording format: `viser-client` plays it), `.html` (self-contained page) or `.b64`."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".html":
            path.write_text(self.html())
        elif path.suffix == ".b64":
            path.write_text(base64.b64encode(self.data).decode())
        else:
            path.write_bytes(self.data)
        return path

    def _repr_html_(self) -> str:
        style = f"width:100%;height:{self.height}px;border:1px solid #d0d7de;border-radius:8px;display:block"
        title = f"robot_reach viewer: recorded 3-D scene ({self.name})"
        if self.src is not None:
            return (f'<iframe class="reach-scene" loading="lazy" src="{html.escape(self.src, quote=True)}" '
                    f'style="{style}" title="{html.escape(title)}" allow="fullscreen"></iframe>')
        return (f'<iframe class="reach-scene" srcdoc="{html.escape(self.html(), quote=True)}" style="{style}" '
                f'title="{html.escape(title)}"></iframe>')

    def __repr__(self) -> str:
        return f"Scene({self.name!r}, {len(self.data) / 1e3:.0f} kB)"


class Recording:
    """What a `story(viewer, rec)` callback gets: `rec.pause(s)` puts `s` seconds on the replay's timeline (and lets
    background redraws land)."""

    def __init__(self, serializer, settle: float):
        self._ser, self._settle = serializer, settle
        self.duration = 0.0

    def pause(self, seconds: float) -> None:
        time.sleep(self._settle)
        self._ser.insert_sleep(float(seconds))
        self.duration += float(seconds)


def _slug(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text).strip("_") or "scene"


def _viewer_for(target, **kw):
    from .compare import Comparison

    if isinstance(target, Comparison):
        from .compare_viewer import CompareViewer

        return CompareViewer(target, port=0, **kw), "compare"
    if hasattr(target, "server"):  # a viewer you built yourself: recorded as it is, left running
        return target, "given"
    from .viewer import ReachViewer

    return ReachViewer(target, port=0, **kw), "reach"


def _framed(viewer, kind: str, distance: float) -> dict:
    """A home view tighter than the live viewer's (which leaves room for the GUI panel): look at the workspace's centre
    from the viewer's own home direction."""
    if kind == "compare":
        lo, hi = viewer.cmp.bounds(pad=0.0)
        look = (np.asarray(lo) + np.asarray(hi)) / 2
        d = np.array((0.75, 1.9, 0.9))
        extent = float(np.max(np.asarray(hi) - np.asarray(lo)))
        pos = look + d / np.linalg.norm(d) * max(0.6, 0.9 * distance * extent)
    else:
        # WHY these factors (measured 2026-12-06 in headless Chrome, a 690 x 480 frame): at 1.5 x the extent the RR's
        # map filled a fifth of the frame; 0.8 x fits a planar map, while a 3-D map is seen across its diagonal and
        # needs ~1.15 x to fit whole
        d = np.asarray(viewer.home_direction, float)
        look = np.asarray(viewer.center, float)
        factor = 0.8 if getattr(viewer, "planar", False) else 1.15
        pos = look + d / np.linalg.norm(d) * max(0.35, factor * distance * viewer.extent)
    return {"position": tuple(map(float, pos)), "look_at": tuple(map(float, look))}


def record(target, *, select=None, walk: int = 0, orient: int = 0, hold: float = 1.2, intro: float = 3.0,
           color_by: str | None = None, setup=None, story=None, settle: float = 0.4, distance: float = 1.0,
           camera: dict | None = None, viewer_kw: dict | None = None) -> tuple[bytes, dict, dict]:
    """Build the viewer on `target`, record its scene, stop it. -> (scene bytes, camera, info).

    `setup(viewer)` runs before recording starts (set GUI values, draw your own overlay into `viewer.server.scene`);
    `story(viewer, rec)` runs during it (call viewer methods, `rec.pause(s)` between steps). Without a `story`,
    `select` (xyz) + `walk` / `orient` give the default one: the map, the click, the steps."""
    with contextlib.redirect_stdout(io.StringIO()):  # WHY: viser's startup banner is not the page's output
        viewer, kind = _viewer_for(target, **(viewer_kw or {}))
    info = {"kind": kind, "steps": 0}
    try:
        if color_by is not None:
            viewer.g_color.value = color_by
        if setup is not None:
            setup(viewer)
        time.sleep(settle)
        ser = viewer.server.get_scene_serializer()
        rec = Recording(ser, settle=0.05)
        if story is not None:
            rec.pause(intro)
            story(viewer, rec)
        elif select is not None:
            rec.pause(intro)
            viewer.select_nearest(select)
            info["labels"] = [viewer.stepper_labels()]
            for _ in range(int(walk)):
                rec.pause(hold)
                viewer.step_ik_solution(+1)
                info["labels"].append(viewer.stepper_labels())
                info["steps"] += 1
            for _ in range(int(orient)):
                rec.pause(hold)
                viewer.step_orientation(+1)
                info["labels"].append(viewer.stepper_labels())
                info["steps"] += 1
            rec.pause(hold)
        info["duration_s"] = rec.duration
        time.sleep(settle)
        data = ser.serialize()
        cam = camera or _framed(viewer, kind, distance)
    finally:
        if kind != "given":
            with contextlib.redirect_stdout(io.StringIO()):
                (viewer.close if kind == "compare" else viewer.stop)()
    info["bytes"] = len(data)
    return data, cam, info


def embed(target, name: str | None = None, *, height: int = 480, **kw) -> Scene:
    """Record the viewer on `target` (a ReachResult, {name: ReachResult}, a Comparison, or a running viewer) and
    return a `Scene` that shows itself on the page. `kw` go to `record`. In a docs build (env `ROBOT_REACH_EMBED_DIR`,
    `ROBOT_REACH_EMBED_URL`) the scene is written next to the shared player and the iframe points there."""
    if name is None:
        arm_info = getattr(target, "arm_info", None)
        name = arm_info["name"] if arm_info else type(target).__name__.lower()
    name = _slug(name)
    data, cam, info = record(target, **kw)
    scene = Scene(data, name=name, camera=cam, height=height, info=info)
    out_dir, url = os.environ.get(ENV_DIR), os.environ.get(ENV_URL)
    if out_dir and url is not None:
        scene.save(Path(out_dir) / f"{name}.b64")
        scene.src = f"{url.rstrip('/')}/{PLAYER}?scene={name}.b64&{scene.camera_query}" if url else \
            f"{PLAYER}?scene={name}.b64&{scene.camera_query}"
    return scene


__all__ = ["Recording", "Scene", "client_html", "embed", "player_html", "record", "write_player"]
