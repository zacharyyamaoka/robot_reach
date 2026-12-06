"""Proposal 2 prototype: side-by-side synced viewers. One viser server per robot, each drawing its FULL voxel map with
the library's own overlay (`robot_reach.overlay.add_reach_map`, coloured by workspace level as in the reach viewer),
one page that tiles them, and two links between them: the Workspace drop-down (change it in any pane, every pane
follows: lock step) and the camera (orbit one, the others copy it).

    uv run --project /home/bam/robot_reach --extra viz python docs/proposals/reach_compare/p2_synced_viewers.py ur3e ur5e ur10e

Prints `READY http://127.0.0.1:<port>/` (the tiled page). Ctrl-C stops every server.

WHY full voxels here and not outlines: each robot has its own pane, so nothing hides anything; this is the one layout
where the inner detail (which level each voxel is) survives, at the cost of comparing by eye across panes.
"""

from __future__ import annotations

import argparse
import http.server
import threading
import time

import numpy as np
import viser

from arms import LEVEL_LABELS, LEVELS
from core import Fleet
from robot_reach.overlay import add_reach_map

OVERLAY_KIND = {"reachable": "reachable", "top_down": "four_dof", "hemisphere": "hemisphere", "dexterous": "dexterous"}


class Synced:
    def __init__(self, fleet: Fleet, cut: bool):
        self.fleet = fleet
        self.servers, self.dropdowns, self.overlays = {}, {}, {}
        self._syncing = threading.Lock()
        reach = max(float(np.linalg.norm(g.positions[g.mask("reachable")], axis=1).max()) for g in fleet.grids.values())
        self.camera = (np.array((0.75, 1.9, 0.9)) * reach, np.array((0.0, 0.0, 0.1)))
        for n in fleet.names:
            s = viser.ViserServer(host="127.0.0.1", port=0, verbose=False)
            s.gui.configure_theme(control_layout="collapsible", control_width="small", show_logo=False)
            s.gui.add_markdown(f"### {fleet.label(n)}")
            dd = s.gui.add_dropdown("Workspace", LEVELS, initial_value="reachable")
            dd.on_update(lambda _e, n=n: self.level_changed(n))
            s.scene.add_grid("/floor", width=3, height=3, cell_size=0.25, plane="xy")
            # every pane uses the SAME world scale: the shared camera makes a small arm look small
            self.overlays[n] = add_reach_map(s, fleet.results[n].reach, parent_frame=f"/{n}", kind="reachable",
                                             step=fleet.grids[n].step, cut=(1, 0.0) if cut else None)
            s.on_client_connect(lambda client, n=n: self.connected(n, client))
            self.servers[n], self.dropdowns[n] = s, dd

    def connected(self, n, client):
        client.camera.position, client.camera.look_at = tuple(self.camera[0]), tuple(self.camera[1])
        client.camera.on_update(lambda cam, n=n: self.camera_moved(n, cam))

    def camera_moved(self, n, cam):
        if not self._syncing.acquire(blocking=False):
            return  # an echo of our own copy
        try:
            self.camera = (np.asarray(cam.position), np.asarray(cam.look_at))
            for m, s in self.servers.items():
                if m == n:
                    continue
                for client in s.get_clients().values():
                    with client.atomic():
                        client.camera.position, client.camera.look_at = tuple(self.camera[0]), tuple(self.camera[1])
        finally:
            threading.Timer(0.15, self._syncing.release).start()

    def level_changed(self, n):
        lv = self.dropdowns[n].value
        for m, dd in self.dropdowns.items():
            if dd.value != lv:
                dd.value = lv  # fires that pane's on_update, which finds every pane already equal
            self.overlays[m].kind = OVERLAY_KIND[lv]

    def page(self) -> str:
        frames = "".join(f'<iframe src="http://127.0.0.1:{s.get_port()}/" title="{self.fleet.label(n)}"></iframe>'
                         for n, s in self.servers.items())
        return ("<!doctype html><meta charset=utf-8><title>Reach compare · synced</title><style>"
                "body{margin:0;font:14px system-ui;background:#fff}header{padding:6px 12px;color:#333}"
                f".row{{display:grid;grid-template-columns:repeat({len(self.servers)},1fr);gap:4px;height:calc(100vh - 34px)}}"
                "iframe{border:0;width:100%;height:100%}</style>"
                f"<header>Synced: one Workspace level and one camera for all {len(self.servers)} panes "
                f"({', '.join(LEVEL_LABELS[lv] for lv in LEVELS)})</header><div class=row>{frames}</div>")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--no-cut", action="store_true")
    a = ap.parse_args(argv)
    synced = Synced(Fleet.load(a.names), cut=not a.no_cut)
    body = synced.page().encode()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"READY http://127.0.0.1:{httpd.server_address[1]}/", flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
