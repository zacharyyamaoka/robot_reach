"""One schema-string convention for every file robot_reach's core saves: ``robot_reach.<kind>.v<N>``.

    schema.name("result", 4)                                   # "robot_reach.result.v4"
    schema.parse("robot_reach.reach_map.v2")                   # ("reach_map", 2)
    version = schema.version_of(doc["schema"], "result", current=4)   # 1..4, else ValueError

| kind | current | saved by | older versions read through |
|---|---|---|---|
| `result` | v4 | `ReachResult.save` (result.json) | `analyze._upgrade_result` |
| `reach_map` | v3 | `ReachMap.save` (*.reach.npz) | `reach._upgrade_reach_map` |
| `region` | v1 | `WorkspaceRegion.spec()` | - |
| `pose_sampler` | v1 | `PoseSampler.save` | - |

WHY one convention (Zach, 2026-12-06: saved results readable forever): the package had eight schema strings in three
spellings (`robot_reach.result.v3`, `robot_reach/plane_map/1`, `robot_reach.ready/3`). A reader that knows the kind and
the version can upgrade explicitly; a reader that string-compares one exact value can only refuse. The core uses this
module; mounting / ready / goals kept their own strings and left the package on 2026-12-06 (robot_placement,
robot_ready_pose).

WHY a newer version is refused, never guessed: an old reader cannot know what a later layout means.
"""

from __future__ import annotations

import re

PREFIX = "robot_reach"
_PATTERN = re.compile(r"^robot_reach\.([a-z][a-z0-9_]*)\.v([1-9][0-9]*)$")


def name(kind: str, version: int) -> str:
    """The schema string for a kind at a version: ``robot_reach.<kind>.v<N>``."""
    text = f"{PREFIX}.{kind}.v{int(version)}"
    if not _PATTERN.match(text):
        raise ValueError(f"bad schema kind {kind!r} or version {version!r}")
    return text


def parse(text: str) -> tuple[str, int]:
    """``robot_reach.<kind>.v<N>`` -> (kind, N); anything else raises ValueError."""
    match = _PATTERN.match(str(text))
    if not match:
        raise ValueError(f"not a robot_reach schema string: {text!r} (expected robot_reach.<kind>.v<N>)")
    return match.group(1), int(match.group(2))


def version_of(text, kind: str, *, current: int, where: str = "") -> int:
    """The version of a saved file of `kind`: 1..current. Another kind, a newer version or a malformed string raises,
    naming `where` (a path)."""
    at = f"{where}: " if where else ""
    try:
        found_kind, version = parse(text)
    except ValueError:
        raise ValueError(f"{at}schema {text!r} is not a robot_reach {kind} (expected {name(kind, current)})") from None
    if found_kind != kind:
        raise ValueError(f"{at}schema {text!r} is not a robot_reach {kind} (expected {name(kind, current)})")
    if version > current:
        raise ValueError(f"{at}schema {text!r} is newer than this robot_reach reads ({name(kind, current)}): upgrade robot_reach")
    return version


__all__ = ["PREFIX", "name", "parse", "version_of"]
