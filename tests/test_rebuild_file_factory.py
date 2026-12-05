"""`load` rebuilds an arm whose factory is an absolute ``/path/file.py`` (an adapter that lives with its arm, outside robot_reach)."""

import textwrap

from robot_reach.analyze import rebuild


def test_rebuild_from_a_file_factory(tmp_path):
    path = tmp_path / "my_arm.py"
    path.write_text(textwrap.dedent('''
        import numpy as np
        import robot_reach as rr

        def arm(length=0.5):
            def fk(q):
                T = np.tile(np.eye(4), (len(q), 1, 1))
                T[:, 0, 3] = length * np.cos(q[:, 0])
                T[:, 1, 3] = length * np.sin(q[:, 0])
                return T
            return rr.Arm("file arm", ("q",), (-1.0,), (1.0,), fk, task="position")
    '''))
    arm = rebuild({"factory": [str(path), "arm", {"length": 0.7}]})
    assert arm is not None and arm.name == "file arm"
    T, ok = arm.forward([[0.0]])
    assert ok.all() and abs(T[0, 0, 3] - 0.7) < 1e-12
    assert rebuild({"factory": [str(tmp_path / "missing.py"), "arm", {}]}) is None  # a moved file never stops a view
