# 03 · Close the chain: a five-bar

**Your arm so far** (pages 01–02): FK and IK as two batched functions, every IK branch returned with a code.
**This page adds one thing:** an FK that can *fail*. A five-bar's two motors drive two links each, and the tool is
where the outer links meet — for some motor angles they can't. robot_reach asks your FK for a code per posture,
and every view shows it.

```python
>>> import numpy as np
>>> import robot_reach as rr
>>> from robot_reach.robots import five_bar
>>> arm = five_bar()            # motors 0.12 m apart, links 0.20 + 0.24 m
>>> arm.joint_names, arm.task
(('motor_left', 'motor_right'), 'position')
```

## FK that says "can't"

```python
>>> q = np.deg2rad([[120, 60], [170, 10]])
>>> T, code = arm.forward_codes(q)
>>> [rr.Code(int(c)).name for c in code]
['OK', 'FK_FAIL']
>>> T[0, :3, 3].round(3)          # the first closes: the tool 0.352 m above the motors
array([0.   , 0.   , 0.352])
```

## Four ways to one point

IK returns all four assembly branches (each motor's elbow in or out). Over the analysed map, at most three of them
work at once:

```python
>>> result = rr.analyze(arm)
>>> result.summary()["reach"]["max_solutions_at_one_pose"]
3
>>> m = result.reach
>>> p = int(np.argmin(np.linalg.norm(m.positions - (0.0, 0.0, 0.203), axis=1)))
>>> [rr.Code(int(c)).name for c in m.code[p, 0]]
['OK', 'OK', 'NO_SOLUTION', 'OK']
```

## See it

The viewer's scene, recorded while this page's tests ran: the map coloured by how many answers each point has,
then the point above clicked and its answers walked (the timeline loops; drag to orbit).

```python
>>> from scene_capture import scene
>>> scene(result, "docs/scenes", "03_five_bar", rel="scenes/", select=(0.0, 0.0, 0.203), walk=3, color_by="IK solutions", distance=1.3)
ViserScene('scenes/03_five_bar.viser.html', ... kB scene)
```

<iframe class="viser-embed" src="scenes/03_five_bar.viser.html" style="width:100%;height:480px;border:1px solid #d0d7de;border-radius:8px" title="viewer"></iframe>
