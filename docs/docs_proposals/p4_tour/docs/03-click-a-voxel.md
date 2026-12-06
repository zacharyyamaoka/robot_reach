# 03 · Click a voxel, walk its answers

**What you'll do:** open a saved UR5e map, click one voxel, step through every way the arm reaches it, then keep
only the elbow-up answers. **Before:** 02 (open the viewer, colour by). **Next:** 04 (cut the map open).

```bash
uv run --project /home/bam/robot_reach --extra viz python -m robot_reach view out/ur5e
```

<video src="media/tour.mp4" poster="media/02-clicked.jpg" controls muted loop autoplay playsinline style="width:100%;border-radius:8px"></video>

1. **Click a voxel.** The arm jumps there; *Selected point* says how many working IK solutions it has, over how
   many of the 132 orientations. ![clicked](media/02-clicked.jpg)
2. **Next ▶** walks them, one (orientation, IK solution) at a time, naming its configuration.
   ![next](media/03-next.jpg)
3. **IK configurations → elbow: down off.** Every count halves: the map, the stepper, the histograms.
   ![config](media/04-config.jpg)

## The same, in Python

The scripted twin of the click (`ReachViewer.select_nearest`) and of the toggle (`ReachMap.filtered`):

```python
--8<-- "03_click_a_voxel.py"
```

Output (a snapshot re-checked on every CI run by `test_snapshots.py`):

```text
--8<-- "03_click_a_voxel.out"
```
