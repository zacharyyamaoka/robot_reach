# The scripted twin of clicking a voxel: same viewer, same answers, no browser.
import robot_reach as rr
from robot_reach.viewer import ReachViewer

viewer = ReachViewer(rr.load("out/ur5e"), port=0)
point = viewer.select_nearest((0.628, -0.625, 0.483))
print(len(viewer.sel_solutions), "working IK solutions at", viewer.reach.positions[point].round(3), "m")

# The "elbow down" toggle off, in Python: the map with only the elbow-up configurations
up_only = viewer.reach.filtered(viewer.reach.configurations.allowed(elbow="up"))
print(int((up_only.code[point] == rr.Code.OK).sum()), "with elbow up only")
viewer.stop()
