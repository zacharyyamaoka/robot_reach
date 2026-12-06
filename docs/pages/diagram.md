# How it fits together

The types are the boxes; the functions that turn one into the next are the arrows. First a robot becomes an `Arm`
and `analyze` turns it into a `ReachResult`. Each branch after that is one use of it: store and view, sample targets,
named position sets. Placing the base and ready / rest poses are add-ons in their own packages
([what robot_reach does and doesn't](scope.md)).

Every name in this picture is looked up in the package when the docs build, and the build stops if one is missing
(`site/system_diagram.py`'s `check()`, the same spec the
[landing page](https://zacharyyamaoka.github.io/robot_reach/#how-it-fits) draws), so the picture is the code.

<!-- robot_reach:diagram -->
