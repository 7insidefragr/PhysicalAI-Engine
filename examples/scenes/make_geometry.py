"""Regenerate the example CAD files. Both are written in millimetres, like most CAD exports."""
from pathlib import Path

from physicalai_engine.scene.geometry import box_triangles, cylinder_triangles, write_stl

HERE = Path(__file__).resolve().parent

# SPHERIC Test 02 obstacle: 161 x 403 x 161 mm box, origin at its lower corner.
write_stl(HERE / "dam_break_obstacle" / "obstacle.stl", box_triangles([0, 0, 0], [161, 403, 161]), "obstacle")
# Bridge pier: 100 mm diameter, 400 mm tall cylinder, origin at the centre of its base.
write_stl(HERE / "channel_pier" / "pier.stl", cylinder_triangles([0, 0, 0], 50, 400, segments=32), "pier")
