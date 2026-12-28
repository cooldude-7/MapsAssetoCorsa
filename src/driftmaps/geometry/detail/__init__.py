"""Detailed 3D models: houses, street objects and parked cars made by our own geometry code.

Off by default (`BuildOptions.models = "simple"`): the plain look of `geometry.buildings` and
`geometry.furniture`. `"detailed"` swaps in these modules:

- `kit`: collects flat faces and boxes in a model's own frame, with outward windings and
  texture coordinates on the two model textures (`ac.model_textures`);
- `roofs`: roofs with overhangs, wings, gables and dormers as an upper envelope of simple parts;
- `houses`: which wall is the front, where the garage, door, porch and windows go, and the mesh;
- `cars`: plain unbranded parked cars, where they stand, and `data/acmg_parked.json`;
- `street`: poles, lights, signals, hydrants, mailboxes, fences ...;
- `commercial`: rooftop units, entrances and loading docks;
- `scene`: levels of detail, batches, collision boxes, and the hooks the build calls;
- `checks`: automated checks (facing, gaps, overlaps) used by the tests.
"""
