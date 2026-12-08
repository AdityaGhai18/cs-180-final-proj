"""DAVIS targets: (palette instance id, SAM 3 prompt) per clip, from clips §DAVIS.

Instance ids were confirmed by eye on 2026-11-29 from the per-id overlays written
by ``scripts/inspect_instances.py`` (data/inspect/davis/<clip>/id<k>.png):

- car-roundabout: id 1 is the only instance, the car.
- car-shadow: id 1 is the only instance, the car.
- bmx-trees: id 1 is the bicycle, id 2 the rider.
- dance-twirl: id 1 is the only instance, the dancer.
- lab-coat: ids 1 and 2 are the two phones; ids 3, 4 and 5 are three people, all in
  lab coats (right, middle, left at frame 0). Id 3, the rightmost, is never covered by
  the others in the inspected frames and has the most TAP-Vid tracks (10, tied with
  id 4; id 5 has 5). The prompt matches all three people, so the cached-mask
  pick (max IoU to the gt mask on frame 0) decides the instance.
"""
from __future__ import annotations

DAVIS_TARGETS: dict[str, list[tuple[int, str]]] = {
    "car-roundabout": [(1, "a car")],
    "car-shadow": [(1, "a white car")],
    "bmx-trees": [(1, "a bicycle"), (2, "a cyclist")],
    "dance-twirl": [(1, "a person")],
    "lab-coat": [(3, "a person in a lab coat")],
}
