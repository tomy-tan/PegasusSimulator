"""
The wind system: finds every wind component in the stage, runs a WindField for each with the physics,
and tells drones the wind (WindDrag asks it with wind_at). Like PhysX for colliders: the level holds the
settings, this does the work.
"""
import numpy as np

from pegasus.simulator.logic.wind.wind_component import find_wind_prims
from pegasus.simulator.logic.wind.wind_field import WindField


class WindSystem:

    def __init__(self, world):
        # One WindField per wind component, kept by the component's prim path
        self._fields = {}
        for prim in find_wind_prims(world.stage):
            self._fields[str(prim.GetPath())] = self._make_field(prim)

        # Step every wind with the physics (like Unity's FixedUpdate)
        world.add_physics_callback("wind_system", self._step)

        print(f"WIND SYSTEM: found {len(self._fields)} wind component(s): {list(self._fields)}")

    def _make_field(self, prim):
        """A WindField for this wind component, using its gust and seed settings."""
        gust_peak = prim.GetAttribute("wind:gust_peak").Get()
        gust_duration = prim.GetAttribute("wind:gust_duration").Get()
        seed = prim.GetAttribute("wind:seed").Get()
        return WindField(world=None, prim_path=str(prim.GetPath()), gust_peak=gust_peak,
                         gust_duration=gust_duration, turb_seed=seed)

    def _step(self, dt):
        """Called by the physics on every step, with the step size dt (s)."""
        for field in self._fields.values():
            field.step(dt)

    def wind_at(self, position):
        """The wind (east, north, up) in m/s: the sum of every wind component's wind."""
        total = np.zeros(3)
        for field in self._fields.values():
            total = total + field.wind_at(position)
        return total

    @property
    def show_arrow(self):
        """True if any wind component has its arrow switched on."""
        return any(field.show_arrow for field in self._fields.values())