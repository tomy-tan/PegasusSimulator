"""
Wind as an editor component: attach this script to a prim (Add > Python Scripting).
It gives the prim the wind settings, runs a WindField every frame while playing,
and publishes the result as wind:current for drones to read.
"""
from omni.kit.scripting import BehaviorScript
from pxr import Gf, Sdf

from pegasus.simulator.logic.dynamics.wind_field import WindField

# The component's settings: (attribute name, type, default). They appear in the Property panel.
SETTINGS = [
    ("wind:enabled", Sdf.ValueTypeNames.Bool, True),
    ("wind:speed", Sdf.ValueTypeNames.Float, 0.0),
    ("wind:from_deg", Sdf.ValueTypeNames.Float, 0.0),
    ("wind:turbulence", Sdf.ValueTypeNames.Bool, False),
    ("wind:gust_now", Sdf.ValueTypeNames.Bool, False),
    ("wind:gust_peak", Sdf.ValueTypeNames.Float, 3.0),
    ("wind:gust_duration", Sdf.ValueTypeNames.Float, 3.0),
    ("wind:seed", Sdf.ValueTypeNames.Int, 0),
    ("wind:show_arrow", Sdf.ValueTypeNames.Bool, False),
]


class WindBehavior(BehaviorScript):

    def on_init(self):
        # Give the prim any setting it doesn't have yet (like Unity filling in a new component's fields)
        for name, value_type, default in SETTINGS:
            if not self.prim.HasAttribute(name):
                self.prim.CreateAttribute(name, value_type).Set(default)

        # The output drones read: the current wind (east, north, up) in m/s
        if not self.prim.HasAttribute("wind:current"):
            self.prim.CreateAttribute("wind:current", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.0, 0.0, 0.0))

        self._field = None

    def on_play(self):
        self._field = self._make_field()

    def on_update(self, current_time, delta_time):
        if self._field is None:          # e.g. the file was saved during Play: on_play doesn't run again
            self._field = self._make_field()
        self._field.step(delta_time)
        wind = self._field.wind_at(None)
        self.prim.GetAttribute("wind:current").Set(Gf.Vec3f(*wind))

    def on_stop(self):
        self._field = None
        self.prim.GetAttribute("wind:current").Set(Gf.Vec3f(0.0, 0.0, 0.0))

    def _make_field(self):
        """A fresh WindField for this prim: new clock and new turbulence, using the prim's gust and seed settings."""
        gust_peak = self.prim.GetAttribute("wind:gust_peak").Get()
        gust_duration = self.prim.GetAttribute("wind:gust_duration").Get()
        seed = self.prim.GetAttribute("wind:seed").Get()
        return WindField(world=None, prim_path=str(self.prim_path), gust_peak=gust_peak,
                         gust_duration=gust_duration, turb_seed=seed)