"""
The wind component: the settings a wind prim has, and helpers to add, find and save them.
The editor's + Add > Pegasus > Wind entry, WindSystem and the save button all use this file.
"""
from pxr import Gf, Sdf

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
    ("wind:save_now", Sdf.ValueTypeNames.Bool, False),     # tick during a run to save the settings into the level file
]

# What the save button writes into the level file: the real settings, not the one-shot buttons or wind:current
SAVED = ["wind:enabled", "wind:speed", "wind:from_deg", "wind:turbulence",
         "wind:gust_peak", "wind:gust_duration", "wind:seed", "wind:show_arrow"]


def add_wind_component(prim):
    """Give the prim every wind setting it doesn't have yet, plus wind:current (like Unity's Add Component)."""
    for name, value_type, default in SETTINGS:
        if not prim.HasAttribute(name):
            prim.CreateAttribute(name, value_type).Set(default)

    # The output drones read: the current wind (east, north, up) in m/s
    if not prim.HasAttribute("wind:current"):
        prim.CreateAttribute("wind:current", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.0, 0.0, 0.0))


def find_wind_prims(stage):
    """Every prim in the stage that is a wind component, i.e. has wind:speed."""
    wind_prims = []
    for prim in stage.Traverse():      # every prim in the stage, including ones loaded from level files
        if prim.HasAttribute("wind:speed"):
            wind_prims.append(prim)
    return wind_prims


def save_settings_to_level(prim):
    """Write the prim's current settings into the level file it comes from, and save that file."""
    value_types = {name: value_type for name, value_type, _ in SETTINGS}
    for spec in prim.GetPrimStack():        # every layer with something to say about this prim, strongest first
        layer = spec.layer
        if layer.anonymous:                      # the simulation's own in-memory layers: not a file
            continue
        for name in SAVED:
            value = prim.GetAttribute(name).Get()      # the value you see now, including this run's changes
            # spec.path is the prim's path inside the file (e.g. /World/Wind), not in the simulation
            attr_spec = layer.GetAttributeAtPath(spec.path.AppendProperty(name))
            if attr_spec is None:                # the file doesn't have this setting yet (e.g. an older scene)
                attr_spec = Sdf.AttributeSpec(spec, name, value_types[name], Sdf.VariabilityVarying, True)
            attr_spec.default = value
        if layer.Save():
            print(f"WIND: settings saved to {layer.realPath}")
        else:
            print(f"WIND: could not save {layer.realPath}")
        return
    print("WIND: no level file found to save to")