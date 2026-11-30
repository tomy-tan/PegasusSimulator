"""
The scene's wind: steady wind, 1-cosine gusts and Dryden turbulence, set from the /World/Wind object.
Drones ask for it with wind_at(position); see WindDrag.
"""
import numpy as np
import omni.usd
from pxr import Sdf

def dryden_low_altitude(w20, h_ft):
    """Turbulence settings from the MIL-F-8785C low-altitude formulas.

    w20: wind speed 20 ft above ground (m/s), also used as the steady wind speed
    h_ft: hover height above ground (ft)
    Returns (turb_sigma, turb_tau), one value each for east-west, north-south, up.
    """
    if w20 <= 0.0:
        return [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]   # no wind, no turbulence
    k = 0.177 + 0.000823 * h_ft
    sigma_w = 0.1 * w20
    sigma_uv = sigma_w / k**0.4
    L_w = h_ft * 0.3048
    L_uv = h_ft / k**1.2 * 0.3048
    return [sigma_uv, sigma_uv, sigma_w], [L_uv / w20, L_uv / w20, L_w / w20]

class WindField:

    def __init__(self, world=None, prim_path="/World/Wind", speed=0.0, from_deg=0.0, turbulence=False,
                 show_arrow=False, gust_peak=0.0, gust_duration=3.0, turb_seed=0, h_ft=8.2):

        # Settings that aren't on the Wind object
        self._gust_peak = gust_peak
        self._gust_duration = gust_duration
        self._h_ft = h_ft

        # Wind state (from WindDrag.__init__)
        self._time = 0.0
        self._steady_wind = np.zeros(3)
        self._gust_start = -np.inf         # no gust until the button is pressed
        self._gust_direction = np.zeros(3)
        self._turb_sigma = np.zeros(3)
        self._turb_tau = np.ones(3)
        self._rng = np.random.default_rng(turb_seed)
        self._turb = np.zeros(3)
        self._wind_on = True
        self._show_arrow = show_arrow
        self._wind = np.zeros(3)           # the current wind: what drones ask for

        # The Wind object: create it with these starting values if it isn't in the stage yet
        stage = world.stage if world is not None else omni.usd.get_context().get_stage()
        self._prim = stage.GetPrimAtPath(prim_path)
        if not self._prim.IsValid():
            self._prim = stage.DefinePrim(prim_path, "Xform") 
            self._prim.CreateAttribute("wind:speed", Sdf.ValueTypeNames.Float).Set(speed)
            self._prim.CreateAttribute("wind:from_deg", Sdf.ValueTypeNames.Float).Set(from_deg)
            self._prim.CreateAttribute("wind:turbulence", Sdf.ValueTypeNames.Bool).Set(turbulence)
            self._prim.CreateAttribute("wind:gust_now", Sdf.ValueTypeNames.Bool).Set(False)
            self._prim.CreateAttribute("wind:enabled", Sdf.ValueTypeNames.Bool).Set(True)
            self._prim.CreateAttribute("wind:show_arrow", Sdf.ValueTypeNames.Bool).Set(show_arrow)

        self._read_timer = 0.0
        self._last_settings = None

        self._read_wind_settings()         # take the starting settings now

        # From code: update once per physics step (like Unity's FixedUpdate).
        # Without a world, whoever owns the field calls step() (WindBehavior does it every frame).
        if world is not None:
            world.add_physics_callback("wind_field", self.step)

    def wind_at(self, position):
        """Current wind (east, north, up) in m/s. position isn't used yet: it's for wind that varies by place."""
        return self._wind

    @property
    def show_arrow(self):
        return self._show_arrow

    def step(self, dt):
        """Advance the wind by dt seconds."""
        # Read the Wind object's settings 10 times a second
        self._read_timer += dt
        if self._read_timer >= 0.1:
            self._read_timer = 0.0
            self._read_wind_settings()

        self._time += dt

        # 1-cosine gust, started by the panel button
        if self._gust_start <= self._time <= self._gust_start + self._gust_duration:
            gust_speed = ((1 - np.cos(2 * np.pi * (self._time - self._gust_start) / self._gust_duration)) / 2) * self._gust_peak
        else:
            gust_speed = 0.0

        # Turbulence: filtered noise, one value per world axis (east, north, up)
        a = np.exp(-dt / self._turb_tau)
        b = self._turb_sigma * np.sqrt(1 - a**2)
        self._turb = a * self._turb + b * self._rng.standard_normal(3)

        wind = self._steady_wind + gust_speed * self._gust_direction + self._turb
        if not self._wind_on:
            wind = np.zeros(3)    # wind switched off
        self._wind = wind


    def _read_wind_settings(self):
        """Read the Wind object's attributes and apply any changes."""
        speed = self._prim.GetAttribute("wind:speed").Get()
        from_deg = self._prim.GetAttribute("wind:from_deg").Get()
        turbulence = self._prim.GetAttribute("wind:turbulence").Get()

        settings = (speed, from_deg, turbulence)
        if settings != self._last_settings:
            self._last_settings = settings
            # Compass angles go clockwise from north, so east uses sin and north uses cos
            towards = np.radians(from_deg + 180.0)
            self._steady_wind = np.array([speed * np.sin(towards), speed * np.cos(towards), 0.0])
            if speed > 0.0:
                self._gust_direction = self._steady_wind / speed
            if turbulence:
                sigma, tau = dryden_low_altitude(speed, h_ft=self._h_ft)
            else:
                sigma, tau = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
            self._turb_sigma, self._turb_tau = np.array(sigma), np.array(tau)
            print(f"t: {self._time:.2f} s  WIND SETTINGS: {speed} m/s from {from_deg} deg, turbulence {turbulence}")

        if self._prim.GetAttribute("wind:gust_now").Get():
            self._gust_start = self._time
            self._prim.GetAttribute("wind:gust_now").Set(False)
            print(f"t: {self._time:.2f} s  GUST started")

        # Only remember the arrow setting: WindDrag draws the arrow (and clears it when this goes off)
        show_attr = self._prim.GetAttribute("wind:show_arrow")
        if show_attr.IsValid():
            self._show_arrow = show_attr.Get()

        enable_attr = self._prim.GetAttribute("wind:enabled")
        if enable_attr.IsValid():
            enabled = enable_attr.Get()
            if enabled != self._wind_on:
                self._wind_on = enabled
                print(f"t: {self._time:.2f} s  WIND {'ON' if enabled else 'OFF'}")

class PrimWindSource:
    """Reads the wind a WindBehavior publishes on a prim (wind:current), for WindDrag."""

    def __init__(self, prim_path="/World/Wind"):
        self._prim_path = prim_path

    def _prim(self):
        return omni.usd.get_context().get_stage().GetPrimAtPath(self._prim_path)

    def wind_at(self, position):
        prim = self._prim()
        if not prim.IsValid() or not prim.HasAttribute("wind:current"):
            return np.zeros(3)           # no wind component (yet): still air
        return np.array(prim.GetAttribute("wind:current").Get())

    @property
    def show_arrow(self):
        prim = self._prim()
        if not prim.IsValid() or not prim.HasAttribute("wind:show_arrow"):
            return False
        return prim.GetAttribute("wind:show_arrow").Get()