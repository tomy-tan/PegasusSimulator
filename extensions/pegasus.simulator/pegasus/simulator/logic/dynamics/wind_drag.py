import numpy as np
from pegasus.simulator.logic.dynamics.drag import Drag
from pegasus.simulator.logic.state import State
from scipy.spatial.transform import Rotation


class WindDrag(Drag):
    """Linear drag from the drone's motion relative to the air. The wind comes from a WindField (none = still air)."""

    def __init__(self, drag_coefficients=[0.0, 0.0, 0.0], wind_field=None):
        super().__init__()
        self._drag_coefficients = np.diag(drag_coefficients)
        self._drag_force = np.zeros(3)
        self._field = wind_field
        self._time = 0.0                 # this drone's clock, for the prints
        self._print_timer = 0.0

        # Wind arrow above the drone (screen only), switched by the Wind object's show_arrow checkbox
        self._draw = None
        if wind_field is not None:
            from isaacsim.util.debug_draw import _debug_draw
            self._draw = _debug_draw.acquire_debug_draw_interface()
        self._arrow_timer = 0.0
        self._arrow_shown = False

    @property
    def drag(self):
        return self._drag_force

    def update(self, state: State, dt: float):
        self._time += dt

        # The wind where the drone is (still air if there's no wind field)
        wind = self._field.wind_at(state.position) if self._field is not None else np.zeros(3)

        # Wind arrow: redraw it 10 times a second while the checkbox is on; clear it once when it goes off
        self._arrow_timer += dt
        if self._draw is not None:
            if self._field.show_arrow and self._arrow_timer >= 0.1:
                self._arrow_timer = 0.0
                self._draw_wind_arrow(state.position, wind)
                self._arrow_shown = True
            elif not self._field.show_arrow and self._arrow_shown:
                self._draw.clear_lines()
                self._arrow_shown = False

        # Drone's velocity relative to the ground, in the drone's axes (forward, left, up)
        body_vel = state.linear_body_velocity

        # Wind's velocity relative to the ground, turned from world axes into the drone's axes
        wind_body = Rotation.from_quat(state.attitude).inv().apply(wind)

        # Drone's velocity relative to the air, in the drone's axes: what drag depends on
        air_velocity = body_vel - wind_body

        self._drag_force = -np.dot(self._drag_coefficients, air_velocity)

        self._print_timer += dt
        if self._print_timer >= 0.25:
            # True attitude from the simulator (FLU axes: positive pitch = nose down)
            yaw, pitch, roll = Rotation.from_quat(state.attitude).as_euler("ZYX", degrees=True)
            print(f"t: {self._time:.2f} s  wind: {np.round(wind, 2)}  air velocity: {np.round(air_velocity, 2)}  drag: {np.round(self._drag_force, 2)} N  true pitch: {pitch:.2f} deg")
            self._print_timer = 0.0

        return self._drag_force

    def _draw_wind_arrow(self, position, wind):
        """Draw the current wind as an arrow 1 m above the drone, 0.2 m long per m/s of wind."""
        self._draw.clear_lines()
        speed = np.linalg.norm(wind)
        if speed < 0.1:
            return
        start = np.array(position) + np.array([0.0, 0.0, 1.0])
        end = start + 0.2 * wind                      # points where the air is going
        d = wind / speed                              # direction of length 1
        side = np.array([-d[1], d[0], 0.0])           # sideways, level with the ground
        head = 0.3 * 0.2 * speed                      # arrowhead is 30% of the arrow
        tip1 = end - head * d + 0.5 * head * side
        tip2 = end - head * d - 0.5 * head * side
        color = (0.0, 0.8, 1.0, 1.0)                  # light blue (red, green, blue, opacity)
        self._draw.draw_lines([tuple(start), tuple(end), tuple(end)],
                              [tuple(end), tuple(tip1), tuple(tip2)],
                              [color] * 3, [4.0] * 3)