"""
AIN Vehicle Testing Visualization Script
=========================================
Real-time visualization for testing Advanced Intersection Navigation (AIN) systems in vehicle.

Key Features:
- Receives ego velocity from vehicle via cosim_feedback (MSG2)
- Sends sim_ego_speed directly (no modification)
- Simulates multiple intersection scenarios
- Custom control over distance to intersections and time to next state
- UDP communication at 10 Hz (100 ms)
- Immediate update logic (no buffer)

Message Format:
- MSG1 (Sent): 23 doubles (184 bytes) - Vehicle states, intersection data
- MSG2 (Received): 4 doubles (32 bytes) - acc_state, dyno_mode_state, cosim_feedback, sim_time
"""

import socket
import struct
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider, RadioButtons
from collections import deque

# ============================================================================
# CONFIGURATION
# ============================================================================

# Network Configuration
AUTERA_IP = "192.168.140.10"   # Autera device IP
AUTERA_RX_PORT = 1024          # Port where Autera receives data (MSG1)
PYTHON_RX_PORT = 1025          # Port where Python receives data (MSG2)

# Message Formats (little-endian doubles)
MSG1_FORMAT = '<23d'  # Python to Autera: 23 doubles (184 bytes)
MSG2_FORMAT = '<4d'   # Autera to Python: 4 doubles (32 bytes)

# Simulation Parameters
TIMESTEP = 0.1                 # Simulation timestep (seconds) - 10 Hz

# Vehicle Dimensions
VEHICLE_LENGTH = 10            # meters (for visualization)
VEHICLE_WIDTH = 4              # meters (for visualization)

# Visualization Parameters
HISTORY_LENGTH = 100           # Number of timesteps to keep in history

# Light Phase Definitions
PHASE_COLORS = {
    0: 'red',
    1: '#00ff00',  # Green
    2: 'yellow',
    3: 'red',
    4: '#00ff00',
    5: 'yellow',
    6: 'gray'  # No light / default
}

PHASE_NAMES = {
    0: 'RED',
    1: 'GRN',
    2: 'YEL',
    3: 'RED',
    4: 'GRN',
    5: 'YEL',
    6: 'OFF'
}

# ============================================================================
# INTERSECTION SCENARIOS
# ============================================================================

SCENARIOS = {
    'Red Light Stop': {
        'ego_vel': 18.0,
        'int1': {'phase': 0, 'time': 40.0, 'distance': 250.0},
        'int2': {'phase': 1, 'time': 25.0, 'distance': 400.0},
        'int3': {'phase': 0, 'time': 35.0, 'distance': 800.0}
    },
    'GLOSA Approach': {
        'ego_vel': 18.0,
        'int1': {'phase': 0, 'time': 12.0, 'distance': 300.0},
        'int2': {'phase': 1, 'time': 30.0, 'distance': 450.0},
        'int3': {'phase': 0, 'time': 20.0, 'distance': 900.0}
    },
    'Green Cruise': {
        'ego_vel': 15.0,
        'int1': {'phase': 1, 'time': 30.0, 'distance': 200.0},
        'int2': {'phase': 1, 'time': 20.0, 'distance': 350.0},
        'int3': {'phase': 1, 'time': 25.0, 'distance': 750.0}
    },
    'Dilemma Pass': {
        'ego_vel': 22.0,
        'int1': {'phase': 2, 'time': 3.0, 'distance': 60.0},
        'int2': {'phase': 1, 'time': 15.0, 'distance': 350.0},
        'int3': {'phase': 0, 'time': 40.0, 'distance': 700.0}
    },
    'Dilemma Stop': {
        'ego_vel': 15.0,
        'int1': {'phase': 2, 'time': 3.0, 'distance': 100.0},
        'int2': {'phase': 1, 'time': 10.0, 'distance': 400.0},
        'int3': {'phase': 1, 'time': 5.0, 'distance': 850.0}
    },
    'Multi Red Wave': {
        'ego_vel': 20.0,
        'int1': {'phase': 0, 'time': 35.0, 'distance': 250.0},
        'int2': {'phase': 0, 'time': 30.0, 'distance': 450.0},
        'int3': {'phase': 0, 'time': 25.0, 'distance': 900.0}
    },
    'Green Wave': {
        'ego_vel': 20.0,
        'int1': {'phase': 0, 'time': 8.0, 'distance': 280.0},
        'int2': {'phase': 0, 'time': 20.0, 'distance': 500.0},
        'int3': {'phase': 0, 'time': 32.0, 'distance': 1000.0}
    },
    'Quick Succession': {
        'ego_vel': 18.0,
        'int1': {'phase': 1, 'time': 5.0, 'distance': 150.0},
        'int2': {'phase': 0, 'time': 15.0, 'distance': 200.0},
        'int3': {'phase': 1, 'time': 20.0, 'distance': 500.0}
    },
    'Mixed Lights': {
        'ego_vel': 17.0,
        'int1': {'phase': 2, 'time': 3.0, 'distance': 200.0},
        'int2': {'phase': 1, 'time': 25.0, 'distance': 380.0},
        'int3': {'phase': 0, 'time': 10.0, 'distance': 820.0}
    }
}

# ============================================================================
# AIN SIMULATION CLASS
# ============================================================================

class AINSimulation:
    """Manages the AIN simulation with real vehicle integration."""

    def __init__(self):
        # Simulation state
        self.sim_time = 0.0
        self.time_history = deque(maxlen=HISTORY_LENGTH)
        self.running = False

        # Ego vehicle state (received from vehicle)
        self.ego_vel = 15.0
        self.ego_accel = 0.0
        self.ego_x = 0.0

        # History for plotting
        self.vel_history = deque(maxlen=HISTORY_LENGTH)
        self.accel_history = deque(maxlen=HISTORY_LENGTH)

        # Intersection states
        self.int1_phase = 0
        self.int1_time = 20.0
        self.int1_distance = 200.0

        self.int2_phase = 1
        self.int2_time = 25.0
        self.int2_distance = 400.0

        self.int3_phase = 0
        self.int3_time = 30.0
        self.int3_distance = 800.0

        # Scenario tracking
        self.scenario = "Red Light Stop"

        # UDP sockets
        self.sock_send = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock_recv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock_recv.bind(('0.0.0.0', PYTHON_RX_PORT))
        self.sock_recv.setblocking(False)

        # Vehicle state tracking (from MSG2)
        self.acc_state = 0
        self.dyno_mode_state = 0
        self.cosim_feedback = 0.0
        self.received_sim_time = 0.0

        # Simulation mode tracking
        self.sim_state = 0
        self.sim_mode = 0
        self.dyno_mode_request = 0

        print(f"UDP Setup:")
        print(f"  Sending to Autera: {AUTERA_IP}:{AUTERA_RX_PORT}")
        print(f"  Receiving on all interfaces: 0.0.0.0:{PYTHON_RX_PORT}")
        print()
        print("AIN Vehicle Testing Configuration:")
        print(f"  Ego: Real vehicle (receives velocity from cosim_feedback)")
        print(f"  Intersections: 3 configurable traffic lights")

    def update_intersection_state_machine(self):
        """Update state machine for all 3 intersections."""
        # Intersection 1
        if self.int1_time <= 0:
            if self.int1_phase == 1:    # Green -> Yellow
                self.int1_phase = 2
                self.int1_time = 4.0
            elif self.int1_phase == 2:  # Yellow -> Red
                self.int1_phase = 0
                self.int1_time = 30.0
            elif self.int1_phase == 0:  # Red -> Green
                self.int1_phase = 1
                self.int1_time = 30.0

        # Intersection 2
        if self.int2_time <= 0:
            if self.int2_phase == 1:
                self.int2_phase = 2
                self.int2_time = 4.0
            elif self.int2_phase == 2:
                self.int2_phase = 0
                self.int2_time = 30.0
            elif self.int2_phase == 0:
                self.int2_phase = 1
                self.int2_time = 30.0

        # Intersection 3
        if self.int3_time <= 0:
            if self.int3_phase == 1:
                self.int3_phase = 2
                self.int3_time = 4.0
            elif self.int3_phase == 2:
                self.int3_phase = 0
                self.int3_time = 30.0
            elif self.int3_phase == 0:
                self.int3_phase = 1
                self.int3_time = 30.0

    def send_to_autera(self):
        """Send MSG1 to Autera device with intersection data."""
        # Convert time in seconds to deciseconds (ds) as per table
        time1_ds = self.int1_time * 10.0
        time2_ds = self.int2_time * 10.0
        time3_ds = self.int3_time * 10.0

        # Pack MSG1: 23 doubles (184 bytes)
        # Format from table:
        # [0] rel_distance_m (not used for AIN - default to 500)
        # [1] rel_speed_mps (not used - default to 0)
        # [2] sim_ego_speed_mps (IMPORTANT: use cosim_feedback directly)
        # [3] sim_state
        # [4] sim_mode
        # [5] dyno_mode_request
        # [6] sim_time
        # [7] accel_mps2_1 (not used - default to 0)
        # [8] rel_distance_m_2 (not used - default to 500)
        # [9] rel_speed_mps_2 (not used - default to 0)
        # [10] accel_mps2_2 (not used - default to 0)
        # [11] rel_speed_mps_3 (not used - default to 0)
        # [12] rel_distance_m_3 (not used - default to 500)
        # [13] accel_mps2_3 (not used - default to 0)
        # [14] time_next_phase_ds_1
        # [15] intersection_distance_m_1
        # [16] current_phase_1
        # [17] time_next_phase_ds_2
        # [18] intersection_distance_m_2
        # [19] current_phase_2
        # [20] time_next_phase_ds_3
        # [21] intersection_distance_m_3
        # [22] current_phase_3

        msg1 = struct.pack(MSG1_FORMAT,
                          500.0,                             # 0: rel_distance_m (unused)
                          0.0,                               # 1: rel_speed_mps (unused)
                          self.cosim_feedback,               # 2: sim_ego_speed_mps (FROM VEHICLE!)
                          float(self.sim_state),             # 3: sim_state
                          float(self.sim_mode),              # 4: sim_mode
                          float(self.dyno_mode_request),     # 5: dyno_mode_request
                          self.sim_time,                     # 6: sim_time
                          0.0,                               # 7: accel_mps2_1 (unused)
                          500.0,                             # 8: rel_distance_m_2 (unused)
                          0.0,                               # 9: rel_speed_mps_2 (unused)
                          0.0,                               # 10: accel_mps2_2 (unused)
                          0.0,                               # 11: rel_speed_mps_3 (unused)
                          500.0,                             # 12: rel_distance_m_3 (unused)
                          0.0,                               # 13: accel_mps2_3 (unused)
                          time1_ds,                          # 14: time_next_phase_ds_1
                          self.int1_distance,                # 15: intersection_distance_m_1
                          float(self.int1_phase),            # 16: current_phase_1
                          time2_ds,                          # 17: time_next_phase_ds_2
                          self.int2_distance,                # 18: intersection_distance_m_2
                          float(self.int2_phase),            # 19: current_phase_2
                          time3_ds,                          # 20: time_next_phase_ds_3
                          self.int3_distance,                # 21: intersection_distance_m_3
                          float(self.int3_phase))            # 22: current_phase_3

        self.sock_send.sendto(msg1, (AUTERA_IP, AUTERA_RX_PORT))

    def receive_from_autera(self):
        """Receive MSG2 from Autera device (immediate update, no buffer).

        Uses same logic as cacc_multi_vehicle_visualization - flushes buffer and uses LATEST message only.
        """
        # Read ALL pending messages, keep only the latest
        latest_data = None
        msgs_read = 0

        try:
            # Infinite loop - will exit via BlockingIOError when buffer is empty
            while True:
                data, _ = self.sock_recv.recvfrom(1024)
                if len(data) == 32:  # Valid MSG2 size (4 doubles)
                    latest_data = data
                    msgs_read += 1
        except BlockingIOError:
            # No more data in buffer - this is expected
            pass
        except Exception as e:
            print(f"[UDP] ERROR reading socket: {e}")

        # Process only the LATEST message
        if latest_data is not None:
            try:
                # Unpack MSG2: [acc_state, dyno_mode_state, cosim_feedback, sim_time]
                values = struct.unpack(MSG2_FORMAT, latest_data)
                self.acc_state = int(values[0])
                self.dyno_mode_state = int(values[1])
                self.cosim_feedback = values[2]  # Ego velocity from vehicle!
                self.received_sim_time = values[3]

                # Debug: Print received data every 10 timesteps
                if hasattr(self, '_debug_counter'):
                    self._debug_counter += 1
                else:
                    self._debug_counter = 0

                if self._debug_counter % 10 == 0:
                    flush_info = f" (flushed {msgs_read} msgs)" if msgs_read > 1 else ""
                    print(f"[UDP] Received: cosim_feedback={self.cosim_feedback:.4f} m/s | ACC state={self.acc_state}{flush_info}")

                return True

            except Exception as e:
                print(f"[UDP] ERROR unpacking data: {e}")
                return False

        return False

    def update_ego_vehicle(self):
        """Update ego vehicle using velocity from cosim_feedback (no modification)."""
        # IMPORTANT: Use cosim_feedback as velocity directly
        old_velocity = self.ego_vel
        self.ego_vel = self.cosim_feedback

        # Calculate acceleration from velocity change
        self.ego_accel = (self.ego_vel - old_velocity) / TIMESTEP

        # Update position based on current velocity
        distance_traveled = self.ego_vel * TIMESTEP
        self.ego_x += distance_traveled

        # Update distances to intersections
        self.int1_distance = max(0.0, self.int1_distance - distance_traveled)
        self.int2_distance = max(0.0, self.int2_distance - distance_traveled)
        self.int3_distance = max(0.0, self.int3_distance - distance_traveled)

        # Record history
        self.vel_history.append(self.ego_vel)
        self.accel_history.append(self.ego_accel)

    def step(self):
        """Execute one simulation timestep."""
        # Receive velocity from vehicle
        self.receive_from_autera()

        # Update ego vehicle with received velocity
        self.update_ego_vehicle()

        # Update intersection timers
        self.int1_time = max(0.0, self.int1_time - TIMESTEP)
        self.int2_time = max(0.0, self.int2_time - TIMESTEP)
        self.int3_time = max(0.0, self.int3_time - TIMESTEP)

        # Update intersection state machines
        self.update_intersection_state_machine()

        # Send data to Autera
        self.send_to_autera()

        # Update time
        self.time_history.append(self.sim_time)
        self.sim_time += TIMESTEP

    def load_scenario(self, scenario_name):
        """Load a predefined scenario."""
        if scenario_name not in SCENARIOS:
            return

        scenario = SCENARIOS[scenario_name]
        self.scenario = scenario_name

        # Load ego velocity (initial)
        self.ego_vel = scenario['ego_vel']

        # Load intersection 1
        self.int1_phase = scenario['int1']['phase']
        self.int1_time = scenario['int1']['time']
        self.int1_distance = scenario['int1']['distance']

        # Load intersection 2
        self.int2_phase = scenario['int2']['phase']
        self.int2_time = scenario['int2']['time']
        self.int2_distance = scenario['int2']['distance']

        # Load intersection 3
        self.int3_phase = scenario['int3']['phase']
        self.int3_time = scenario['int3']['time']
        self.int3_distance = scenario['int3']['distance']

        # Reset time
        self.sim_time = 0.0
        self.time_history.clear()
        self.vel_history.clear()
        self.accel_history.clear()
        self.ego_x = 0.0

        print(f"Loaded scenario: {scenario_name}")

# ============================================================================
# VISUALIZATION CLASS
# ============================================================================

class AINVisualizer:
    """Real-time visualization of the AIN testing."""

    def __init__(self, simulation):
        self.sim = simulation

        # Create figure
        self.fig = plt.figure(figsize=(14, 9), facecolor='#2e2e2e')
        plt.subplots_adjust(bottom=0.30, left=0.05, right=0.95, top=0.95)

        # Main road view
        self.ax = plt.subplot2grid((2, 1), (0, 0))
        self.ax.set_facecolor('#3e3e3e')
        self.ax.set_xlim(-50, 900)
        self.ax.set_ylim(-10, 30)
        self.ax.set_aspect('equal')
        self.ax.get_xaxis().set_visible(False)
        self.ax.get_yaxis().set_visible(False)

        # Velocity graph
        self.ax_vel = plt.subplot2grid((2, 1), (1, 0))
        self.ax_vel.set_facecolor('#3e3e3e')
        self.ax_vel.set_xlabel('Time (s)', color='white', fontsize=10)
        self.ax_vel.set_ylabel('Velocity (m/s)', color='white', fontsize=10)
        self.ax_vel.set_title('Ego Velocity', color='white', fontsize=12, fontweight='bold')
        self.ax_vel.grid(True, alpha=0.3, color='white')
        self.ax_vel.tick_params(colors='white')

        # Velocity line
        self.vel_line, = self.ax_vel.plot([], [], color='cyan', linewidth=2)
        self.ax_vel.set_ylim(0, 30)

        # Setup road view
        self.setup_road_view()

        # Add controls
        self.setup_controls()

        # Animation
        self.anim = None

    def setup_road_view(self):
        """Setup the road and vehicle visualization."""
        # Road
        self.road = patches.Rectangle((-100, 0), 1100, 10, color='#4d4d4d')
        self.ax.add_patch(self.road)

        # Lane line
        self.lane_line = self.ax.plot([-100, 1000], [5, 5], color='white', linestyle='--')[0]

        # Intersection 1
        self.int1_x = 300
        self.stop_line1 = self.ax.plot([self.int1_x, self.int1_x], [0, 10], color='white', linewidth=4)[0]
        self.light_box1 = patches.Rectangle((self.int1_x-5, 12), 10, 8, color='black')
        self.light_circ1 = patches.Circle((self.int1_x, 16), 3, color='red')
        self.light_text1 = self.ax.text(self.int1_x, 24, "0.0s", color='red', fontsize=10, ha='center', fontweight='bold')
        self.int_label1 = self.ax.text(self.int1_x, -2, "INT 1", color='white', fontsize=9, ha='center', fontweight='bold')

        # Intersection 2
        self.int2_x = 500
        self.stop_line2 = self.ax.plot([self.int2_x, self.int2_x], [0, 10], color='white', linewidth=4)[0]
        self.light_box2 = patches.Rectangle((self.int2_x-5, 12), 10, 8, color='black')
        self.light_circ2 = patches.Circle((self.int2_x, 16), 3, color='green')
        self.light_text2 = self.ax.text(self.int2_x, 24, "0.0s", color='green', fontsize=10, ha='center', fontweight='bold')
        self.int_label2 = self.ax.text(self.int2_x, -2, "INT 2", color='white', fontsize=9, ha='center', fontweight='bold')

        # Intersection 3
        self.int3_x = 800
        self.stop_line3 = self.ax.plot([self.int3_x, self.int3_x], [0, 10], color='white', linewidth=4)[0]
        self.light_box3 = patches.Rectangle((self.int3_x-5, 12), 10, 8, color='black')
        self.light_circ3 = patches.Circle((self.int3_x, 16), 3, color='red')
        self.light_text3 = self.ax.text(self.int3_x, 24, "0.0s", color='red', fontsize=10, ha='center', fontweight='bold')
        self.int_label3 = self.ax.text(self.int3_x, -2, "INT 3", color='white', fontsize=9, ha='center', fontweight='bold')

        # Vehicle
        self.car_body = patches.Rectangle((0, 1), VEHICLE_LENGTH, VEHICLE_WIDTH, color='cyan')
        self.headlight1 = patches.Rectangle((0, 1.5), 1, 1, color='yellow')
        self.headlight2 = patches.Rectangle((0, 3.5), 1, 1, color='yellow')
        self.hud_text = self.ax.text(0, -5, "0 mph", color='white', ha='center', fontsize=11, fontweight='bold')

        # Add patches
        self.ax.add_patch(self.light_box1)
        self.ax.add_patch(self.light_circ1)
        self.ax.add_patch(self.light_box2)
        self.ax.add_patch(self.light_circ2)
        self.ax.add_patch(self.light_box3)
        self.ax.add_patch(self.light_circ3)
        self.ax.add_patch(self.car_body)
        self.ax.add_patch(self.headlight1)
        self.ax.add_patch(self.headlight2)

        # Telemetry text
        self.telem_text = self.fig.text(0.02, 0.98, "Ready...", color='cyan', fontsize=9, family='monospace', va='top')

    def setup_controls(self):
        """Setup interactive controls."""
        # Scenario selection (radio buttons)
        num_scenarios = len(SCENARIOS)
        ax_radio = plt.axes([0.02, 0.02, 0.20, 0.22], facecolor='#2e2e2e')
        self.radio = RadioButtons(ax_radio, list(SCENARIOS.keys()), active=0, activecolor='cyan',
                                  radio_props={'s': [40]*num_scenarios})
        for label in self.radio.labels:
            label.set_color('white')
            label.set_fontsize(8)
        self.radio.on_clicked(self.load_scenario)

        # Start button
        ax_btn_start = plt.axes([0.35, 0.20, 0.15, 0.05])
        self.btn_start = Button(ax_btn_start, 'START', color='green', hovercolor='#008000')
        self.btn_start.on_clicked(self.toggle_sim)

        # Reset button
        ax_btn_reset = plt.axes([0.55, 0.20, 0.15, 0.05])
        self.btn_reset = Button(ax_btn_reset, 'RESET', color='#800000', hovercolor='#a00000')
        self.btn_reset.on_clicked(self.reset_sim)

        # Custom controls
        slider_width = 0.15
        slider_height = 0.03

        # Intersection 1 distance slider
        ax_dist1 = plt.axes([0.35, 0.14, slider_width, slider_height])
        self.dist1_slider = Slider(ax_dist1, 'Int1 Dist', 10, 500, valinit=200, valstep=10, color='red')
        self.dist1_slider.on_changed(self.update_int1_distance)

        # Intersection 1 time slider
        ax_time1 = plt.axes([0.35, 0.10, slider_width, slider_height])
        self.time1_slider = Slider(ax_time1, 'Int1 Time', 0, 60, valinit=20, valstep=1, color='red')
        self.time1_slider.on_changed(self.update_int1_time)

        # Intersection 2 distance slider
        ax_dist2 = plt.axes([0.55, 0.14, slider_width, slider_height])
        self.dist2_slider = Slider(ax_dist2, 'Int2 Dist', 10, 700, valinit=400, valstep=10, color='orange')
        self.dist2_slider.on_changed(self.update_int2_distance)

        # Intersection 2 time slider
        ax_time2 = plt.axes([0.55, 0.10, slider_width, slider_height])
        self.time2_slider = Slider(ax_time2, 'Int2 Time', 0, 60, valinit=25, valstep=1, color='orange')
        self.time2_slider.on_changed(self.update_int2_time)

        # Intersection 3 distance slider
        ax_dist3 = plt.axes([0.75, 0.14, slider_width, slider_height])
        self.dist3_slider = Slider(ax_dist3, 'Int3 Dist', 10, 1000, valinit=800, valstep=10, color='yellow')
        self.dist3_slider.on_changed(self.update_int3_distance)

        # Intersection 3 time slider
        ax_time3 = plt.axes([0.75, 0.10, slider_width, slider_height])
        self.time3_slider = Slider(ax_time3, 'Int3 Time', 0, 60, valinit=30, valstep=1, color='yellow')
        self.time3_slider.on_changed(self.update_int3_time)

    def update_int1_distance(self, val):
        """Update intersection 1 distance."""
        self.sim.int1_distance = val

    def update_int1_time(self, val):
        """Update intersection 1 time."""
        self.sim.int1_time = val

    def update_int2_distance(self, val):
        """Update intersection 2 distance."""
        self.sim.int2_distance = val

    def update_int2_time(self, val):
        """Update intersection 2 time."""
        self.sim.int2_time = val

    def update_int3_distance(self, val):
        """Update intersection 3 distance."""
        self.sim.int3_distance = val

    def update_int3_time(self, val):
        """Update intersection 3 time."""
        self.sim.int3_time = val

    def load_scenario(self, label):
        """Load a scenario."""
        self.sim.load_scenario(label)
        self.sim.running = False
        self.sim.sim_state = 0
        self.btn_start.label.set_text("START")

        # Update sliders to match scenario
        scenario = SCENARIOS[label]
        self.dist1_slider.set_val(scenario['int1']['distance'])
        self.time1_slider.set_val(scenario['int1']['time'])
        self.dist2_slider.set_val(scenario['int2']['distance'])
        self.time2_slider.set_val(scenario['int2']['time'])
        self.dist3_slider.set_val(scenario['int3']['distance'])
        self.time3_slider.set_val(scenario['int3']['time'])

    def toggle_sim(self, event):
        """Toggle simulation running state."""
        self.sim.running = not self.sim.running
        self.sim.sim_state = 1 if self.sim.running else 0
        self.btn_start.label.set_text("PAUSE" if self.sim.running else "RESUME")

    def reset_sim(self, event):
        """Reset simulation."""
        self.load_scenario(self.radio.value_selected)

    def update_visualization(self, frame):
        """Update visualization for each frame."""
        if self.sim.running:
            self.sim.step()

            # Check if passed all intersections
            if self.sim.int3_distance < -50:
                self.sim.running = False
                self.sim.sim_state = 0
                self.btn_start.label.set_text("FINISHED")

        # Calculate car position
        car_x = self.int1_x - self.sim.int1_distance - VEHICLE_LENGTH

        # Update vehicle
        self.car_body.set_x(car_x)
        self.headlight1.set_x(car_x + VEHICLE_LENGTH - 1)
        self.headlight2.set_x(car_x + VEHICLE_LENGTH - 1)
        self.hud_text.set_position((car_x + VEHICLE_LENGTH/2, -5))
        self.hud_text.set_text(f"{self.sim.ego_vel*2.237:.0f} mph")

        # Update intersection positions and lights
        actual_int1_x = car_x + VEHICLE_LENGTH + self.sim.int1_distance
        actual_int2_x = car_x + VEHICLE_LENGTH + self.sim.int2_distance
        actual_int3_x = car_x + VEHICLE_LENGTH + self.sim.int3_distance

        # Intersection 1
        self.stop_line1.set_data([actual_int1_x, actual_int1_x], [0, 10])
        self.light_box1.set_x(actual_int1_x - 5)
        self.light_circ1.set_center((actual_int1_x, 16))
        color1 = PHASE_COLORS.get(self.sim.int1_phase, 'gray')
        self.light_circ1.set_color(color1)
        self.light_text1.set_position((actual_int1_x, 24))
        self.light_text1.set_text(f"{self.sim.int1_time:.1f}s")
        self.light_text1.set_color(color1)
        self.int_label1.set_position((actual_int1_x, -2))

        # Intersection 2
        self.stop_line2.set_data([actual_int2_x, actual_int2_x], [0, 10])
        self.light_box2.set_x(actual_int2_x - 5)
        self.light_circ2.set_center((actual_int2_x, 16))
        color2 = PHASE_COLORS.get(self.sim.int2_phase, 'gray')
        self.light_circ2.set_color(color2)
        self.light_text2.set_position((actual_int2_x, 24))
        self.light_text2.set_text(f"{self.sim.int2_time:.1f}s")
        self.light_text2.set_color(color2)
        self.int_label2.set_position((actual_int2_x, -2))

        # Intersection 3
        self.stop_line3.set_data([actual_int3_x, actual_int3_x], [0, 10])
        self.light_box3.set_x(actual_int3_x - 5)
        self.light_circ3.set_center((actual_int3_x, 16))
        color3 = PHASE_COLORS.get(self.sim.int3_phase, 'gray')
        self.light_circ3.set_color(color3)
        self.light_text3.set_position((actual_int3_x, 24))
        self.light_text3.set_text(f"{self.sim.int3_time:.1f}s")
        self.light_text3.set_color(color3)
        self.int_label3.set_position((actual_int3_x, -2))

        # Auto-scroll view
        view_center = car_x + VEHICLE_LENGTH/2
        view_width = 450
        self.ax.set_xlim(view_center - view_width/2, view_center + view_width/2)

        # Update velocity plot
        if len(self.sim.time_history) > 0:
            time_array = np.array(self.sim.time_history)
            vel_array = np.array(self.sim.vel_history)
            self.vel_line.set_data(time_array, vel_array)
            self.ax_vel.set_xlim(max(0, time_array[-1] - 20), time_array[-1] + 1)

        # Update telemetry
        status = "Running" if self.sim.running else "Paused"
        self.telem_text.set_text(
            f"STATUS: {status} | SCENARIO: {self.sim.scenario}\n"
            f"Velocity: {self.sim.ego_vel:.1f} m/s ({self.sim.ego_vel*2.237:.0f} mph) | "
            f"ACC State: {self.sim.acc_state} | Dyno Mode: {self.sim.dyno_mode_state}\n\n"
            f"INT 1: {self.sim.int1_distance:.0f}m | State: {PHASE_NAMES[self.sim.int1_phase]} | Time: {self.sim.int1_time:.1f}s\n"
            f"INT 2: {self.sim.int2_distance:.0f}m | State: {PHASE_NAMES[self.sim.int2_phase]} | Time: {self.sim.int2_time:.1f}s\n"
            f"INT 3: {self.sim.int3_distance:.0f}m | State: {PHASE_NAMES[self.sim.int3_phase]} | Time: {self.sim.int3_time:.1f}s"
        )

        self.fig.canvas.draw_idle()

    def start(self):
        """Start the visualization animation."""
        self.anim = FuncAnimation(self.fig, self.update_visualization,
                                 interval=int(TIMESTEP * 1000),
                                 blit=False, cache_frame_data=False)
        plt.show()

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    print("=" * 70)
    print("AIN Vehicle Testing Visualization")
    print("=" * 70)
    print()
    print("INSTRUCTIONS:")
    print("1. Ensure Autera device is connected and configured for UDP")
    print(f"2. Device should send MSG2 to: {PYTHON_RX_PORT}")
    print(f"3. Device will receive MSG1 from: {AUTERA_RX_PORT}")
    print("4. Select a scenario from the radio buttons")
    print("5. Click START to begin testing")
    print("6. Use sliders to adjust intersection distances and times")
    print()
    print("SCENARIOS:")
    for scenario_name in SCENARIOS.keys():
        print(f"  - {scenario_name}")
    print()
    print("NOTE: Ego velocity is received from vehicle via cosim_feedback")
    print()
    print("=" * 70)
    print()

    # Create simulation and visualizer
    simulation = AINSimulation()
    simulation.load_scenario('Red Light Stop')
    visualizer = AINVisualizer(simulation)

    # Start visualization
    visualizer.start()

if __name__ == "__main__":
    main()
