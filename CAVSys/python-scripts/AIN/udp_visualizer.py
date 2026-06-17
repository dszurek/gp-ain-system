import socket
import struct
import time
import math
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.widgets import Button, RadioButtons

# --- CONFIGURATION ---
UDP_IP_SEND = "127.0.0.1"
UDP_PORT_SEND = 1024  # Send TO Simulink
UDP_PORT_RECV = 1025  # Receive FROM Simulink
DT = 0.05             # Time step

# Message Formats (little-endian doubles)
MSG1_FORMAT = '<10d'  # Python to Simulink: 10 doubles
MSG2_FORMAT = '<1d'   # Simulink to Python: 1 double (AccelCmd)

class SimState:
    def __init__(self):
        self.running = False
        self.t = 0
        self.vel = 15.0
        self.accel_cmd = 0.0
        self.mode = 0         # 0=Stop, 1=Cruise, 3=Accel
        self.scenario_desc = "Ready"

        # Intersection 1 (nearest)
        self.int1_state = 0
        self.int1_time = 20.0
        self.int1_dist = 200.0

        # Intersection 2
        self.int2_state = 1
        self.int2_time = 25.0
        self.int2_dist = 400.0

        # Intersection 3 (farthest)
        self.int3_state = 0
        self.int3_time = 30.0
        self.int3_dist = 800.0

sim_state = SimState()

# --- UDP SETUP ---
try:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # Attempt to allow port reuse (helps if previous instance didn't close clean)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", UDP_PORT_RECV))
    sock.setblocking(False)
    print(f"UDP Listening on port {UDP_PORT_RECV}...")
    print(f"Sending to {UDP_IP_SEND}:{UDP_PORT_SEND}")
except OSError as e:
    print(f"\n[ERROR] Port {UDP_PORT_RECV} is currently in use.")
    print("Possible causes:")
    print("1. An old instance of this script is still running (check background processes).")
    print("2. Simulink is already bound to this port (check UDP Receive block settings).")
    print("3. Another application is using this port.")
    print("\nAttempting to close socket and exit...")
    try:
        sock.close()
    except:
        pass
    sys.exit(1)

# --- SCENARIOS ---
# Format: {'dist': distance to int1, 'vel': velocity,
#          'int1': [state, time], 'int2': [state, time, distance], 'int3': [state, time, distance]}
# Light states: 0=Red, 1=Green, 2=Yellow
SCENARIOS = {
    'Red Light Stop': {
        'dist': 250, 'vel': 18,
        'int1': [0, 40],      # Red, 40s remaining
        'int2': [1, 25, 400], # Green, 25s remaining, 400m ahead
        'int3': [0, 35, 800]  # Red, 35s remaining, 800m ahead
    },
    'GLOSA Approach': {
        'dist': 300, 'vel': 18,
        'int1': [0, 12],      # Red, 12s remaining (should arrive on green)
        'int2': [1, 30, 450], # Green, 30s remaining
        'int3': [0, 20, 900]  # Red, 20s remaining
    },
    'Green Cruise': {
        'dist': 200, 'vel': 15,
        'int1': [1, 30],      # Green, 30s remaining
        'int2': [1, 20, 350], # Green, 20s remaining
        'int3': [1, 25, 750]  # Green, 25s remaining (green wave)
    },
    'Dilemma Pass': {
        'dist': 60, 'vel': 22,
        'int1': [2, 3],       # Yellow, 3s remaining
        'int2': [1, 15, 350], # Green, 15s remaining
        'int3': [0, 40, 700]  # Red, 40s remaining
    },
    'Dilemma Stop': {
        'dist': 100, 'vel': 15,
        'int1': [2, 3],       # Yellow, 3s remaining
        'int2': [1, 10, 400], # Green, 10s remaining
        'int3': [1, 5, 850]   # Green, 5s remaining
    },
    'Multi Red Wave': {
        'dist': 250, 'vel': 20,
        'int1': [0, 35],      # Red, 35s remaining
        'int2': [0, 30, 450], # Red, 30s remaining (bad coordination)
        'int3': [0, 25, 900]  # Red, 25s remaining
    },
    'Green Wave': {
        'dist': 280, 'vel': 20,
        'int1': [0, 8],       # Red, 8s remaining (timed for green wave)
        'int2': [0, 20, 500], # Red, 20s remaining
        'int3': [0, 32, 1000] # Red, 32s remaining
    },
    'Quick Succession': {
        'dist': 150, 'vel': 18,
        'int1': [1, 5],       # Green, 5s remaining
        'int2': [0, 15, 200], # Red, 15s remaining (close spacing)
        'int3': [1, 20, 500]  # Green, 20s remaining
    },
    'Mixed Lights': {
        'dist': 200, 'vel': 17,
        'int1': [2, 3],       # Yellow, 3s remaining
        'int2': [1, 25, 380], # Green, 25s remaining
        'int3': [0, 10, 820]  # Red, 10s remaining
    },
}

def load_scenario(label):
    s = SCENARIOS[label]
    sim_state.vel = float(s['vel'])
    sim_state.scenario_desc = label

    # Load Intersection 1 (nearest)
    sim_state.int1_state = int(s['int1'][0])
    sim_state.int1_time = float(s['int1'][1])
    sim_state.int1_dist = float(s['dist'])

    # Load Intersection 2
    sim_state.int2_state = int(s['int2'][0])
    sim_state.int2_time = float(s['int2'][1])
    sim_state.int2_dist = float(s['int2'][2])

    # Load Intersection 3
    sim_state.int3_state = int(s['int3'][0])
    sim_state.int3_time = float(s['int3'][1])
    sim_state.int3_dist = float(s['int3'][2])

    sim_state.t = 0
    sim_state.accel_cmd = 0
    sim_state.running = False
    btn_start.label.set_text("START")
    update_plot()

def toggle_sim(event):
    sim_state.running = not sim_state.running
    btn_start.label.set_text("PAUSE" if sim_state.running else "RESUME")

def reset_sim(event):
    load_scenario(radio.value_selected)

# --- VISUALIZATION SETUP ---
fig, ax = plt.subplots(figsize=(14, 7), facecolor='#2e2e2e')
plt.subplots_adjust(bottom=0.25, left=0.05, right=0.95)
ax.set_facecolor('#3e3e3e')
ax.set_xlim(-50, 900)
ax.set_ylim(-10, 30)
ax.set_aspect('equal')
ax.get_xaxis().set_visible(False)
ax.get_yaxis().set_visible(False)

# Graphic Elements
road = patches.Rectangle((-100, 0), 1100, 10, color='#4d4d4d')
lane_line = ax.plot([-100, 1000], [5, 5], color='white', linestyle='--')[0]

# Intersection 1 (nearest)
int1_x = 300
stop_line1 = ax.plot([int1_x, int1_x], [0, 10], color='white', linewidth=4)[0]
light_box1 = patches.Rectangle((int1_x-5, 12), 10, 8, color='black')
light_circ1 = patches.Circle((int1_x, 16), 3, color='red')
light_text1 = ax.text(int1_x, 24, "0.0s", color='red', fontsize=10, ha='center', fontweight='bold')
int_label1 = ax.text(int1_x, -2, "INT 1", color='white', fontsize=9, ha='center', fontweight='bold')

# Intersection 2
int2_x = 500
stop_line2 = ax.plot([int2_x, int2_x], [0, 10], color='white', linewidth=4)[0]
light_box2 = patches.Rectangle((int2_x-5, 12), 10, 8, color='black')
light_circ2 = patches.Circle((int2_x, 16), 3, color='green')
light_text2 = ax.text(int2_x, 24, "0.0s", color='green', fontsize=10, ha='center', fontweight='bold')
int_label2 = ax.text(int2_x, -2, "INT 2", color='white', fontsize=9, ha='center', fontweight='bold')

# Intersection 3 (farthest)
int3_x = 800
stop_line3 = ax.plot([int3_x, int3_x], [0, 10], color='white', linewidth=4)[0]
light_box3 = patches.Rectangle((int3_x-5, 12), 10, 8, color='black')
light_circ3 = patches.Circle((int3_x, 16), 3, color='red')
light_text3 = ax.text(int3_x, 24, "0.0s", color='red', fontsize=10, ha='center', fontweight='bold')
int_label3 = ax.text(int3_x, -2, "INT 3", color='white', fontsize=9, ha='center', fontweight='bold')

# Vehicle
car_body = patches.Rectangle((0, 1), 10, 4, color='cyan')
headlight1 = patches.Rectangle((0, 1.5), 1, 1, color='yellow')
headlight2 = patches.Rectangle((0, 3.5), 1, 1, color='yellow')
hud_text = ax.text(0, -5, "0 mph", color='white', ha='center', fontsize=11, fontweight='bold')

telem_text = fig.text(0.02, 0.98, "Ready...", color='cyan', fontsize=9, family='monospace', va='top')

# Add all patches
ax.add_patch(road)
ax.add_patch(light_box1)
ax.add_patch(light_circ1)
ax.add_patch(light_box2)
ax.add_patch(light_circ2)
ax.add_patch(light_box3)
ax.add_patch(light_circ3)
ax.add_patch(car_body)
ax.add_patch(headlight1)
ax.add_patch(headlight2)

# Widgets
num_scenarios = len(SCENARIOS)
ax_radio = plt.axes([0.02, 0.02, 0.20, 0.20], facecolor='#2e2e2e')
radio = RadioButtons(ax_radio, list(SCENARIOS.keys()), active=0, activecolor='cyan',
                     radio_props={'s': [40]*num_scenarios})
for label in radio.labels:
    label.set_color('white')
    label.set_fontsize(8)
radio.on_clicked(load_scenario)

ax_btn_start = plt.axes([0.35, 0.15, 0.15, 0.08])
btn_start = Button(ax_btn_start, 'START', color='green', hovercolor='#008000')
btn_start.on_clicked(toggle_sim)

ax_btn_reset = plt.axes([0.55, 0.15, 0.15, 0.08])
btn_reset = Button(ax_btn_reset, 'RESET', color='#800000', hovercolor='#a00000')
btn_reset.on_clicked(reset_sim)

def update_light_state_machine():
    """Update state machine for all 3 intersections."""
    # Intersection 1
    if sim_state.int1_time <= 0:
        if sim_state.int1_state == 1:    # Green -> Yellow
            sim_state.int1_state = 2
            sim_state.int1_time = 4.0
        elif sim_state.int1_state == 2:  # Yellow -> Red
            sim_state.int1_state = 0
            sim_state.int1_time = 30.0
        elif sim_state.int1_state == 0:  # Red -> Green
            sim_state.int1_state = 1
            sim_state.int1_time = 30.0

    # Intersection 2
    if sim_state.int2_time <= 0:
        if sim_state.int2_state == 1:    # Green -> Yellow
            sim_state.int2_state = 2
            sim_state.int2_time = 4.0
        elif sim_state.int2_state == 2:  # Yellow -> Red
            sim_state.int2_state = 0
            sim_state.int2_time = 30.0
        elif sim_state.int2_state == 0:  # Red -> Green
            sim_state.int2_state = 1
            sim_state.int2_time = 30.0

    # Intersection 3
    if sim_state.int3_time <= 0:
        if sim_state.int3_state == 1:    # Green -> Yellow
            sim_state.int3_state = 2
            sim_state.int3_time = 4.0
        elif sim_state.int3_state == 2:  # Yellow -> Red
            sim_state.int3_state = 0
            sim_state.int3_time = 30.0
        elif sim_state.int3_state == 0:  # Red -> Green
            sim_state.int3_state = 1
            sim_state.int3_time = 30.0

def update_plot():
    """Update visualization with all 3 intersections."""
    car_len = 10
    # Car is positioned relative to Intersection 1
    car_x = int1_x - sim_state.int1_dist - car_len

    # Calculate actual intersection positions based on distance from car
    actual_int1_x = car_x + car_len + sim_state.int1_dist
    actual_int2_x = car_x + car_len + sim_state.int2_dist
    actual_int3_x = car_x + car_len + sim_state.int3_dist

    # Update Car Position
    car_body.set_x(car_x)
    headlight1.set_x(car_x + car_len - 1)
    headlight2.set_x(car_x + car_len - 1)
    hud_text.set_position((car_x + car_len/2, -5))
    # Convert m/s to mph: 1 m/s = 2.237 mph
    hud_text.set_text(f"{sim_state.vel*2.237:.0f} mph")

    # Color Coding
    if sim_state.accel_cmd < -0.5:
        car_body.set_color('#ff4d4d') # Braking
    elif sim_state.accel_cmd > 0.5:
        car_body.set_color('#ffab40') # Accel
    elif abs(sim_state.accel_cmd) < 0.5 and sim_state.vel > 1:
        car_body.set_color('#4dff4d') # Cruise
    else:
        car_body.set_color('#ff4d4d') # Stopped

    # Update Intersection 1 Position and Light
    colors = {0: 'red', 1: '#00ff00', 2: 'yellow'}
    stop_line1.set_data([actual_int1_x, actual_int1_x], [0, 10])
    light_box1.set_x(actual_int1_x - 5)
    light_circ1.set_center((actual_int1_x, 16))
    c1 = colors.get(sim_state.int1_state, 'gray')
    light_circ1.set_color(c1)
    light_circ1.set_edgecolor(c1)
    light_text1.set_position((actual_int1_x, 24))
    light_text1.set_text(f"{sim_state.int1_time:.1f}s")
    light_text1.set_color(c1)
    int_label1.set_position((actual_int1_x, -2))

    # Update Intersection 2 Position and Light
    stop_line2.set_data([actual_int2_x, actual_int2_x], [0, 10])
    light_box2.set_x(actual_int2_x - 5)
    light_circ2.set_center((actual_int2_x, 16))
    c2 = colors.get(sim_state.int2_state, 'gray')
    light_circ2.set_color(c2)
    light_circ2.set_edgecolor(c2)
    light_text2.set_position((actual_int2_x, 24))
    light_text2.set_text(f"{sim_state.int2_time:.1f}s")
    light_text2.set_color(c2)
    int_label2.set_position((actual_int2_x, -2))

    # Update Intersection 3 Position and Light
    stop_line3.set_data([actual_int3_x, actual_int3_x], [0, 10])
    light_box3.set_x(actual_int3_x - 5)
    light_circ3.set_center((actual_int3_x, 16))
    c3 = colors.get(sim_state.int3_state, 'gray')
    light_circ3.set_color(c3)
    light_circ3.set_edgecolor(c3)
    light_text3.set_position((actual_int3_x, 24))
    light_text3.set_text(f"{sim_state.int3_time:.1f}s")
    light_text3.set_color(c3)
    int_label3.set_position((actual_int3_x, -2))

    # Auto-scroll view to keep vehicle centered
    view_center = car_x + car_len/2
    view_width = 450
    ax.set_xlim(view_center - view_width/2, view_center + view_width/2)

    # Telemetry
    status = "Running" if sim_state.running else "Paused"
    telem_text.set_text(
        f"STATUS: {status} | SCENARIO: {sim_state.scenario_desc}\n"
        f"Velocity: {sim_state.vel:.1f} m/s ({sim_state.vel*2.237:.0f} mph) | "
        f"Accel Cmd: {sim_state.accel_cmd:.2f} m/s²\n\n"
        f"INT 1: {sim_state.int1_dist:.0f}m | State: {['RED','GRN','YEL'][sim_state.int1_state]} | Time: {sim_state.int1_time:.1f}s\n"
        f"INT 2: {sim_state.int2_dist:.0f}m | State: {['RED','GRN','YEL'][sim_state.int2_state]} | Time: {sim_state.int2_time:.1f}s\n"
        f"INT 3: {sim_state.int3_dist:.0f}m | State: {['RED','GRN','YEL'][sim_state.int3_state]} | Time: {sim_state.int3_time:.1f}s"
    )
    fig.canvas.draw_idle()

def run_loop():
    while True:
        start_time = time.time()
        
        if sim_state.running:
            # 1. SEND TO SIMULINK
            # Format: 10 doubles [S1 T1 D1, S2 T2 D2, S3 T3 D3, Vel]
            # Send all 3 intersections with their current states
            data = [
                float(sim_state.int1_state), float(sim_state.int1_time), float(sim_state.int1_dist),
                float(sim_state.int2_state), float(sim_state.int2_time), float(sim_state.int2_dist),
                float(sim_state.int3_state), float(sim_state.int3_time), float(sim_state.int3_dist),
                float(sim_state.vel)
            ]

            try:
                # Pack as 10 doubles (little-endian byte order)
                packed_data = struct.pack(MSG1_FORMAT, *data)
                sock.sendto(packed_data, (UDP_IP_SEND, UDP_PORT_SEND))
            except Exception as e:
                print(f"Send Error: {e}")

            # 2. RECEIVE FROM SIMULINK (with buffer flushing like CACC script)
            # Read ALL pending messages, keep only the latest
            latest_data = None
            msgs_read = 0

            try:
                # Infinite loop - will exit via BlockingIOError when buffer is empty
                while True:
                    data, _ = sock.recvfrom(1024)
                    if len(data) == 8:  # Valid MSG2 size (1 double)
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
                    accel = struct.unpack(MSG2_FORMAT, latest_data)[0]
                    sim_state.accel_cmd = accel

                    # Debug output
                    flush_info = f" (flushed {msgs_read} msgs)" if msgs_read > 1 else ""
                    print(f"Rx AccelCmd: {accel:.2f} m/s²{flush_info}")
                except Exception as e:
                    print(f"[UDP] ERROR unpacking data: {e}")

            # 3. PHYSICS
            cmd = sim_state.accel_cmd
            sim_state.vel = max(0, sim_state.vel + cmd * DT)

            # Update distances to all intersections (decrease as vehicle moves forward)
            distance_traveled = sim_state.vel * DT
            sim_state.int1_dist -= distance_traveled
            sim_state.int2_dist -= distance_traveled
            sim_state.int3_dist -= distance_traveled

            # Update all intersection timers
            sim_state.int1_time = max(0, sim_state.int1_time - DT)
            sim_state.int2_time = max(0, sim_state.int2_time - DT)
            sim_state.int3_time = max(0, sim_state.int3_time - DT)

            sim_state.t += DT

            update_light_state_machine()
            update_plot()

            # Stop simulation if vehicle passes all intersections
            if sim_state.int3_dist < -50:
                sim_state.running = False
                btn_start.label.set_text("FINISHED")

        # Visual Loop Timing
        plt.pause(DT)
        
        # Ensure real-time pacing logic if calculation is fast
        elapsed = time.time() - start_time
        if elapsed < DT:
            time.sleep(DT - elapsed)

if __name__ == "__main__":
    load_scenario('Red Light Stop')
    plt.ion() # Interactive mode
    plt.show()
    try:
        run_loop()
    except KeyboardInterrupt:
        print("Simulation Stopped.")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        sock.close()