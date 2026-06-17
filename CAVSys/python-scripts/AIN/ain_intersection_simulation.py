"""
AIN Intersection Simulation — Research Grade
=============================================
Simulates ego vehicle approaching signalized intersections with
realistic V2I communication noise for GP-MPC system validation.

Noise profiles are referenced to international V2X standards:
  [1] ETSI TS 102 894-2 v1.3.1 — ITS Facility Layer, position confidence
  [2] SAE J2735:2022 — DSRC Message Set Dictionary (SPaT timing resolution)
  [3] SAE J2945/1 — On-Board DSRC Device Requirements, congestion control
  [4] IEEE 802.11p — WAVE PHY/MAC, packet delivery vs range/SNR
  [5] 3GPP TR 36.885 — LTE-V2X evaluation methodology
  [6] ISO 2631-1:1997 — Whole-body vibration comfort evaluation

UDP Layout (matches Simulink test harness):
  SEND -> Simulink (Port 1024): [EgoVel, Dist, Phase, TimeToNext, MsgTime] (5x double, 40B)
  RECV <- Simulink (Port 1025): [Acceleration] (1x double, 8B)

Usage:
  python ain_intersection_simulation.py              # Interactive dashboard
  python ain_intersection_simulation.py --compare    # Compare logged runs
  python ain_intersection_simulation.py --plot <csv>  # Plot a logged run
"""

import socket
import struct
import time
import os
import json
import csv
import argparse
from collections import OrderedDict
from datetime import datetime

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, RadioButtons

# ================================================================
# CONFIGURATION
# ================================================================
IP = "127.0.0.1"
PORT_SEND = 1024
PORT_RECV = 1025
TIMESTEP = 0.1             # 10 Hz — matches Simulink MPC rate
SET_SPEED = 20.0            # m/s — design cruise speed
INITIAL_SPEED = 15.0        # m/s — starting speed (tests velocity ramp-up)
LOG_DIR = "sim_logs"

# ================================================================
# NOISE PROFILES — International V2X Standard Referenced
# ================================================================
# Each profile models position noise (GNSS), SPaT timing noise, phase
# misreport probability, packet delivery ratio, and stale data probability.
#
# dist_sigma:      Position noise std dev (m). Based on GNSS horizontal
#                  accuracy under various conditions [1,5].
# time_sigma:      SPaT timing noise std dev (s). Based on controller-RSU
#                  synchronization accuracy [2].
# phase_err_rate:  Probability of SPaT phase value corruption per message.
#                  Derived from bit error rates at given SNR [4].
# packet_loss:     Probability of V2I packet not delivered per timestep.
#                  Based on Packet Delivery Ratio (PDR) vs range [3,4].
# stale_prob:      Probability of receiving repeated (stale) data per step.
#                  Based on congestion-induced retransmission delays [3].
# msg_time_sigma:  Message timestamp jitter std dev (s) [2].

NOISE_PROFILES = OrderedDict([
    ('Ideal', {
        'label':          'Ideal (No Noise)',
        'standard':       'Baseline — perfect V2I link',
        'dist_sigma':     0.0,
        'time_sigma':     0.0,
        'phase_err_rate': 0.0,
        'packet_loss':    0.0,
        'stale_prob':     0.0,
        'msg_time_sigma': 0.0,
    }),
    ('ETSI Nominal', {
        'label':          'ETSI TS 102 894-2 Nominal',
        'standard':       'ETSI TS 102 894-2 [1], ITS-G5 near-range (<100 m)',
        'dist_sigma':     1.5,        # 1.5 m — standard GNSS 1-sigma [1]
        'time_sigma':     0.2,        # 0.2 s — good SPaT sync [2]
        'phase_err_rate': 0.005,      # 0.5% — low BER at high SNR [4]
        'packet_loss':    0.02,       # 2% — PDR > 98% within 100 m [4]
        'stale_prob':     0.01,       # 1% — light traffic [3]
        'msg_time_sigma': 0.01,
    }),
    ('SAE Urban', {
        'label':          'SAE J2945/1 Urban Congestion',
        'standard':       'SAE J2945/1 [3], IEEE 802.11p urban 100-300 m [4]',
        'dist_sigma':     3.0,        # 3.0 m — urban multipath [1,5]
        'time_sigma':     0.8,        # 0.8 s — moderate sync jitter [2]
        'phase_err_rate': 0.02,       # 2% — congested channel [4]
        'packet_loss':    0.10,       # 10% — PDR 85-95% at 100-300 m [4]
        'stale_prob':     0.03,       # 3% — moderate congestion [3]
        'msg_time_sigma': 0.05,
    }),
    ('IEEE Degraded', {
        'label':          'IEEE 802.11p Edge-of-Coverage',
        'standard':       'IEEE 802.11p [4], 300-500 m range, high interference',
        'dist_sigma':     5.0,        # 5.0 m — degraded GNSS [1]
        'time_sigma':     2.0,        # 2.0 s — poor sync [2]
        'phase_err_rate': 0.05,       # 5% — elevated BER [4]
        'packet_loss':    0.20,       # 20% — PDR 70-85% edge of range [4]
        'stale_prob':     0.05,       # 5% — heavy congestion [3]
        'msg_time_sigma': 0.10,
    }),
    ('Severe', {
        'label':          'Severe Degradation (Stress Test)',
        'standard':       'Beyond-standard — robustness stress test',
        'dist_sigma':     8.0,        # 8.0 m — extreme GNSS multipath
        'time_sigma':     3.0,        # 3.0 s — unreliable timing
        'phase_err_rate': 0.10,       # 10% — very high corruption
        'packet_loss':    0.30,       # 30% — near-total coverage loss
        'stale_prob':     0.10,       # 10% — heavy congestion
        'msg_time_sigma': 0.15,
    }),
])

# ================================================================
# SCENARIOS
# ================================================================
# All scenarios use set_speed=20 m/s, initial_speed=15 m/s.
# Phase codes: 3=Red, 6=Green, 8=Yellow.
# Cycle dict: {phase: duration_seconds}.
# blackout_periods: list of (start_s, end_s) for V2I signal loss windows.

SCENARIOS = OrderedDict([
    ('Red Light Stop', {
        'description': 'Approach red light — decelerate and stop before line',
        'intersections': [
            {'dist': 300.0, 'phase': 3, 'time': 25.0, 'cycle': {3: 30, 6: 30, 8: 4}},
            {'dist': 700.0, 'phase': 6, 'time': 20.0, 'cycle': {3: 30, 6: 30, 8: 4}},
        ],
        'blackout_periods': [],
        'duration': 80.0,
    }),
    ('GLOSA Advisory', {
        'description': 'Red turning green soon — optimize speed to arrive at green',
        'intersections': [
            {'dist': 400.0, 'phase': 3, 'time': 12.0, 'cycle': {3: 30, 6: 30, 8: 4}},
            {'dist': 800.0, 'phase': 6, 'time': 25.0, 'cycle': {3: 30, 6: 30, 8: 4}},
        ],
        'blackout_periods': [],
        'duration': 80.0,
    }),
    ('Green Cruise', {
        'description': 'Green ahead — accelerate to set speed and cruise through',
        'intersections': [
            {'dist': 300.0, 'phase': 6, 'time': 25.0, 'cycle': {3: 30, 6: 30, 8: 4}},
            {'dist': 700.0, 'phase': 6, 'time': 20.0, 'cycle': {3: 30, 6: 30, 8: 4}},
        ],
        'blackout_periods': [],
        'duration': 60.0,
    }),
    ('Dilemma Zone', {
        'description': 'Yellow at close range — commit-or-stop decision',
        'intersections': [
            {'dist': 120.0, 'phase': 8, 'time': 3.0, 'cycle': {3: 30, 6: 30, 8: 4}},
            {'dist': 500.0, 'phase': 3, 'time': 20.0, 'cycle': {3: 30, 6: 30, 8: 4}},
        ],
        'blackout_periods': [],
        'duration': 70.0,
    }),
    ('V2I Blackout', {
        'description': '8-second V2I loss mid-approach — GP prediction takes over',
        'intersections': [
            {'dist': 350.0, 'phase': 3, 'time': 20.0, 'cycle': {3: 30, 6: 30, 8: 4}},
            {'dist': 750.0, 'phase': 6, 'time': 25.0, 'cycle': {3: 30, 6: 30, 8: 4}},
        ],
        'blackout_periods': [(5.0, 13.0)],
        'duration': 80.0,
    }),
    ('Urban Corridor', {
        'description': '5-intersection corridor with mixed phases',
        'intersections': [
            {'dist': 200.0, 'phase': 6, 'time': 15.0, 'cycle': {3: 25, 6: 30, 8: 4}},
            {'dist': 450.0, 'phase': 3, 'time': 10.0, 'cycle': {3: 25, 6: 30, 8: 4}},
            {'dist': 700.0, 'phase': 6, 'time': 20.0, 'cycle': {3: 30, 6: 25, 8: 4}},
            {'dist': 950.0, 'phase': 3, 'time': 22.0, 'cycle': {3: 30, 6: 30, 8: 4}},
            {'dist': 1200.0, 'phase': 8, 'time': 2.0,  'cycle': {3: 25, 6: 30, 8: 4}},
        ],
        'blackout_periods': [],
        'duration': 120.0,
    }),
    ('GP Stress Test', {
        'description': 'Multiple V2I blackouts — maximum GP reliance',
        'intersections': [
            {'dist': 250.0, 'phase': 3, 'time': 18.0, 'cycle': {3: 25, 6: 30, 8: 4}},
            {'dist': 550.0, 'phase': 6, 'time': 15.0, 'cycle': {3: 25, 6: 30, 8: 4}},
            {'dist': 850.0, 'phase': 3, 'time': 20.0, 'cycle': {3: 30, 6: 30, 8: 4}},
        ],
        'blackout_periods': [(3.0, 10.0), (20.0, 28.0), (40.0, 46.0)],
        'duration': 100.0,
    }),
])

MAX_INTERSECTIONS = max(len(s['intersections']) for s in SCENARIOS.values())


# ================================================================
# DATA LOGGER
# ================================================================
class DataLogger:
    """Records simulation time-series and computes research-grade metrics.

    Metrics cover safety, efficiency, comfort (ISO 2631-1 context [6]),
    energy, and communication quality — suitable for direct use in
    research paper tables comparing GP-MPC performance across noise levels.
    """

    COLUMNS = [
        'time', 'ego_x', 'ego_v', 'accel_cmd',
        'dist_to_inter_true', 'phase_true', 'phase_sent', 'time_remaining_true',
        'dist_sent', 'time_sent', 'msg_time_sent',
        'packet_lost', 'is_blackout', 'is_stale',
        'active_inter_dist',
    ]

    def __init__(self):
        self.data = {col: [] for col in self.COLUMNS}
        self.scenario = ''
        self.noise_profile = ''
        self.start_wall = None
        self.save_dir = None  # None = auto-compute from scenario/noise subfolder

    def reset(self, scenario, noise_profile):
        self.data = {col: [] for col in self.COLUMNS}
        self.scenario = scenario
        self.noise_profile = noise_profile
        self.start_wall = datetime.now()

    def record(self, **kwargs):
        for col in self.COLUMNS:
            self.data[col].append(kwargs.get(col, 0.0))

    def compute_metrics(self):
        """Compute performance metrics from logged data.

        Returns an OrderedDict of metrics grouped by category:
          Safety, Efficiency, Comfort (ISO 2631-1), Energy, Communication.
        """
        t = np.array(self.data['time'])
        v = np.array(self.data['ego_v'])
        a = np.array(self.data['accel_cmd'])
        x = np.array(self.data['ego_x'])
        d = np.array(self.data['dist_to_inter_true'])
        phase = np.array(self.data['phase_true'])
        inter_x = np.array(self.data['active_inter_dist'])
        lost = np.array(self.data['packet_lost'])
        blackout = np.array(self.data['is_blackout'])
        stale = np.array(self.data['is_stale'])

        if len(t) < 2:
            return OrderedDict()

        dt = TIMESTEP
        n = len(t)
        jerk = np.diff(a) / dt

        # ---- Safety ----
        violations = 0
        for i in range(1, n):
            if x[i] >= inter_x[i] and x[i - 1] < inter_x[i] and phase[i] == 3:
                violations += 1

        stop_dists = [d[i] for i in range(n) if phase[i] == 3 and v[i] < 0.5 and d[i] > 0]
        min_stop_dist = min(stop_dists) if stop_dists else float('nan')

        # ---- Efficiency ----
        total_time = t[-1] - t[0]
        total_dist = x[-1] - x[0]
        avg_vel = np.mean(v)
        at_set = np.sum(np.abs(v - SET_SPEED) <= 1.0) / n * 100
        time_stopped = np.sum(v < 0.1) * dt

        # ---- Comfort (ISO 2631-1 context [6]) ----
        max_decel = float(np.min(a))
        max_accel = float(np.max(a))
        max_jerk = float(np.max(np.abs(jerk))) if len(jerk) else 0.0
        rms_jerk = float(np.sqrt(np.mean(jerk ** 2))) if len(jerk) else 0.0
        rms_accel = float(np.sqrt(np.mean(a ** 2)))
        # ISO 2631-1: aw_rms < 0.315 m/s^2 = "not uncomfortable"
        comfort_iso = rms_accel

        # ---- Energy ----
        pos_power = np.maximum(0.0, a * v)
        energy_per_m = float(np.trapz(pos_power, t) / max(total_dist, 1.0))

        # ---- Communication ----
        pkt_loss_pct = float(np.mean(lost)) * 100
        blackout_s = float(np.sum(blackout)) * dt
        stale_pct = float(np.mean(stale)) * 100

        # ---- Tracking ----
        vel_rmse = float(np.sqrt(np.mean((v - SET_SPEED) ** 2)))

        return OrderedDict([
            # Safety
            ('red_light_violations',     int(violations)),
            ('min_stop_distance_m',      round(min_stop_dist, 3)),
            # Efficiency
            ('total_travel_time_s',      round(total_time, 2)),
            ('total_distance_m',         round(total_dist, 2)),
            ('avg_velocity_ms',          round(avg_vel, 3)),
            ('time_at_set_speed_pct',    round(at_set, 1)),
            ('time_stopped_s',           round(time_stopped, 2)),
            # Comfort (ISO 2631-1)
            ('max_deceleration_ms2',     round(max_decel, 3)),
            ('max_acceleration_ms2',     round(max_accel, 3)),
            ('max_jerk_ms3',             round(max_jerk, 3)),
            ('rms_jerk_ms3',             round(rms_jerk, 3)),
            ('rms_acceleration_ms2',     round(rms_accel, 3)),
            ('comfort_index_iso2631',    round(comfort_iso, 3)),
            # Energy
            ('energy_proxy_Jpm',         round(energy_per_m, 3)),
            # Communication
            ('packet_loss_actual_pct',   round(pkt_loss_pct, 1)),
            ('blackout_time_s',          round(blackout_s, 2)),
            ('stale_data_pct',           round(stale_pct, 1)),
            # Tracking
            ('velocity_rmse_ms',         round(vel_rmse, 3)),
        ])

    def save(self):
        """Save time-series CSV + metrics JSON. Returns (csv_path, json_path).

        Directory is computed from save_dir (if set) or defaults to:
            sim_logs/{scenario}/{noise}/
        """
        ts = self.start_wall.strftime('%Y%m%d_%H%M%S')
        tag_s = self.scenario.replace(' ', '_').lower()
        tag_n = self.noise_profile.replace(' ', '_').lower()
        if self.save_dir is not None:
            directory = self.save_dir
        else:
            directory = os.path.join(LOG_DIR, tag_s, tag_n)
        os.makedirs(directory, exist_ok=True)
        base = f"{ts}_{tag_s}_{tag_n}"

        # --- Time-series CSV ---
        csv_path = os.path.join(directory, f"{base}_timeseries.csv")
        with open(csv_path, 'w', newline='') as f:
            w = csv.writer(f)
            # Metadata header
            w.writerow([f'# AIN GP-MPC Simulation Log'])
            w.writerow([f'# Scenario: {self.scenario}'])
            w.writerow([f'# Noise Profile: {self.noise_profile}'])
            w.writerow([f'# Standard: {NOISE_PROFILES.get(self.noise_profile, {}).get("standard", "N/A")}'])
            w.writerow([f'# Set Speed: {SET_SPEED} m/s'])
            w.writerow([f'# Initial Speed: {INITIAL_SPEED} m/s'])
            w.writerow([f'# Timestep: {TIMESTEP} s'])
            w.writerow([f'# Generated: {self.start_wall.isoformat()}'])
            w.writerow(self.COLUMNS)
            rows = zip(*(self.data[c] for c in self.COLUMNS))
            w.writerows(rows)

        # --- Metrics JSON ---
        metrics = self.compute_metrics()
        meta = OrderedDict([
            ('scenario', self.scenario),
            ('noise_profile', self.noise_profile),
            ('noise_standard', NOISE_PROFILES.get(self.noise_profile, {}).get('standard', '')),
            ('set_speed_ms', SET_SPEED),
            ('initial_speed_ms', INITIAL_SPEED),
            ('timestep_s', TIMESTEP),
            ('timestamp', ts),
        ])
        meta.update(metrics)

        json_path = os.path.join(directory, f"{base}_metrics.json")
        with open(json_path, 'w') as f:
            json.dump(meta, f, indent=2)

        # Print summary
        print(f"\n{'=' * 60}")
        print(f"  DATA SAVED")
        print(f"  CSV:  {csv_path}")
        print(f"  JSON: {json_path}")
        print(f"{'=' * 60}")
        self._print_metrics(metrics)
        return csv_path, json_path

    @staticmethod
    def _print_metrics(metrics):
        """Pretty-print metrics to console."""
        cats = [
            ('SAFETY', ['red_light_violations', 'min_stop_distance_m']),
            ('EFFICIENCY', ['total_travel_time_s', 'total_distance_m', 'avg_velocity_ms',
                            'time_at_set_speed_pct', 'time_stopped_s']),
            ('COMFORT (ISO 2631-1)', ['max_deceleration_ms2', 'max_acceleration_ms2',
                                       'max_jerk_ms3', 'rms_jerk_ms3', 'rms_acceleration_ms2',
                                       'comfort_index_iso2631']),
            ('ENERGY', ['energy_proxy_Jpm']),
            ('COMMUNICATION', ['packet_loss_actual_pct', 'blackout_time_s', 'stale_data_pct']),
            ('TRACKING', ['velocity_rmse_ms']),
        ]
        for cat_name, keys in cats:
            print(f"\n  {cat_name}")
            print(f"  {'─' * 42}")
            for k in keys:
                v = metrics.get(k, '—')
                print(f"    {k:.<38s} {v}")


# ================================================================
# INTERSECTION SIMULATION
# ================================================================
class IntersectionSim:
    """V2I intersection environment with standards-based noise model."""

    def __init__(self):
        self.t = 0.0
        self.running = False
        self.finished = False
        self.auto_stop = False
        self.noise = NOISE_PROFILES['Ideal']
        self.noise_key = 'Ideal'
        self.scenario_key = 'Red Light Stop'

        self.ego_x = 0.0
        self.ego_v = INITIAL_SPEED
        self.accel_cmd = 0.0

        self.intersections = []
        self.active_inter = None
        self.blackout_periods = []
        self.scenario_duration = 80.0

        # Stale-data state
        self.last_valid_msg_time = 0.0
        self.stale_counter = 0

        self.logger = DataLogger()

        # History buffers for live plotting
        self.max_hist = 3000
        self.t_hist = []
        self.v_hist = []
        self.a_hist = []
        self.d_hist = []
        self.phase_hist = []
        self.x_hist = []
        self.blackout_hist = []

        # UDP sockets
        self.sock_send = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock_recv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock_recv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock_recv.bind(('0.0.0.0', PORT_RECV))
        self.sock_recv.setblocking(False)

        self.reset('Red Light Stop')

    def reset(self, scenario_key):
        """Reset simulation to a scenario's initial conditions."""
        self.scenario_key = scenario_key
        scen = SCENARIOS[scenario_key]

        self.t = 0.0
        self.ego_x = 0.0
        self.ego_v = INITIAL_SPEED
        self.accel_cmd = 0.0
        self.stale_counter = 0
        self.last_valid_msg_time = 0.0
        self.running = False
        self.finished = False
        self.auto_stop = False

        self.intersections = [
            {'dist': i['dist'], 'phase': i['phase'], 'time': i['time'],
             'cycle': dict(i['cycle'])}
            for i in scen['intersections']
        ]
        self.blackout_periods = list(scen.get('blackout_periods', []))
        self.scenario_duration = scen.get('duration', 80.0)
        self.active_inter = self.intersections[0] if self.intersections else None

        for buf in (self.t_hist, self.v_hist, self.a_hist, self.d_hist,
                    self.phase_hist, self.x_hist, self.blackout_hist):
            buf.clear()

        self.logger.reset(scenario_key, self.noise_key)

    def is_in_blackout(self):
        return any(s <= self.t <= e for s, e in self.blackout_periods)

    def _apply_noise(self, val, sigma):
        return val + np.random.normal(0, sigma) if sigma > 0 else val

    def step(self):
        """Execute one simulation timestep: send -> receive -> physics."""
        # 1. Advance intersection phase timers
        for inter in self.intersections:
            inter['time'] -= TIMESTEP
            if inter['time'] <= 0:
                if   inter['phase'] == 3: inter['phase'] = 6
                elif inter['phase'] == 6: inter['phase'] = 8
                else:                     inter['phase'] = 3
                inter['time'] = inter['cycle'][inter['phase']]

        # 2. Track nearest intersection ahead
        prev = self.active_inter
        self.active_inter = next(
            (i for i in self.intersections if i['dist'] > self.ego_x),
            self.intersections[-1] if self.intersections else None,
        )
        if self.active_inter is not prev and prev is not None:
            print(f"[t={self.t:.1f}s] Passed {prev['dist']:.0f} m -> "
                  f"tracking {self.active_inter['dist']:.0f} m")
        if self.active_inter is None:
            return

        # 3. Ground truth
        true_dist = self.active_inter['dist'] - self.ego_x
        true_phase = self.active_inter['phase']
        true_time_rem = self.active_inter['time']

        # 4. Noise model
        noise = self.noise
        in_blackout = self.is_in_blackout()

        # Packet loss (blackout forces loss; else probabilistic)
        packet_lost = in_blackout or (np.random.random() < noise['packet_loss'])

        # Stale data
        is_stale = False
        if not packet_lost and np.random.random() < noise['stale_prob']:
            self.stale_counter = np.random.randint(2, 6)
        if self.stale_counter > 0:
            is_stale = True
            self.stale_counter -= 1

        # Build UDP message
        clean_vel = self.ego_v   # vehicle-sensor — always clean

        if packet_lost or is_stale:
            # Freeze msg_time -> validity monitor detects staleness -> is_valid=0
            noisy_dist = max(0.0, self._apply_noise(true_dist, noise['dist_sigma']))
            sent_phase = true_phase
            noisy_ttn  = max(0.0, self._apply_noise(true_time_rem, noise['time_sigma']))
            sent_mt    = self.last_valid_msg_time
        else:
            noisy_dist = max(0.0, self._apply_noise(true_dist, noise['dist_sigma']))
            noisy_ttn  = max(0.0, self._apply_noise(true_time_rem, noise['time_sigma']))
            sent_mt    = self._apply_noise(self.t, noise['msg_time_sigma'])
            self.last_valid_msg_time = sent_mt

            if np.random.random() < noise['phase_err_rate']:
                sent_phase = int(np.random.choice([3, 6, 8]))
            else:
                sent_phase = true_phase

        # 5. Send UDP
        # NOTE: noisy_ttn is in seconds here, matching the original simulation
        # protocol. If your Simulink model expects deciseconds (t_change_ds),
        # multiply noisy_ttn by 10 at pack time.
        msg = struct.pack('<5d',
                          float(clean_vel),
                          float(noisy_dist),
                          float(sent_phase),
                          float(noisy_ttn),
                          float(sent_mt))
        try:
            self.sock_send.sendto(msg, (IP, PORT_SEND))
        except Exception as e:
            print(f"[UDP SEND ERROR] {e}")

        # Console heartbeat every 5 s
        step_n = int(self.t / TIMESTEP)
        if step_n % 50 == 0:
            tag = "BLACKOUT" if in_blackout else ("STALE" if is_stale else
                  ("LOST" if packet_lost else "OK"))
            print(f"[t={self.t:6.1f}s] v={self.ego_v:5.2f} x={self.ego_x:7.1f} "
                  f"d={true_dist:6.1f} phi={true_phase} a={self.accel_cmd:+5.2f} [{tag}]")

        # 6. Receive acceleration (flush buffer, keep latest)
        latest = None
        try:
            while True:
                data, _ = self.sock_recv.recvfrom(1024)
                if len(data) == 8:
                    latest = data
        except BlockingIOError:
            pass

        if latest is not None:
            try:
                self.accel_cmd = struct.unpack('<1d', latest)[0]
            except Exception:
                pass

        # 7. Physics update (ground truth — always clean)
        self.ego_v = max(0.0, self.ego_v + self.accel_cmd * TIMESTEP)
        self.ego_x += self.ego_v * TIMESTEP

        # 8. Log & history
        self.logger.record(
            time=self.t,
            ego_x=self.ego_x,
            ego_v=self.ego_v,
            accel_cmd=self.accel_cmd,
            dist_to_inter_true=true_dist,
            phase_true=true_phase,
            phase_sent=sent_phase,
            time_remaining_true=true_time_rem,
            dist_sent=noisy_dist,
            time_sent=noisy_ttn,
            msg_time_sent=sent_mt,
            packet_lost=int(packet_lost),
            is_blackout=int(in_blackout),
            is_stale=int(is_stale),
            active_inter_dist=self.active_inter['dist'],
        )

        self.t_hist.append(self.t)
        self.v_hist.append(self.ego_v)
        self.a_hist.append(self.accel_cmd)
        self.d_hist.append(true_dist)
        self.phase_hist.append(true_phase)
        self.x_hist.append(self.ego_x)
        self.blackout_hist.append(int(in_blackout))

        if len(self.t_hist) > self.max_hist:
            for buf in (self.t_hist, self.v_hist, self.a_hist, self.d_hist,
                        self.phase_hist, self.x_hist, self.blackout_hist):
                del buf[0]

        self.t += TIMESTEP

        # Auto-stop
        if self.auto_stop and self.t >= self.scenario_duration:
            self.running = False
            self.finished = True
            self.auto_stop = False
            print(f"\n[SIM] '{self.scenario_key}' complete at t={self.t:.1f}s")
            self.logger.save()


# ================================================================
# VISUALIZATION DASHBOARD
# ================================================================
class Dashboard:
    """Multi-panel real-time dashboard with road view and time-series plots."""

    PHASE_COL = {3: '#ff4757', 6: '#2ed573', 8: '#ffa502'}
    PHASE_NAME = {3: 'RED', 6: 'GRN', 8: 'YEL'}

    def __init__(self, sim):
        self.sim = sim

        # ---- Figure ----
        self.fig = plt.figure(figsize=(16, 10), facecolor='#0d1117')
        self.fig.canvas.manager.set_window_title(
            'AIN GP-MPC Intersection Simulation')

        gs = gridspec.GridSpec(
            3, 2, figure=self.fig,
            height_ratios=[1.0, 1.0, 1.0],
            hspace=0.38, wspace=0.28,
            left=0.06, right=0.98, top=0.92, bottom=0.27)

        self.ax_road  = self.fig.add_subplot(gs[0, :])
        self.ax_vel   = self.fig.add_subplot(gs[1, 0])
        self.ax_acc   = self.fig.add_subplot(gs[1, 1])
        self.ax_phase = self.fig.add_subplot(gs[2, 0])
        self.ax_dist  = self.fig.add_subplot(gs[2, 1])

        for ax in (self.ax_road, self.ax_vel, self.ax_acc,
                   self.ax_phase, self.ax_dist):
            ax.set_facecolor('#161b22')
            ax.tick_params(colors='#8b949e', labelsize=8)
            for sp in ax.spines.values():
                sp.set_color('#30363d')
            ax.xaxis.label.set_color('#c9d1d9')
            ax.yaxis.label.set_color('#c9d1d9')
            ax.title.set_color('#c9d1d9')

        # ---- Road view ----
        self.ax_road.set_ylim(-3, 22)
        self.ax_road.set_xlim(-20, 400)
        self.ax_road.set_yticks([])
        self.ax_road.set_xlabel('Position (m)', fontsize=9)
        self.ax_road.set_title('Road View', fontsize=10, fontweight='bold')

        # Road surface
        self.ax_road.add_patch(
            patches.Rectangle((-5000, 0), 10000, 6,
                              color='#21262d', zorder=1))
        # Center dashed line
        self.ax_road.plot([-5000, 5000], [3, 3],
                          color='#484f58', lw=1, ls='--', zorder=2)
        # Edge lines
        self.ax_road.plot([-5000, 5000], [0, 0],
                          color='#484f58', lw=1.5, zorder=2)
        self.ax_road.plot([-5000, 5000], [6, 6],
                          color='#484f58', lw=1.5, zorder=2)

        # Ego vehicle
        self.car = patches.FancyBboxPatch(
            (0, 1.2), 8, 3.6, boxstyle="round,pad=0.4",
            fc='#58a6ff', ec='#79c0ff', lw=1.5, zorder=10)
        self.ax_road.add_patch(self.car)
        self.car_label = self.ax_road.text(
            4, 3, '', color='white', fontsize=7, ha='center',
            va='center', fontweight='bold', zorder=11)

        # Intersection elements (pre-allocate for max count)
        self.poles = []
        self.lights = []
        self.stop_lines = []
        self.dist_labels = []
        for _ in range(MAX_INTERSECTIONS):
            pole = patches.Rectangle(
                (0, 6), 1.5, 7, color='#484f58', zorder=3)
            light = patches.Circle(
                (0, 15), 2.2, color='gray', ec='#c9d1d9', lw=1.5, zorder=4)
            sl = self.ax_road.axvline(
                0, color='white', lw=2, ls='--', alpha=0.4, zorder=2)
            dl = self.ax_road.text(
                0, 19, '', color='#8b949e', fontsize=7,
                ha='center', zorder=5)
            self.ax_road.add_patch(pole)
            self.ax_road.add_patch(light)
            self.poles.append(pole)
            self.lights.append(light)
            self.stop_lines.append(sl)
            self.dist_labels.append(dl)

        # Active-intersection ring
        self.active_ring = patches.Circle(
            (0, 15), 4, fill=False, ec='#58a6ff',
            lw=2, alpha=0.6, zorder=5)
        self.ax_road.add_patch(self.active_ring)

        # Blackout indicator on road
        self.blackout_label = self.ax_road.text(
            0, 10, '', color='#da3633', fontsize=11,
            ha='center', fontweight='bold', zorder=12)

        # ---- Velocity plot ----
        self.ax_vel.set_ylabel('Velocity (m/s)', fontsize=9)
        self.ax_vel.set_xlabel('Time (s)', fontsize=9)
        self.ax_vel.set_title('Velocity Profile', fontsize=10, fontweight='bold')
        self.vel_line, = self.ax_vel.plot(
            [], [], color='#58a6ff', lw=1.5, label='Ego velocity')
        self.ax_vel.axhline(
            SET_SPEED, color='#f0883e', ls='--', lw=1, alpha=0.7,
            label=f'Set speed ({SET_SPEED} m/s)')
        self.ax_vel.axhline(
            INITIAL_SPEED, color='#8b949e', ls=':', lw=1, alpha=0.5,
            label=f'Initial ({INITIAL_SPEED} m/s)')
        self.ax_vel.set_ylim(-1, SET_SPEED + 5)
        self.ax_vel.legend(
            loc='lower right', fontsize=7, facecolor='#161b22',
            edgecolor='#30363d', labelcolor='#c9d1d9')

        # ---- Acceleration plot ----
        self.ax_acc.set_ylabel('Acceleration (m/s\u00b2)', fontsize=9)
        self.ax_acc.set_xlabel('Time (s)', fontsize=9)
        self.ax_acc.set_title('Acceleration Command', fontsize=10, fontweight='bold')
        self.acc_line, = self.ax_acc.plot([], [], color='#f778ba', lw=1.5)
        self.ax_acc.axhline(0, color='#484f58', lw=0.5)
        self.ax_acc.axhline(-3, color='#da3633', ls=':', lw=1, alpha=0.5,
                            label='MPC limits (\u00b13 m/s\u00b2)')
        self.ax_acc.axhline(3, color='#da3633', ls=':', lw=1, alpha=0.5)
        self.ax_acc.set_ylim(-4, 4)
        self.ax_acc.legend(
            loc='lower right', fontsize=7, facecolor='#161b22',
            edgecolor='#30363d', labelcolor='#c9d1d9')

        # ---- Phase plot ----
        self.ax_phase.set_ylabel('Signal Phase', fontsize=9)
        self.ax_phase.set_xlabel('Time (s)', fontsize=9)
        self.ax_phase.set_title('Traffic Signal & V2I Status',
                                fontsize=10, fontweight='bold')
        self.phase_line, = self.ax_phase.plot(
            [], [], color='#7ee787', lw=2, drawstyle='steps-post')
        self.ax_phase.set_ylim(0, 10)
        self.ax_phase.set_yticks([3, 6, 8])
        self.ax_phase.set_yticklabels(['RED (3)', 'GRN (6)', 'YEL (8)'],
                                      fontsize=7)
        self.blackout_spans = []

        # ---- Distance plot ----
        self.ax_dist.set_ylabel('Distance (m)', fontsize=9)
        self.ax_dist.set_xlabel('Time (s)', fontsize=9)
        self.ax_dist.set_title('Distance to Stop Line',
                               fontsize=10, fontweight='bold')
        self.dist_line, = self.ax_dist.plot([], [], color='#d2a8ff', lw=1.5)
        self.ax_dist.axhline(0, color='#da3633', lw=1, alpha=0.5)

        # ---- Top info bar ----
        self.info_text = self.fig.text(
            0.5, 0.96, '', color='#c9d1d9', fontsize=10,
            ha='center', va='top', family='monospace',
            bbox=dict(boxstyle='round,pad=0.3', fc='#161b22',
                      ec='#30363d', alpha=0.9))

        # ---- Controls area ----
        ctrl_base = 0.01
        # Scenario radio
        ax_s = plt.axes([0.02, ctrl_base, 0.20, 0.22], facecolor='#161b22')
        ax_s.set_title('Scenario', color='#c9d1d9', fontsize=8, pad=2)
        self.radio_scen = RadioButtons(
            ax_s, list(SCENARIOS.keys()), activecolor='#58a6ff')
        for lb in self.radio_scen.labels:
            lb.set_color('#c9d1d9'); lb.set_fontsize(7)
        self.radio_scen.on_clicked(self._on_scenario)

        # Noise radio
        ax_n = plt.axes([0.24, ctrl_base + 0.04, 0.18, 0.17],
                        facecolor='#161b22')
        ax_n.set_title('Noise Profile', color='#c9d1d9', fontsize=8, pad=2)
        self.radio_noise = RadioButtons(
            ax_n, list(NOISE_PROFILES.keys()), activecolor='#f0883e')
        for lb in self.radio_noise.labels:
            lb.set_color('#c9d1d9'); lb.set_fontsize(7)
        self.radio_noise.on_clicked(self._on_noise)

        # Buttons
        btn_kw = dict(hovercolor='#30363d')
        ax_b1 = plt.axes([0.45, ctrl_base + 0.14, 0.10, 0.05])
        self.btn_start = Button(ax_b1, 'START', color='#238636', **btn_kw)
        self.btn_start.label.set_color('white')
        self.btn_start.label.set_fontweight('bold')
        self.btn_start.on_clicked(self._toggle)

        ax_b2 = plt.axes([0.56, ctrl_base + 0.14, 0.10, 0.05])
        self.btn_reset = Button(ax_b2, 'RESET', color='#da3633', **btn_kw)
        self.btn_reset.label.set_color('white')
        self.btn_reset.label.set_fontweight('bold')
        self.btn_reset.on_clicked(self._on_reset)

        ax_b3 = plt.axes([0.45, ctrl_base + 0.07, 0.10, 0.05])
        self.btn_save = Button(ax_b3, 'SAVE LOG', color='#1f6feb', **btn_kw)
        self.btn_save.label.set_color('white')
        self.btn_save.label.set_fontweight('bold')
        self.btn_save.on_clicked(self._on_save)

        ax_b4 = plt.axes([0.56, ctrl_base + 0.07, 0.10, 0.05])
        self.btn_auto = Button(
            ax_b4, 'RUN & SAVE', color='#8957e5', **btn_kw)
        self.btn_auto.label.set_color('white')
        self.btn_auto.label.set_fontweight('bold')
        self.btn_auto.on_clicked(self._on_auto_run)

        ax_b5 = plt.axes([0.45, ctrl_base, 0.21, 0.05])
        self.btn_batch = Button(
            ax_b5, 'BATCH RUN ALL', color='#6e40c9', **btn_kw)
        self.btn_batch.label.set_color('white')
        self.btn_batch.label.set_fontweight('bold')
        self.btn_batch.on_clicked(self._on_batch_run)

        # Batch run state
        self.batch_queue = []   # list of (scenario_key, noise_key)
        self.batch_idx = 0
        self.is_batch_running = False
        self.batch_start_ts = None

        # Noise description text
        self.noise_desc = self.fig.text(
            0.70, ctrl_base + 0.19, '', color='#8b949e', fontsize=8,
            va='top', family='monospace')

        # Live metrics text
        self.metrics_text = self.fig.text(
            0.70, ctrl_base + 0.08, '', color='#8b949e', fontsize=7,
            va='top', family='monospace')

        self._update_noise_desc()
        self.anim = None

    # ---- Callbacks ----
    def _on_scenario(self, label):
        self.sim.reset(label)
        self._rebuild_blackout_shading()
        self.btn_start.label.set_text('START')

    def _on_noise(self, label):
        self.sim.noise = NOISE_PROFILES[label]
        self.sim.noise_key = label
        self.sim.logger.noise_profile = label
        self._update_noise_desc()

    def _toggle(self, _event):
        if self.sim.finished:
            return
        self.sim.running = not self.sim.running
        self.btn_start.label.set_text(
            'PAUSE' if self.sim.running else 'START')

    def _on_reset(self, _event):
        if self.is_batch_running:
            self.is_batch_running = False
            self.btn_batch.label.set_text('BATCH RUN ALL')
            print("[BATCH] Cancelled by RESET.")
        self.sim.reset(self.sim.scenario_key)
        self._rebuild_blackout_shading()
        self.btn_start.label.set_text('START')

    def _on_save(self, _event):
        self.sim.logger.save()

    def _on_auto_run(self, _event):
        self.sim.reset(self.sim.scenario_key)
        self.sim.noise = NOISE_PROFILES[self.radio_noise.value_selected]
        self.sim.noise_key = self.radio_noise.value_selected
        self.sim.logger.reset(self.sim.scenario_key,
                              self.radio_noise.value_selected)
        self.sim.logger.save_dir = None  # use default scenario/noise subfolder
        self._rebuild_blackout_shading()
        self.sim.auto_stop = True
        self.sim.running = True
        self.btn_start.label.set_text('RUNNING...')

    def _on_batch_run(self, _event):
        """Queue all scenarios × all noise profiles and run them sequentially."""
        if self.is_batch_running:
            return
        self.batch_queue = [
            (s, n)
            for s in SCENARIOS.keys()
            for n in NOISE_PROFILES.keys()
        ]
        self.batch_idx = 0
        self.is_batch_running = True
        self.batch_start_ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.btn_batch.label.set_text('BATCH RUNNING...')
        total = len(self.batch_queue)
        print(f"\n{'=' * 62}")
        print(f"  BATCH RUN STARTED — {total} runs "
              f"({len(SCENARIOS)} scenarios × {len(NOISE_PROFILES)} noise levels)")
        print(f"  Output: {os.path.join(LOG_DIR, 'batch_' + self.batch_start_ts)}/")
        print(f"{'=' * 62}")
        self._start_next_batch_run()

    def _start_next_batch_run(self):
        """Start the next queued run, or finalise when all are done."""
        if self.batch_idx >= len(self.batch_queue):
            self.is_batch_running = False
            self.btn_batch.label.set_text('BATCH RUN ALL')
            total = len(self.batch_queue)
            print(f"\n{'=' * 62}")
            print(f"  BATCH COMPLETE — {total} runs saved")
            print(f"  Folder: {os.path.join(LOG_DIR, 'batch_' + self.batch_start_ts)}/")
            print(f"{'=' * 62}")
            return

        scenario_key, noise_key = self.batch_queue[self.batch_idx]
        total = len(self.batch_queue)
        print(f"\n[BATCH {self.batch_idx + 1}/{total}]  "
              f"{scenario_key}  /  {noise_key}")

        # Compute batch save directory for this run
        tag_s = scenario_key.replace(' ', '_').lower()
        tag_n = noise_key.replace(' ', '_').lower()
        batch_dir = os.path.join(
            LOG_DIR, f'batch_{self.batch_start_ts}', tag_s, tag_n)

        # Configure noise before reset (reset reads noise_key for logger)
        self.sim.noise = NOISE_PROFILES[noise_key]
        self.sim.noise_key = noise_key
        self.sim.reset(scenario_key)
        self.sim.logger.noise_profile = noise_key  # ensure correct after reset
        self.sim.logger.save_dir = batch_dir
        self._rebuild_blackout_shading()
        self.sim.auto_stop = True
        self.sim.running = True
        self.btn_start.label.set_text('RUNNING...')
        self._update_noise_desc()

    def _update_noise_desc(self):
        p = NOISE_PROFILES.get(self.sim.noise_key, {})
        self.noise_desc.set_text(
            f"Standard: {p.get('standard', '')}\n"
            f"  dist_sigma  = {p.get('dist_sigma', 0):.1f} m\n"
            f"  time_sigma  = {p.get('time_sigma', 0):.1f} s\n"
            f"  phase_err   = {p.get('phase_err_rate', 0) * 100:.1f}%\n"
            f"  packet_loss = {p.get('packet_loss', 0) * 100:.0f}%\n"
            f"  stale_prob  = {p.get('stale_prob', 0) * 100:.0f}%")

    def _rebuild_blackout_shading(self):
        for sp in self.blackout_spans:
            sp.remove()
        self.blackout_spans.clear()
        for s, e in self.sim.blackout_periods:
            sp = self.ax_phase.axvspan(s, e, color='#da3633', alpha=0.15)
            self.blackout_spans.append(sp)
            self.ax_phase.text(
                (s + e) / 2, 9.5, 'V2I\nBlackout', color='#da3633',
                fontsize=6, ha='center', va='top', alpha=0.8)

    # ---- Animation ----
    def update(self, _frame):
        if self.sim.running:
            self.sim.step()
            if self.sim.finished:
                if self.is_batch_running:
                    self.batch_idx += 1
                    self._start_next_batch_run()
                else:
                    self.btn_start.label.set_text('DONE')

        # Road view camera
        cx = self.sim.ego_x
        self.ax_road.set_xlim(cx - 50, cx + 350)
        self.car.set_x(cx)
        self.car_label.set_position((cx + 4, 3))
        self.car_label.set_text(f"{self.sim.ego_v:.1f}")

        # Traffic lights
        for i in range(MAX_INTERSECTIONS):
            vis = i < len(self.sim.intersections)
            self.poles[i].set_visible(vis)
            self.lights[i].set_visible(vis)
            self.stop_lines[i].set_visible(vis)
            self.dist_labels[i].set_visible(vis)
            if vis:
                inter = self.sim.intersections[i]
                x = inter['dist']
                self.poles[i].set_xy((x, 6))
                self.lights[i].set_center((x + 0.75, 15))
                self.lights[i].set_color(
                    self.PHASE_COL.get(inter['phase'], 'gray'))
                self.stop_lines[i].set_xdata([x])
                rd = inter['dist'] - self.sim.ego_x
                self.dist_labels[i].set_position((x + 0.75, 19))
                self.dist_labels[i].set_text(
                    f"{rd:.0f} m" if rd > 0 else "PASSED")

        # Active ring
        if self.sim.active_inter:
            ax = self.sim.active_inter['dist']
            self.active_ring.set_center((ax + 0.75, 15))
            self.active_ring.set_visible(True)
        else:
            self.active_ring.set_visible(False)

        # Blackout label
        if self.sim.is_in_blackout():
            self.blackout_label.set_position((cx + 150, 10))
            self.blackout_label.set_text('V2I BLACKOUT')
        else:
            self.blackout_label.set_text('')

        # Time-series plots
        t_data = self.sim.t_hist
        if len(t_data) > 1:
            self.vel_line.set_data(t_data, self.sim.v_hist)
            self.acc_line.set_data(t_data, self.sim.a_hist)
            self.phase_line.set_data(t_data, self.sim.phase_hist)
            self.dist_line.set_data(t_data, self.sim.d_hist)

            t0, t1 = t_data[0], t_data[-1]
            pad = max(1.0, (t1 - t0) * 0.02)
            for ax in (self.ax_vel, self.ax_acc, self.ax_phase, self.ax_dist):
                ax.set_xlim(t0 - pad, t1 + pad)

            d_arr = self.sim.d_hist
            self.ax_dist.set_ylim(
                min(min(d_arr), -5), max(max(d_arr), 10) * 1.1)

        # Info bar
        ai = self.sim.active_inter
        if ai:
            rd = ai['dist'] - self.sim.ego_x
            pn = self.PHASE_NAME.get(ai['phase'], '?')
            bo = '  [V2I BLACKOUT]' if self.sim.is_in_blackout() else ''
            pct = (self.sim.t / self.sim.scenario_duration * 100
                   if self.sim.scenario_duration > 0 else 0)
            batch_tag = (
                f'  |  BATCH [{self.batch_idx + 1}/{len(self.batch_queue)}]'
                if self.is_batch_running else '')
            self.info_text.set_text(
                f"{self.sim.scenario_key}  |  {self.sim.noise_key}  |  "
                f"t={self.sim.t:.1f}s ({pct:.0f}%)  |  "
                f"v={self.sim.ego_v:.2f} m/s  |  "
                f"a={self.sim.accel_cmd:+.2f} m/s\u00b2  |  "
                f"d={rd:.1f}m  |  {pn} ({ai['time']:.1f}s){bo}{batch_tag}")

        # Live metrics
        if len(self.sim.v_hist) > 20:
            v = np.array(self.sim.v_hist[-200:])
            a = np.array(self.sim.a_hist[-200:])
            self.metrics_text.set_text(
                f"Live (last {len(v)} steps):\n"
                f"  v_avg  = {np.mean(v):5.2f} m/s\n"
                f"  v_rmse = {np.sqrt(np.mean((v - SET_SPEED)**2)):5.2f} m/s\n"
                f"  a_rms  = {np.sqrt(np.mean(a**2)):5.3f} m/s\u00b2\n"
                f"  a_max  = {np.max(np.abs(a)):5.3f} m/s\u00b2")

        return []

    def run(self):
        self._rebuild_blackout_shading()
        self.anim = FuncAnimation(
            self.fig, self.update,
            interval=int(TIMESTEP * 1000),
            blit=False, cache_frame_data=False)
        plt.show()


# ================================================================
# COMPARISON REPORT GENERATOR
# ================================================================
def generate_comparison_report(log_dir=LOG_DIR):
    """Read all metrics JSON files and produce comparison tables + LaTeX."""
    import glob as glob_mod

    files = sorted(glob_mod.glob(
        os.path.join(log_dir, '**', '*_metrics.json'), recursive=True))
    if not files:
        print(f"No metrics files found in {log_dir}/")
        return

    all_m = []
    for fp in files:
        with open(fp) as f:
            all_m.append(json.load(f))

    scenarios = sorted(set(m['scenario'] for m in all_m))
    noises = sorted(set(m['noise_profile'] for m in all_m))

    KEY_METRICS = [
        ('red_light_violations',   'Red-Light Violations',    ''),
        ('min_stop_distance_m',    'Min Stop Distance',       'm'),
        ('total_travel_time_s',    'Travel Time',             's'),
        ('avg_velocity_ms',        'Avg Velocity',            'm/s'),
        ('time_at_set_speed_pct',  'Time @ Set Speed',        '%'),
        ('time_stopped_s',         'Time Stopped',            's'),
        ('max_deceleration_ms2',   'Max Deceleration',        'm/s\u00b2'),
        ('max_jerk_ms3',           'Max Jerk',                'm/s\u00b3'),
        ('rms_jerk_ms3',           'RMS Jerk',                'm/s\u00b3'),
        ('comfort_index_iso2631',  'Comfort (ISO 2631-1)',    'm/s\u00b2'),
        ('energy_proxy_Jpm',       'Energy Proxy',            'J/m'),
        ('packet_loss_actual_pct', 'Actual Packet Loss',      '%'),
        ('velocity_rmse_ms',       'Velocity RMSE',           'm/s'),
    ]

    # ---- Console table ----
    print("\n" + "=" * 80)
    print("  AIN GP-MPC PERFORMANCE COMPARISON REPORT")
    print("=" * 80)

    for scen in scenarios:
        print(f"\n{'─' * 80}")
        print(f"  Scenario: {scen}")
        print(f"{'─' * 80}")

        hdr = f"  {'Metric':<32s}"
        for nl in noises:
            hdr += f" | {nl:>16s}"
        print(hdr)
        print("  " + "─" * (len(hdr) - 2))

        for key, name, unit in KEY_METRICS:
            label = f"{name} ({unit})" if unit else name
            row = f"  {label:<32s}"
            for nl in noises:
                hits = [m for m in all_m
                        if m['scenario'] == scen and m['noise_profile'] == nl]
                val = hits[-1].get(key, '—') if hits else '—'
                row += f" | {val:>16}"
            print(row)

    # ---- CSV ----
    csv_path = os.path.join(log_dir, 'comparison_report.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Scenario', 'Noise_Profile'] +
                   [k for k, _, _ in KEY_METRICS])
        for m in all_m:
            w.writerow(
                [m['scenario'], m['noise_profile']] +
                [m.get(k, '') for k, _, _ in KEY_METRICS])
    print(f"\nCSV saved: {csv_path}")

    # ---- LaTeX ----
    tex_path = os.path.join(log_dir, 'comparison_table.tex')
    with open(tex_path, 'w') as f:
        for scen in scenarios:
            f.write(f"% Scenario: {scen}\n")
            cols = 'l' + 'r' * len(noises)
            f.write(f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n")
            f.write("Metric")
            for nl in noises:
                f.write(f" & {nl}")
            f.write(" \\\\\n\\midrule\n")

            for key, name, unit in KEY_METRICS:
                label = f"{name} ({unit})" if unit else name
                # Escape special chars
                label = label.replace('%', '\\%').replace('²', '$^2$').replace('³', '$^3$')
                f.write(label)
                for nl in noises:
                    hits = [m for m in all_m
                            if m['scenario'] == scen and m['noise_profile'] == nl]
                    val = hits[-1].get(key, '---') if hits else '---'
                    f.write(f" & {val}")
                f.write(" \\\\\n")

            f.write("\\bottomrule\n\\end{tabular}\n\n")
    print(f"LaTeX saved: {tex_path}")


# ================================================================
# PUBLICATION PLOT FROM LOG FILE
# ================================================================
def plot_log(csv_path):
    """Generate publication-quality figures from a simulation log CSV."""
    # Read CSV, skip metadata header lines starting with '#'
    rows = []
    header = None
    with open(csv_path) as f:
        reader = csv.reader(f)
        for row in reader:
            if row and row[0].startswith('#'):
                continue
            if header is None:
                header = row
                continue
            rows.append([float(x) for x in row])

    data = {h: np.array([r[i] for r in rows]) for i, h in enumerate(header)}

    t = data['time']
    v = data['ego_v']
    a = data['accel_cmd']
    d = data['dist_to_inter_true']
    phase = data['phase_true']
    lost = data['packet_lost']
    blackout = data['is_blackout']

    # Find blackout regions
    bo_starts, bo_ends = [], []
    in_bo = False
    for i in range(len(t)):
        if blackout[i] > 0.5 and not in_bo:
            bo_starts.append(t[i])
            in_bo = True
        elif blackout[i] < 0.5 and in_bo:
            bo_ends.append(t[i])
            in_bo = False
    if in_bo:
        bo_ends.append(t[-1])

    # ---- Figure ----
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True,
                             facecolor='white')
    fig.suptitle(f'AIN GP-MPC Simulation Results', fontsize=13,
                 fontweight='bold')

    # Velocity
    ax = axes[0]
    ax.plot(t, v, color='#1f77b4', lw=1.2, label='Ego velocity')
    ax.axhline(SET_SPEED, color='#ff7f0e', ls='--', lw=1,
               label=f'Set speed ({SET_SPEED} m/s)')
    for s, e in zip(bo_starts, bo_ends):
        ax.axvspan(s, e, color='red', alpha=0.08)
    ax.set_ylabel('Velocity (m/s)')
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(True, alpha=0.3)

    # Acceleration
    ax = axes[1]
    ax.plot(t, a, color='#d62728', lw=1.0)
    ax.axhline(0, color='gray', lw=0.5)
    ax.axhline(-3, color='gray', ls=':', lw=0.8, alpha=0.5)
    ax.axhline(3, color='gray', ls=':', lw=0.8, alpha=0.5)
    for s, e in zip(bo_starts, bo_ends):
        ax.axvspan(s, e, color='red', alpha=0.08)
    ax.set_ylabel('Acceleration (m/s\u00b2)')
    ax.grid(True, alpha=0.3)

    # Phase
    ax = axes[2]
    # Color-code the phase line segments
    for i in range(len(t) - 1):
        col = {3: '#d62728', 6: '#2ca02c', 8: '#ff7f0e'}.get(
            int(phase[i]), 'gray')
        ax.plot(t[i:i + 2], phase[i:i + 2], color=col, lw=2.5)
    for s, e in zip(bo_starts, bo_ends):
        ax.axvspan(s, e, color='red', alpha=0.08, label='V2I blackout'
                   if s == bo_starts[0] else '')
    ax.set_yticks([3, 6, 8])
    ax.set_yticklabels(['RED', 'GREEN', 'YELLOW'])
    ax.set_ylabel('Signal Phase')
    ax.set_ylim(1, 10)
    if bo_starts:
        ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Distance
    ax = axes[3]
    ax.plot(t, d, color='#9467bd', lw=1.2)
    ax.axhline(0, color='#d62728', lw=1, alpha=0.5)
    for s, e in zip(bo_starts, bo_ends):
        ax.axvspan(s, e, color='red', alpha=0.08)
    ax.set_ylabel('Distance to\nStop Line (m)')
    ax.set_xlabel('Time (s)')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save as PDF and PNG
    base = os.path.splitext(csv_path)[0]
    for ext in ('pdf', 'png'):
        out = f"{base}_plot.{ext}"
        fig.savefig(out, dpi=300, bbox_inches='tight')
        print(f"Saved: {out}")

    plt.show()


# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='AIN GP-MPC Intersection Simulation — Research Grade')
    parser.add_argument(
        '--compare', action='store_true',
        help='Generate comparison report from all logged runs')
    parser.add_argument(
        '--plot', type=str, default=None, metavar='CSV',
        help='Plot a logged time-series CSV file')
    parser.add_argument(
        '--log-dir', type=str, default=LOG_DIR,
        help=f'Log directory (default: {LOG_DIR})')
    args = parser.parse_args()

    if args.compare:
        generate_comparison_report(args.log_dir)
    elif args.plot:
        plot_log(args.plot)
    else:
        sim = IntersectionSim()
        dash = Dashboard(sim)

        print("=" * 62)
        print("  AIN GP-MPC INTERSECTION SIMULATION  —  Research Grade")
        print("=" * 62)
        print(f"  UDP:    {IP}:{PORT_SEND} (send 40B) -> "
              f"{IP}:{PORT_RECV} (recv 8B)")
        print(f"  Speed:  {INITIAL_SPEED} m/s (start) -> "
              f"{SET_SPEED} m/s (set)")
        print(f"  Rate:   {1/TIMESTEP:.0f} Hz  |  "
              f"Logs: {LOG_DIR}/")
        print(f"  Log structure:")
        print(f"    Single run:  {LOG_DIR}/{{scenario}}/{{noise}}/")
        print(f"    Batch run:   {LOG_DIR}/batch_{{timestamp}}/{{scenario}}/{{noise}}/")
        print("=" * 62)
        print("  Noise Profiles (V2X Standard Referenced):")
        for k, p in NOISE_PROFILES.items():
            print(f"    {k:.<22s} {p['standard']}")
        print("-" * 62)
        print("  Scenarios:")
        for k, s in SCENARIOS.items():
            bl = f" [{len(s['blackout_periods'])} blackout(s)]" \
                if s['blackout_periods'] else ""
            print(f"    {k:.<22s} {s['description']}{bl}")
        print("=" * 62)
        total_runs = len(SCENARIOS) * len(NOISE_PROFILES)
        print(f"\n  START:        Run with selected scenario + noise")
        print(f"  RUN & SAVE:   Auto-run to scenario end, then save log")
        print(f"  SAVE LOG:     Save current data manually")
        print(f"  BATCH RUN ALL: Run all {total_runs} combinations "
              f"({len(SCENARIOS)} scenarios × {len(NOISE_PROFILES)} noise levels)")
        print(f"  RESET:        Reset to initial conditions (cancels batch)\n")

        dash.run()
