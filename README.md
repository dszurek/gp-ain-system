# GP-MPC for Autonomous Intersection Navigation

### Robust eco-driving through signalized intersections under degraded V2I communication

<p align="center">
  <em>A Gaussian-Process–based Model Predictive Control (GP-MPC) framework that lets a connected
  vehicle navigate traffic-signal intersections safely and efficiently — even when the
  Vehicle-to-Infrastructure (V2I) radio link is noisy, stale, or completely lost.</em>
</p>

<p align="center">
  <img alt="MATLAB/Simulink" src="https://img.shields.io/badge/MATLAB%2FSimulink-R2024b-orange">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-blue">
  <img alt="Sample rate" src="https://img.shields.io/badge/Control%20rate-10%20Hz-green">
  <img alt="Status" src="https://img.shields.io/badge/validation-35%20configs%2C%200%20red--light%20violations-success">
</p>

---

## What is this?

When a connected vehicle approaches a traffic light, it can use broadcast **Signal Phase and
Timing (SPaT)** data to glide through on green or coast smoothly to a stop — saving energy and
avoiding hard braking. This works beautifully *when the radio link is reliable*. In the real
world it often isn't: packet-loss rates of **10–30 %** are common beyond ~100 m, and multi-second
blackouts happen during infrastructure handoffs.

Most published intersection controllers assume perfect V2I. When the signal drops they either
**freeze** (overly conservative) or **keep trusting stale data** (potentially unsafe). Neither is
acceptable for a production vehicle.

**This project closes that gap.** It predicts the missing signal-timing information with a
Gaussian Process (GP) that also reports *how confident it is*, and then routes that confidence
through the entire control stack so the car automatically becomes more cautious exactly when —
and only when — it should.

> This is the research behind the **Year-4 EcoCAR EV Challenge Final Technical Report**, developed
> at **The University of Alabama**. The full paper lives in [`ain_paper/`](ain_paper/).

---

## The core idea: confidence as the connective signal

The novel contribution is a **dual-role uncertainty bridge**. A single number — the GP's
**predictive variance** (σ²) — does two jobs at once:

1. It **modulates the state machine's mode selection** (trust the prediction, add margin, or
   force a stop), and
2. It **tightens the MPC's safety constraints** in proportion to uncertainty.

Prior work has used GPs for prediction *or* MPC for control, but not wired GP uncertainty into
**both** a state machine **and** an MPC simultaneously as a continuous confidence signal. That
end-to-end, uncertainty-aware pipeline is what's new here.

---

## How it works

```mermaid
flowchart LR
    V2I["V2I / SPaT<br/>(UDP, 10 Hz)"] --> VM["Validity<br/>Monitor"]
    VM -->|is_valid, σ²| SW["GP<br/>Switch"]
    SW --> SM["State<br/>Machine"]
    SM -->|v_ref, d_safe, mode| MPC["Nonlinear<br/>MPC"]
    MPC --> A(["a_cmd<br/>(m/s²)"])
    GP["GP Model<br/>(μ, σ²)"] -.->|t_change prediction| SW
    SW -. σ² .-> SM
    classDef gp fill:#e7f7e7,stroke:#3a3;
    class GP gp;
```

| Stage | What it does | Implementation |
|-------|--------------|----------------|
| **Validity Monitor** | Flags `is_valid` from message staleness, latches the last good signal timing, and grows uncertainty σ² = σ²_base·(1 + β·Δt) the longer the link stays down. | `v2i_validity_monitor.m` |
| **GP Switch** | Passes the raw signal timing when the link is healthy; substitutes the GP's prediction during a blackout. | native Simulink Switch + RegressionGP Predict block |
| **GP Model** | A **5-feature Automatic Relevance Determination (ARD)** Gaussian Process predicts *time-to-next-phase-change* during outages and outputs predictive variance as a confidence measure. | `train_ain_gp.m` → `gpModel.mat` |
| **State Machine** | Translates V2I + confidence into a velocity reference, distance constraint, and operating **mode** (Cruise / Stop / GLOSA). Includes a 3-sample phase filter and a committed-stop latch for safety. | `AIN_State_Machine.m` |
| **Nonlinear MPC** | Tracks the reference velocity with a two-state longitudinal model and a kinematic braking constraint that hardens as confidence drops. | `ain_mpc_setup.m`, `intersectionConstraints.m` |

### The Gaussian Process

During a blackout, ego velocity is always known (from the CAN bus), phase can be held, and
distance can be dead-reckoned — but **time-to-phase-change cannot be extrapolated**, because the
light may have changed while the radio was down. The GP learns it from five features available
*during* the outage:

```
z = [ v_ego,  d_int_dr,  phi_last,  t_ds_last,  Δt ]
      speed   dead-      last       last        time since
              reckoned   known      known       last valid
              distance   phase      timing      update
```

An ARD squared-exponential kernel learns a separate length scale per feature (so it discovers,
for example, that predictions should degrade as `Δt` grows), trained via marginal-likelihood
maximization with MATLAB's `fitrgp`.

### Three confidence regimes

| Predictive variance σ² | Behavior |
|------------------------|----------|
| **≤ 2.0** (high confidence) | GP fully trusted — GLOSA and cruise proceed normally. |
| **2.0 – 5.0** (moderate) | Prediction used, but with increased MPC safety margins. |
| **> 5.0** (low confidence) | Conservative stop forced regardless of the predicted phase. |

### Defense-in-depth safety

Safety never rests on a single mechanism:

- **Phase filter** — requires 3 consecutive identical readings (0.3 s) before accepting a phase
  change, rejecting single-sample corruption.
- **Committed-stop latch** — once stopping near the line, noisy distance inflation can't restart
  forward motion; only a confirmed **green** releases it.
- **Dual-layer braking** — the state machine plans a *comfortable* 1.5 m/s² deceleration while the
  MPC enforces a *hard* 2.5 m/s² kinematic constraint, so comfort and the safety guarantee are
  never tightened at the same time.

---

## Results

Validated across **35 configurations** — 7 driving scenarios × 5 V2I noise profiles, each
referenced to a published wireless standard (IEEE 802.11p, SAE J2945/1, ETSI ITS-G5).

| Result | Value |
|--------|-------|
| 🛑 **Red-light violations** | **0** across all 35 runs — including 33.1 % effective packet loss and 21 s cumulative blackout |
| 🚗 **Throughput preserved** | Average velocity within **1.1 %** of baseline (12.32 → 12.18 m/s) |
| 🛋️ **Bounded comfort loss** | ISO 2631-1 comfort index degrades only **13.7 %** ideal → severe (1.43 → 1.63), and *saturates* beyond IEEE-Degraded noise |
| ⚡ **Eco-driving payoff** | GLOSA scenario achieves a **38.4 %** energy reduction vs. the mean |

The statistical signature is exactly what a well-designed uncertainty-adaptive controller should
produce — comfort/energy degrade gracefully with packet loss while velocity tracking stays
**statistically invariant**:

| Metric vs. packet loss | Pearson *r* | *p*-value |
|------------------------|:-----------:|:---------:|
| Comfort index (ISO 2631-1) | **+0.676** | < 0.001 |
| RMS jerk | **+0.683** | < 0.001 |
| Energy proxy (J/m) | +0.485 | 0.003 |
| Average velocity | −0.065 | 0.711 (n.s.) |
| Velocity RMSE | +0.060 | 0.732 (n.s.) |

> The framework preserves **macro-level efficiency** while accepting graceful, bounded
> **micro-level** degradation under poor communication.

A full set of analysis figures (performance heatmaps, GP-blackout behavior, safety summaries,
degradation waterfalls, phase portraits, and more) is generated by the analysis pipeline — see
[`CAVSys/python-scripts/AIN/analysis_output/`](CAVSys/python-scripts/AIN/analysis_output/).

---

## Test scenarios & noise profiles

<table>
<tr><th>Scenario</th><th>What it stresses</th></tr>
<tr><td>Red Light Stop</td><td>Smooth deceleration to a stop</td></tr>
<tr><td>GLOSA Advisory</td><td>Red→green arrival optimization</td></tr>
<tr><td>Green Cruise</td><td>Uninterrupted pass-through</td></tr>
<tr><td>Dilemma Zone</td><td>Yellow at 120 m — commit or stop</td></tr>
<tr><td>V2I Blackout</td><td>8 s signal loss mid-approach</td></tr>
<tr><td>Urban Corridor</td><td>5 intersections, mixed phases</td></tr>
<tr><td>GP Stress Test</td><td>Multiple blackouts, maximum GP reliance</td></tr>
</table>

| Noise profile | σ_dist | σ_time | Phase err. | Packet loss | Reference standard |
|---------------|:------:|:------:|:----------:|:-----------:|--------------------|
| Ideal | 0.0 m | 0.0 s | 0.0 % | 0.0 % | Baseline |
| ETSI Nominal | 1.5 m | 0.2 s | 0.5 % | 2.0 % | ETSI ITS-G5 |
| SAE Urban | 3.0 m | 0.8 s | 2.0 % | 10.0 % | SAE J2945/1 |
| IEEE Degraded | 5.0 m | 2.0 s | 5.0 % | 20.0 % | IEEE 802.11p |
| Severe | 8.0 m | 3.0 s | 10.0 % | 30.0 % | Stress test |

---

## Repository layout

```
.
├── ain_paper/                         # Research paper (LaTeX) + figures
│   └── ain_ftr_sae.tex                # Final Technical Report (SAE format)
│
└── CAVSys/
    ├── gpModel.mat                    # Trained 5-feature ARD GP
    ├── v2i_training_data.mat          # Training features + labels
    │
    ├── model/AIN/Research/            # ── Control stack (MATLAB/Simulink) ──
    │   ├── AIN_research.slx           #   Simulink test harness
    │   ├── AIN_State_Machine.m        #   Mode/decision logic
    │   ├── ain_mpc_setup.m            #   Nonlinear MPC configuration
    │   ├── intersectionConstraints.m  #   Kinematic braking constraint
    │   ├── v2i_validity_monitor.m     #   Drop detection + uncertainty growth
    │   ├── train_ain_gp.m             #   GP training script
    │   ├── test_ain_state_machine.m   #   State-machine unit tests
    │   ├── ain_logs.csv / *_noisy.csv #   Training data (clean + corrupted)
    │   └── corrupt_csv.py             #   Noise-injection utility
    │
    └── python-scripts/AIN/            # ── Validation environment (Python) ──
        ├── ain_intersection_simulation.py   # Standards-referenced V2I sim (UDP)
        ├── ain_vehicle_test.py              # Vehicle-in-the-loop test driver
        ├── batch_analysis.py                # 35-config batch + figure/table generation
        └── udp_visualizer.py                # Live UDP signal visualizer
```

The Simulink controller and the Python simulator talk over the **same UDP protocol** (5 doubles /
40 bytes per intersection at 10 Hz), so signal conditioning is identical between simulation and the
deployed controller.

---

## Getting started

### Prerequisites

- **MATLAB / Simulink R2024b** with the **Model Predictive Control Toolbox** and the
  **Statistics and Machine Learning Toolbox** (`fitrgp`, `nlmpc`).
- **Python 3.11** with `numpy` and `scipy` (for the validation simulator).

### Run the controller (MATLAB/Simulink)

```matlab
% 1. Open the MATLAB project (sets paths, opens models)
open('CAVSys/CAVSystem.prj')

% 2. (Re)train the GP — optional; a trained gpModel.mat is included
cd CAVSys/model/AIN/Research
train_ain_gp

% 3. Build the MPC controller object + parameter bus
ain_mpc_setup

% 4. Open and simulate the AIN test harness
open_system('AIN_research.slx')
```

### Run the validation simulator (Python)

```bash
cd CAVSys/python-scripts/AIN

# Single scenario over UDP (drives the Simulink harness)
python ain_intersection_simulation.py

# Full 35-configuration sweep + figures and LaTeX tables
python batch_analysis.py
```

### Verify the decision logic

```matlab
cd CAVSys/model/AIN/Research
run('test_ain_state_machine.m')   % state-machine unit-test suite
```

---

## Configuration reference

| MPC parameter | Value |  | State-machine constant | Value |
|---------------|:-----:|--|------------------------|:-----:|
| Prediction / control horizon | 30 / 10 |  | Phase-confirm steps | 3 (0.3 s) |
| Output / input / rate weight | 2.0 / 0.05 / 0.8 |  | Stop buffer | 0.5 m |
| Acceleration limits | ±3.0 m/s² |  | Comfortable decel. | 1.5 m/s² |
| Velocity limits | 0–20 m/s |  | GLOSA arrival buffer | 2.5 s |
| Constraint braking / margin | 2.5 m/s² / 5.0 m |  | σ² thresholds (mod / high) | 2.0 / 5.0 |

All components run at **10 Hz** (Ts = 0.1 s).

---

## Limitations & future work

- **Longitudinal only** — lateral path planning is out of scope (future coupling work).
- **Point-mass dynamics** — a two-state model; higher-fidelity powertrain effects (drivetrain
  lag, regenerative-braking limits) would refine energy numbers.
- **Offline GP** — trained once on simulation logs, no online adaptation to intersection-specific
  signal patterns yet.
- **Single-vehicle** — no surrounding traffic / queue effects in the current evaluation.
- Future directions include online GP adaptation, full-ADAS rate limiting, lateral coupling, and
  powertrain-aware MPC with regenerative braking for EV deployment.

---

## Citation

If you use this work, please cite the technical report:

```bibtex
@techreport{szurek2026gpmpc_ain,
  title   = {Gaussian Process-Based Model Predictive Control for Robust Autonomous
             Intersection Navigation Under Degraded V2I Communication},
  author  = {Szurek, Daniel and Thirumala Setty, Chanakya and Hall, Conner and
             Yoon, Hwan-Sik and Puzinauskas, Paulius},
  institution = {The University of Alabama},
  note    = {EcoCAR EV Challenge, Year 4 Final Technical Report},
  year    = {2026}
}
```

---

## Authors & acknowledgments

**Department of Computer Science** — Daniel Szurek, Chanakya Thirumala Setty, Conner Hall

**Department of Mechanical Engineering** — Hwan-Sik Yoon, Paulius Puzinauskas

*The University of Alabama, USA*

This work was submitted as the Year-4 Final Technical Report of the **EcoCAR EV Challenge** for The University of Alabama,
sponsored by the **U.S. Department of Energy (DOE)**, **General Motors (GM)**, and **MathWorks**,
and managed by **Argonne National Laboratory (ANL)**.

---

## License

This research is released for academic and educational use. A formal `LICENSE` file should be
added before public redistribution; until then, please contact the authors regarding reuse.
