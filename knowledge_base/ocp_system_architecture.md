# OCP Predictive Vibration Monitoring System Architecture

## Overview and Value Proposition
The OCP Predictive Maintenance Initiative provides a 100% in-house OCP predictive vibration monitoring solution that catches rotating equipment faults before they stop production. It combines in-house MEMS sensors, a DIN-rail acquisition box, a behaviour analytics platform, and specialist AI diagnostic models paired with an LLM engineering assistant.
- Estimated economic gain: approximately 1.4 MDH per year for a 20-machine pilot.
- Hardware cost: approximately 5 kDH per measurement point in-house versus approximately 20 kDH per point for commercial systems (~4x cheaper), with zero third-party software licences.

## Hardware: In-House Vibration Sensor
- Physical envelope: 31 mm diameter x 23.5 mm height, mounted via a 20 mm diameter magnet (fitted in seconds, no drilling required).
- Construction: shielded cable (one cable per sensor to the acquisition box), locking JST plug on top of cap, cap with X, Y, Z axis orientation marks so axis directions are always known, accelerometer board on a rigid floor (1 or 3 axes).
- Sensor bandwidth and detectable faults:
  - ADXL345 (prototype, 1.6 kHz bandwidth): detects unbalance, misalignment, mechanical looseness, and belt faults (10 Hz to ~1 kHz).
  - ADXL1005 (target sensor, ~6 kHz on magnet): covers common mechanical and hydraulic faults including unbalance, misalignment, looseness, belts, gear mesh frequency (GMF), and vane pass frequency (VPF).
  - IEPE / stud-mounted accelerometer (later phase, 10 to 20 kHz bandwidth): extends high-frequency coverage to early bearing wear and high-frequency resonance demodulation.

## Hardware: Acquisition Box
- Channels: 12 channels per box (4 sensor inputs x 1 or 3 axes each).
- Core hardware: ESP32-S3 / STM32 microcontroller with local memory buffering if the plant network goes offline.
- Enclosure and mounting: 110 x 70 x 32 mm, clips directly onto a DIN rail inside the electrical cabinet.
- Power and connectivity: 24 V DC terminal (standard cabinet supply), wired Ethernet RJ45 to the plant network, status LEDs for power, network, and measuring.
- Installation workflow (4 steps, no drilling, no Wi-Fi, no on-site software): (1) Clip box on DIN rail, (2) Snap magnetic sensors on machine, (3) Plug in sensors, Ethernet, and 24 V DC, (4) Platform pushes settings and data streams automatically.

## Software: Behaviour Analytics Pipeline
Behaviour analytics judges a window of measurements against each machine's own learned healthy behaviour across operating speed and load, rather than comparing a single point to a fixed alarm setpoint. This detects degradation weeks earlier (providing time to plan preventive maintenance instead of reactive corrective repair) and lowers false alarms.
1. Window normalization: compute residual `r = p - x(speed, load)` so speed and load variations are removed ("faster is not faulty").
2. Four statistical scores per feature per window: Level, Spread, Exceedance, and Shape.
3. Score fusion: Mahalanobis distance `H_t = (s_t - mu)^T Sigma^-1 (s_t - mu)` producing a single anomaly score against healthy baseline windows.
4. Persistence filtering: CUSUM chart on `H_t` (`C_t`) so a single transient bad window does not trigger a false alarm.
5. Decision states:
   - Normal: `H_t <= h*` and `C_t <= h`
   - Watch: `H_t > h*` (early warning / elevated deviation)
   - Abnormal: `C_t > h` (persistent degradation confirmed; triggers specialist AI diagnosis)
6. Explainability and Health Index: `HI_t = 100 * exp(-H_t / h*)` mapping health score (0 to 100) to remaining useful life (RUL) / days-to-alarm forecast, while the top contributing feature scores name the physical cause.

## Software: Specialist AI Models and Orchestrator
- Data inputs: 3-axis vibration, motor phase current, shaft speed (RPM), load, temperature, machine configuration metadata (bearings, gears, pump vanes), and historical work orders (used as confirmed fault labels).
- Signal processing (physics-based, no training): order tracking, envelope demodulation, time synchronous averaging (TSA), and analytical fault frequency calculation (BPFO, BPFI, BSF, FTF, GMF, VPF).
- Shared encoder: one vibration foundation model (1D-CNN + Transformer, self-supervised) with Domain-Adversarial Neural Network (DANN) adaptation to transfer from lab test rigs to industrial field machines and across speeds.
- Specialist ML models:
  - Motor model: rotor bar, stator winding short, eccentricity (CNN on vibration + motor current, sideband features).
  - Pump model: cavitation, impeller damage, unbalance (CNN-BiLSTM with physics loss at vane pass frequency VPF).
  - Gearbox model: tooth crack, pitting, wear (TSA + attention on gear mesh frequency GMF and sidebands).
  - Bearing model: inner race, outer race, ball, cage (Physics-Informed Neural Network PINN loss on BPFO, BPFI, BSF, FTF; flags unknown faults).
- Orchestrator:
  - Router: maps machine type to relevant specialist models and executes when behaviour analytics alarms.
  - Fusion: calibrates fault probabilities and performs cross-model consistency checks.
  - LLM Agent Governance Rule: the LLM agent reads ISO 20816 standards, OEM manuals/datasheets, and historical work orders; **it explains and recommends actions, and NEVER diagnoses independently**. Diagnosis (fault presence, fault type, confidence, severity, health index) comes strictly from the ML models and physics checks; the maintenance analyst confirms or rejects to create new ground-truth labels.

## Example Platform Diagnostic Output (P-102 Pump Train)
- Asset: P-102 Pump train (Motor 132 kW, 1475 rpm, Bearings 6316/6313, Pump 6 vanes, Flexible coupling).
- Indicators: Velocity RMS 3.9 mm/s (+36%), Acceleration peak 1.2 g (normal), Envelope 0.8 gE (normal), 2X/1X ratio 1.65 (high), Crest factor 3.1 (normal), Temperature 58 C (normal).
- AI diagnosis: Misalignment (Motor-pump coupling) at 82% confidence; other hypotheses: Mechanical looseness 9%, Bearing defect (BPFO) 4%.
- Evidence & rules checked: 2X above 1X at motor DE (2X = 49.2 Hz, 3.3 mm/s), high axial vibration on both sides, behaviour change at day 74 at same load; ISO 20816-3 zone B (below fixed 4.5 mm/s alarm); envelope normal indicating bearings not involved.
- Forecast and action: Health 74/100; at current trend velocity reaches alarm level in ~12 days; recommended action: check coupling alignment at the next planned stop within 2 weeks.
