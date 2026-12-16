# ISO 20816-3 Vibration Severity Standards and Industrial Fault Diagnostic Reference

## ISO 20816-3 Vibration Severity Zones (Industrial Machines > 15 kW and Pumps)
ISO 20816-3 evaluates broadband vibration velocity RMS (mm/s, typically 10 Hz to 1000 Hz) for industrial rotating machinery with rated power above 15 kW (and applicable industrial motor-pump sets operating between 120 rpm and 15,000 rpm).

### Group 2: Medium-Sized Machines (15 kW to 300 kW, e.g., 22 kW MG180MB / NK80-160 and 11-15 kW Motor-Pump Skids)
- **Rigid Foundation** (natural frequency above main excitation frequency):
  - **Zone A (Newly commissioned / Excellent)**: <= 1.4 mm/s RMS. Machine operates within normal healthy baseline.
  - **Zone B (Satisfactory / Acceptable for unrestricted long-term operation)**: > 1.4 to 2.8 mm/s RMS. Continue normal operation; monitor trend if rising above machine's learned healthy band.
  - **Zone C (Unsatisfactory / Alert — Restricted operation)**: > 2.8 to 4.5 mm/s RMS. Acceptable only for limited periods until remedial maintenance is scheduled. Plan corrective intervention at next scheduled stop.
  - **Zone D (Unacceptable / Danger — Damage likely)**: > 4.5 mm/s RMS. Vibration severity is sufficient to cause imminent mechanical damage. Reduce load or schedule immediate shutdown and inspection.
- **Flexible Foundation**:
  - **Zone A**: <= 2.3 mm/s RMS.
  - **Zone B**: > 2.3 to 4.5 mm/s RMS.
  - **Zone C**: > 4.5 to 7.1 mm/s RMS.
  - **Zone D**: > 7.1 mm/s RMS.

### Group 4: Centrifugal, Mixed-Flow, and Axial Pumps (> 15 kW with Separate Driver, e.g., Grundfos NK Base-Frame Mounted Motor-Pump Sets)
- **Rigid Foundation**:
  - **Zone A**: <= 2.3 mm/s RMS (healthy commissioning baseline).
  - **Zone B**: > 2.3 to 4.5 mm/s RMS (acceptable long-term; watch if trend exceeds learned normal behaviour band).
  - **Zone C**: > 4.5 to 7.1 mm/s RMS (unsatisfactory; plan maintenance soon).
  - **Zone D**: > 7.1 mm/s RMS (unacceptable; risk of seal, bearing, or impeller failure — immediate action required).

### IEC 60034-14 Factory No-Load Motor Vibration Limits (Grundfos MG160MA and MG180MB)
For AC motors with shaft height frame size `132 < H <= 280 mm` (covers both Frame 160MA and Frame 180MB):
- Grade A (standard): Free suspension <= 2.2 mm/s RMS; Rigid mounting <= 1.1 mm/s RMS.
- Grade B (special low-vibration): Free suspension <= 1.8 mm/s RMS; Rigid mounting <= 0.9 mm/s RMS.
- Factory test baselines from OEM datasheets: MG160MA (11 kW, 4-pole, 1470 rpm) measured 0.20 to 0.60 mm/s RMS free suspension; MG180MB (22 kW, 2-pole, 2950 rpm) measured 0.70 to 1.40 mm/s RMS free suspension.

## Mapping ML Model Severity Levels (0 to 6) to Engineering Urgency
The ML diagnostic pipeline (aligned with NLN-EMP 1-to-6 fault severity grading and OCP Behaviour Analytics) classifies machine health into standardized severity tiers:
- **Severity 0 (Healthy / Normal)**: No fault detected. Behaviour state Normal (`HI >= 85`, ISO Zone A/B within learned normal band). Action: routine automated monitoring.
- **Severity 1 (Incipient / Very Low)**: Early micro-defect or initial behaviour drift (`Watch` state, `HI 75-85`). Action: increase sampling/trend scrutiny, log watch item, no immediate stop required.
- **Severity 2 (Mild / Low)**: Confirmed early fault signature (`HI 65-75`, ISO Zone B). Action: inspect at next routine PM window (within 2-4 weeks), check lubrication and visual condition.
- **Severity 3 (Moderate)**: Clear fault progression (`HI 50-65`, ISO Zone B high / Zone C low). Action: schedule planned maintenance intervention within 1-2 weeks, prepare OEM spare parts kit.
- **Severity 4 (Significant / High)**: Advanced fault (`HI 35-50`, ISO Zone C). Action: prioritize repair within days, restrict peak load/speed if possible, verify temperature and oil/grease condition.
- **Severity 5 (Severe)**: Critical degradation (`HI 20-35`, ISO Zone C high / Zone D). Action: urgent shutdown planning within 24-48 hours to prevent secondary damage to shaft, casing, or windings.
- **Severity 6 (Critical / Imminent Failure)**: Extreme fault (`HI < 20`, ISO Zone D > 7.1 mm/s or rapid runaway trend). Action: immediate controlled shutdown and lockout-tagout; do not restart until full mechanical/electrical overhaul.

## Mechanical, Hydraulic, and Electrical Fault Diagnostic Playbook

### Misalignment (Shaft / Motor-Pump Coupling Misalignment)
- **Vibration Signature**: Elevated 2X shaft running speed (2X often exceeds 1X at motor DE and pump DE), high axial vibration on both motor and pump sides (often 180-degree phase shift across the coupling), elevated 1X and 3X harmonics. Envelope acceleration remains normal unless secondary bearing wear has developed.
- **Physics Check**: For 4-pole 1470 rpm unit (MG160MA / NK80-250), 1X = 24.5 Hz, 2X = 49.0 Hz. For 2-pole 2950 rpm unit (MG180MB / NK80-160), 1X = 49.2 Hz, 2X = 98.3 Hz.
- **Recommended Engineering Action**: Perform laser shaft alignment check between motor and pump across the flexible spacer coupling; inspect coupling rubber blocks / spacer sleeve for wear or dust; check baseframe mounting bolts and thermal growth; verify pipe strain on DN 100 suction and DN 80 discharge flanges.

### Unbalance (Rotor or Impeller Mass Unbalance)
- **Vibration Signature**: Dominant radial vibration at 1X shaft running speed (typically > 80% of overall energy), low axial vibration relative to radial, clean sinusoidal waveform, 90-degree phase shift between horizontal and vertical radial sensors.
- **Common Causes**: Impeller erosion/clogging/buildup, missing balance weight, bent shaft, coupling asymmetry.
- **Recommended Engineering Action**: Inspect pump impeller for fouling, debris, or uneven wear; check motor cooling fan (D215 mm) for buildup or broken blades; perform in-situ dynamic balancing or impeller replacement if damaged.

### Bearing Faults (Inner Race, Outer Race, Ball/Roller, Cage, Grease Contamination)
- **Vibration Signature**: High-frequency impacting in envelope demodulation spectrum (`gE`) and elevated kurtosis/crest factor prior to velocity RMS rise. Characteristic defect frequencies:
  - BPFO (Ball Pass Frequency Outer race): stationary load-zone impacts, harmonics of BPFO.
  - BPFI (Ball Pass Frequency Inner race): BPFI harmonics modulated with 1X sidebands.
  - BSF (Ball Spin Frequency) and FTF (Fundamental Train / Cage Frequency).
  - **Grease Contamination / Lubrication Starvation**: Broadband high-frequency noise floor elevation (1 kHz to 10+ kHz), rising bearing temperature, erratic friction spikes before discrete BPFO/BPFI peaks lock in.
- **OEM Bearing Reference**:
  - Motor MG160MA (11 kW): DE and NDE bearings `6309.Z.C4`, lubricant `UNIREX N3`, 13 g, relubrication every 14,000 h at 40 C (3,500 h at 60 C). Spare bearing kit: `96796674`.
  - Motor MG180MB (22 kW): DE and NDE bearings `6310.Z.C4`, lubricant `UNIREX N3`, 15 g, relubrication every 8,000 h.
  - Pump NK80-250: Pump bearing kit `96579599` (includes ball bearings pos 53/54, EPDM O-rings, V-rings).
  - Pump NK80-160: Pump bearing kit `96579598` (includes ball bearings pos 53/54, EPDM O-rings, V-rings).
- **Recommended Engineering Action**: For grease contamination at Severity 1-2, flush/regrease with UNIREX N3 per OEM quantity and check V-ring/seal integrity; for confirmed race/ball spalling (Severity >= 3), schedule bearing kit replacement using the NK back pull-out design (remove spacer coupling, bearing bracket bolts, and bracket without disturbing pipework).

### Loose Foot and Soft Foot (Mechanical Looseness)
- **Vibration Signature**: Multiple shaft-speed harmonics (1X, 2X, 3X, 4X, ... up to 10X) and sometimes 0.5X sub-harmonics; directional vibration amplification on the loose corner; high sensitivity to bolt torque changes. Soft foot twists the motor frame, often mimicking misalignment or causing elevated 2X line frequency (100 Hz) due to air-gap distortion.
- **Recommended Engineering Action**: Inspect and torque-check all motor foot bolts, bearing bracket support foot bolts, and ISO 3661 steel baseframe anchor bolts; perform feeler-gauge soft-foot check and shim appropriately; verify shaft alignment after correcting soft foot.

### Coupling Wear
- **Vibration Signature**: Elevated 1X, 2X, and 3X harmonics with fluctuating amplitude under load changes, axial vibration spikes, and audible knocking during start/stop transients.
- **OEM Spare Parts**: Grundfos flexible spacer coupling uses 6 rubber blocks (pos 89), spacer sleeve, and parallel key. NK80-250 Coupling Kit: `96579802`; NK80-160 Coupling Kit: `96579755`.
- **Recommended Engineering Action**: Stop pump, remove coupling guard, inspect elastomeric rubber blocks for cracking, compression set, or elastomer debris; replace worn coupling kit and verify shaft-to-shaft gap and alignment.

### Cavitation (Hydraulic Pump Fault)
- **Vibration Signature**: High-frequency random broadband noise (typically 1 kHz to 10 kHz), crackling/gravel sound, fluctuating discharge pressure and flow, elevated energy around Vane Pass Frequency (VPF = number of impeller vanes x shaft RPM / 60) with broadband sideband skirt.
- **Common Causes**: Insufficient Net Positive Suction Head Available (NPSHa < NPSHr), partially closed suction valve, clogged suction strainer, air ingress at suction flange (DN 100) or shaft seal (`BQQE` SiC/SiC EPDM), excessive flow beyond Best Efficiency Point (BEP), high liquid temperature.
- **Recommended Engineering Action**: Verify suction tank level, suction line pressure, and NPSH margin; open suction valve fully and clean strainer; check operating point against NK80-250 / NK80-160 Q-H curve (NK80-250 rated 120.3 m3/h at 23.28 m head); throttle discharge slightly if running far right of BEP; inspect BQQE mechanical seal for air leakage.

### Impeller Damage (Hydraulic / Mechanical Pump Fault)
- **Vibration Signature**: Prominent Vane Pass Frequency (VPF) peak and 2xVPF harmonics, often accompanied by elevated 1X radial vibration (mass unbalance from eroded/broken vane) and hydraulic head/flow drop at constant speed and motor current change.
- **OEM Reference**: Cast-iron impeller (EN-GJL-200 / ASTM class 30), brass wear ring. NK80-250 nominal diameter 250 mm (actual 270 mm); NK80-160 actual diameter 167 mm.
- **Recommended Engineering Action**: Compare measured head/flow/power against OEM pump curve; pull bearing bracket and impeller assembly via back pull-out design; inspect impeller vanes and brass wear ring clearances for cavitation pitting, erosion, or cracking; replace impeller/wear ring if out of tolerance.

### Bent Shaft
- **Vibration Signature**: High 1X and 2X axial vibration (often with 180-degree axial phase difference from one end of the machine to the other) combined with elevated 1X radial vibration. Unlike pure unbalance, axial vibration is prominent.
- **Recommended Engineering Action**: Measure shaft runout with a dial indicator at coupling hub and shaft extension (stainless steel EN 1.4301 / AISI 304 shaft, 32 mm at coupling for NK80-250); verify thermal distortion vs permanent bend; replace shaft if runout exceeds OEM tolerance.

### Broken Rotor Bar (Electrical Motor Fault)
- **Vibration Signature & MCSA (Motor Current Signature Analysis)**: Sidebands around the 50 Hz supply line frequency at `f_s * (1 +/- 2 * s)` in motor phase current (where `s` is rotor slip, e.g., for 1470 rpm at 1500 rpm sync, `s = 0.02`, pole-pass frequency `2*s*f_s = 2 Hz`, sidebands at 48 Hz and 52 Hz) plus pole-pass sidebands around 1X vibration and 2x line frequency (100 Hz). Severity increases with load and number of broken bars (1 to 4 bars).
- **Recommended Engineering Action**: Perform loaded MCSA verification (sideband amplitude relative to fundamental in dB); monitor motor current stability and winding PTC temperature (160 C limit); schedule rotor inspection/replacement if sideband amplitude exceeds -45 dB to -35 dB or multiple bars are indicated.

### Stator Winding Short (Inter-Turn / Inter-Coil Electrical Fault)
- **Vibration Signature & Electrical Signature**: Strong 2x line frequency (100 Hz for 50 Hz supply) radial vibration that drops instantaneously upon power cutoff, current phase unbalance across 3 phases, rising stator temperature approaching PTC 160 C threshold, and negative-sequence current increase.
- **Recommended Engineering Action**: Measure 3-phase current balance and phase-to-phase winding resistance; perform insulation resistance (Megger) and surge comparison testing; verify PTC thermistor trip circuit; de-energize immediately at Severity >= 4 to prevent catastrophic stator burnout.
