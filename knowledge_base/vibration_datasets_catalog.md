# Vibration Datasets Catalog for Motors, Pumps, and Gearboxes

## Quick Picks by Machine Type
- **Motor**: Start with Paderborn KAt (real and artificial bearing damage, vibration plus motor current, several operating conditions). Add next: ZZU-MCC5 motor, KAIST multi-sensor, and CWRU as a pipeline sanity check.
- **Pump**: Start with NLN-EMP navy motor-pump set (the only public dataset with real industrial centrifugal pumps, hydraulic faults such as cavitation and impeller damage, motor electrical faults, and 1 to 6 severity levels). Add next: VBL-VA001 and UCI hydraulic (pump leakage). Note: pump vibration data is scarce; plan on collecting plant pump data or using transfer learning from motor and bearing datasets.
- **Gearbox**: Start with MCC5-THU gearbox (varying speed and load, 3 severity levels per fault, compound gear plus bearing faults). Add next: Tecnalia, LASPI, and NREL GRC for real-scale validation.

## Motor and Bearing Datasets
- **NLN-EMP Navy Motor-Pump Set (Royal Netherlands Navy, Univ. of Twente, 4TU)**:
  - Machines: 11 kW motor (MG160MA class) with Grundfos NK80-250 pump at 1470 rpm (50%, 75%, 100% speed), and 22 kW motor (MG180MB class) with Grundfos NK80-160 pump at 2950 rpm (70% speed), VFD-driven.
  - Signals: 5 accelerometers on motor and pump bearings, 3 phase currents, 3 phase voltages, sampled at 20 kHz (CSV in .7z, 60 s every 5 min, CC0 1.0).
  - Faults and severities (1 to 6 severity levels): motor and pump bearing faults (including grease contamination), loose foot, soft foot, impeller damage, stator short, broken rotor bar, misalignment, unbalance, coupling wear, cavitation, bent shaft.
  - Best use & caveats: Clear first choice for motor-pump diagnosis with real centrifugal pumps, hydraulic faults, electrical faults, and graded 1-6 severities. Only two machines, so validate generalization by training on one unit and testing on the other.
- **Paderborn KAt**: Vibration + 2 motor phase currents + speed, torque, radial load, temperature at 64 kHz; 4 operating conditions (1500 and 900 rpm); 6 healthy, 12 artificial, 14 real accelerated-life damaged 6203 bearings. Best all-round motor bearing dataset; enables realistic transfer testing (train on artificial damage, test on real damage).
- **CWRU (Case Western Reserve University)**: Drive-end and fan-end accelerometers at 12 kHz and 48 kHz; 2 hp motor, 0-3 hp load, 1797-1720 rpm; seeded EDM inner race, ball, outer race faults (0.007 to 0.040 in). Universal pipeline sanity-check benchmark; split strictly by load or file, never by random window to avoid data leakage.
- **MaFaulDa (UFRJ)**: 2 triaxial accelerometers, tachometer, microphone (8 channels) at 50 kHz; 1,951 runs from 737 to 3,686 rpm; normal, imbalance (6-35 g), horizontal misalignment (0.5-2 mm), vertical misalignment (0.51-1.9 mm), bearing faults (outer, ball, inner). Best for shaft-level faults across wide speed range.
- **KAIST Multi-Sensor (Varying Load)**: x/y vibration on 2 housings (25.6 kHz), acoustic (51.2 kHz), temperature, 3-phase current; loads 0, 2, 4 Nm; normal, inner/outer race (0.3, 1.0, 3.0 mm), misalignment, unbalance. Good for multimodal models with controlled severities (CC BY 4.0).
- **KAIST PMSM Stator Faults**: 1 accelerometer (25.6 kHz) and 3-phase current (100 kHz); 1, 1.5, 3 kW PMSMs at 3000 rpm; inter-turn and inter-coil stator shorts (0.7% to 37.7% fault ratio).
- **ZZU-MCC5 Motor (Zhengzhou, Tsinghua)**: Triaxial drive-end accelerometer, 3 currents, key-phase speed at 12.8 kHz; widest fault list including bearing (inner, outer, ball), bent rotor, broken bar, misalignment, unbalance, stator short, voltage imbalance, plus compound faults (CSV, CC BY 4.0).
- **Broken Rotor Bar (USP, IEEE DataPort)**: 5 accelerometers, 3-phase voltage and current; 1 hp motor across 8 loads (12.5% to 100%); healthy and 1 to 4 broken rotor bars. Good for rotor bar severity; sensor bandwidth limited to 5-2000 Hz.
- **Run-to-Failure Bearing Sets (NASA IMS, XJTU-SY, FEMTO-ST PRONOSTIA)**: Sampled at 20-25.6 kHz; accelerated or natural bearing failures. Use for remaining-useful-life (RUL) prognostics rather than multi-class fault classification.

## Pump Datasets
- **VBL-VA001 (ITS Surabaya, Zenodo)**: Triaxial accelerometer at 20 kHz on small Panasonic GP-129JXK domestic water pump (4,000 CSV x 5 s, 3.8 GB, CC BY 4.0); normal, bearing outer race, 3 mm misalignment, unbalance. Clean for mechanical pretraining, no hydraulic faults.
- **UCI Hydraulic System (ZeMA)**: Vibration at 1 Hz (trend value, not waveform), pressures/motor power at 100 Hz, flows, temperatures; 2,205 cycles of 60 s; internal pump leakage (none, weak, severe) plus cooler, valve, accumulator states (CC BY 4.0).
- **CIRA Industrial Multistage Pumps & Smart Water Pumps (Zenodo)**: Field baselines from real industrial plants (e.g., 3 x 110 kW 7-stage pumps at 1 Hz); normal operation only / system events; useful for anomaly detection false-alarm validation.

## Gearbox Datasets
- **MCC5-THU Gearbox (Tsinghua)**: 2 triaxial accelerometers, input torque, key-phase speed at 12.8 kHz; 2.2 kW 2-stage parallel gearbox at 1000/2000/3000 rpm with varying load or 10/20 Nm with varying speed; healthy, missing tooth, wear, pitting, crack, broken tooth (3 severities each), and 2 compound tooth + bearing faults (240 CSV x 60 s, CC BY 4.0).
- **Tecnalia Gearbox**: 8 accelerometers, tachometer, 2 encoders, torque, 2 currents, axial force at 20.48 kHz; speed ramps, load ramps, combined; healthy, broken tooth, bearing outer race, combined (CC BY 4.0).
- **LASPI Gearbox (FEMTO-ST)**: 3-phase current/voltage + 1 accelerometer at 25.6 kHz; 1500/2100/2700 rpm x 0-75% load; 7 states (healthy, 2 gear faults, inner/outer race, 2 combined).
- **NREL GRC Wind Turbine Gearbox**: 8 accelerometers + high-speed shaft RPM at 40 kHz; 750 kW real-scale gearbox with genuine field loss-of-oil damage (scuffing, fretting, dents, overheating). Use for real-scale validation rather than training.
- **UConn Gearbox (UoC)**, **PHM 2009**, **SEU**, **Ferrara & Pretoria Planetary**: Useful for severity benchmarks (UConn 5 severities), spur/helical generalization (PHM 2009), and planetary crack prognostics (Ferrara/Pretoria).

## ML Training and Validation Best Practices
1. Never split train and test by random windows from the same recording; always split by bearing, run, load, or machine to prevent data leakage.
2. Test cross-domain generalization: train on one load/speed and test on another, or train on artificial damage and test on real damage.
3. Resample signals to a common rate and normalize by shaft speed (order analysis) before combining datasets.
4. For centrifugal pumps, pretrain on motor and bearing datasets, then fine-tune on NLN-EMP and site-specific OCP pump data.
5. Verify dataset licences before commercial deployment (CWRU, Paderborn, SEU, XJTU-SY, and Pretoria do not explicitly state licences).
