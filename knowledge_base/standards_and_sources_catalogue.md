# Audited Standards Catalogue, Source Governance, and Technical Guardrails

## ISO Standards Catalogue (Metadata and Scope Only — Licensed Full Text Required)
Verified against official ISO catalogue entries on 2026-12-16. These entries provide **edition, status, and scope metadata only**; full licensed standards are not ingested, so full numerical tables or step-by-step diagnostic procedures must NOT be inferred from catalogue abstracts.

### STD-01: ISO 13373-9:2026 — Diagnostic Techniques for Electric Motors
- **Edition & Status**: Edition 2, published 2026-08. **Replaces ISO 13373-9:2017** (ISO 13373-9:2017 is no longer the latest edition).
- **Scope & Limitation**: Vibration diagnostic techniques mostly for electric motors above 15 kW; voltage and current electrical diagnosis is outside its scope (see ISO 20958). Catalogue metadata only — full licensed text required for detailed procedures. [Finding F05]

### STD-02: ISO 20958:2013 — Electrical Signature Analysis of Three-Phase Induction Motors
- **Edition & Status**: Edition 1, published 2013-08 (confirmed 2023).
- **Scope & Limitation**: Electrical signature analysis (current/voltage) for three-phase induction motors. Requires appropriate phase electrical measurements (cannot identify an unbalanced supply phase from accelerometer vibration alone). Do not generalize to every motor type without checking applicability. [Finding F05]

### STD-03: ISO 20816-3:2026 — Industrial Machine Vibration Evaluation
- **Edition & Status**: Edition 2, published 2026-10. **Replaces ISO 20816-3:2022**.
- **Scope & Limitation (Finding F05)**: Evaluates overall broadband vibration severity on industrial machines. **Scope expressly excludes diagnostic evaluation of rolling bearings and gears.** Being inside an acceptable overall vibration zone (Zone A or B) does NOT rule out rolling-bearing or gear damage, because early bearing defects appear in high-frequency envelope/impacting energy before raising overall velocity RMS. Always check machine/coupling applicability.

### STD-04, STD-05, and STD-06: Pump Vibration, Bearing Damage Classification, and Diagnostic Framework
- **STD-04 — ISO 10816-7:2009**: Rotodynamic pumps for industrial applications (> 1 kW); Edition 1 (2009-02), stage 90.92 (scheduled for revision). Check future replacement before production limit ingestion.
- **STD-05 — ISO 15243:2017**: Rolling bearings — Damage and failures; Edition 2 (2017-03), stage 90.92. Covers visual inspection damage classification; visual damage mode does NOT independently confirm root cause from vibration alone.
- **STD-06 — ISO 13379-1:2025**: Data interpretation and diagnostics techniques — General guidelines; Edition 2 (2025-10), **replaces ISO 13379-1:2012**. High-level diagnostic framework reference, not an asset-specific diagnostic answer.

## Quarantined Source Defects and Diagnostic Qualification Guardrails (F01–F05)

### F01 — Quarantined Source Defect: ABB Low-Voltage Manual Table 6.1 (DOC-03)
- **Source**: ABB Low voltage motors manual (`3GZF500730-85 Rev H EN 06-2022`, printed/PDF page 16, Table 6.1).
- **Confirmed Defect**: Table 6.1 displays `500V > U_N <= 600V` immediately after a row for voltages up to 500 V (and similarly for 600/690 V rows), creating overlapping/impossible voltage conditions rather than successive ranges.
- **Mandatory Treatment**: **Table 6.1 is QUARANTINED** for motor insulation or equipment selection answers. Do NOT silently reverse or guess the comparison sign, and do NOT select motor insulation from this table. Require an OEM clarification or verified corrected manual edition matched to the installed motor series.

### F02 & F03 — Qualified Vibration Rules and Legacy Standard Conflicts (DOC-01, DOC-05)
- **SKF Vibration Diagnostic Guide (`DOC-01`, CM5003 EN, May 2011) [Finding F02]**:
  - A large 1X peak alone does NOT confirm mass unbalance — SKF page 10 shows identical directional indications for unbalance and misalignment, and 1X can also arise from bent shaft, looseness, or resonance; confirming requires shaft speed, radial/axial direction, phase measurements, and operating-state context.
  - A 2X amplitude twice 1X does NOT automatically mandate stopping a machine for severe misalignment — SKF page 16 gives 2X/1X ratio guidance while also noting 2X can be absent. Never convert a handbook heuristic into an asset-specific shutdown rule without phase, axial/radial data, operating load, and approved asset criteria.
- **Outdated References (`DOC-01`, `DOC-05`) [Finding F03]**: Older guides reference legacy **ISO 2372** vibration tables and **IEEE 519-1992** (whereas **IEEE 519-2022** is active and applies at the point of common coupling, not automatically at motor terminals). Keep historical limits out of default limit-setting answers.
- **Anomaly vs. Bearing Damage vs. Root Cause (`DOC-01`, `DOC-02`, `DOC-04`)**: Separate (1) an anomaly/trend alert, (2) confirmed physical bearing damage (spalling/fluting/erosion), and (3) its root cause (e.g., lubrication, misalignment, or VFD bearing currents per ABB Technical Guide No. 5 `DOC-04`). On a converter-fed motor, noisy bearings alone do NOT confirm bearing currents without electrical shaft-voltage / bearing-current measurements or post-teardown fluting inspection.

### F04 — Pump Cavitation vs. NPSH3 Criterion (DOC-06, DOC-07)
- **Sources**: KSB Centrifugal Pump Lexicon — Cavitation (`DOC-06`) and NPSH (`DOC-07`).
- **Critical Distinction**: `NPSHR` / `NPSH3` is typically defined by a **3% head drop**, whereas **cavitation inception** (first formation of vapour bubbles) occurs at higher NPSH than NPSH3.
- **Mandatory Treatment**: Available NPSH (`NPSHa`) exceeding an `NPSH3` curve does **NOT** guarantee zero cavitation bubbles. Always distinguish head-drop vs. inception criteria and retain the OEM's required operating margin, flow/speed operating point, and fluid properties.

## Measurement Capability, Sensor Bandwidth, and Unit Integrity (F06–F07)

### F06 — Ultrasonic Sensing (SEE) vs. Acquisition Sample Rate
- **Source**: SKF Vibration Diagnostic Guide (`DOC-01`) vs. illustrative 25.6 ksample/s acquisition rate.
- **Physical Limit**: SKF's Spectral Emitted Energy (SEE) acoustic-emission method operates in the **150–500 kHz** ultrasonic band using a dedicated ultrasonic sensor. A **25.6 ksample/s** acquisition system has a theoretical **12.8 kHz Nyquist frequency** (and less after anti-aliasing filtering) and therefore **cannot** directly capture 150–500 kHz ultrasonic SEE signals. Note also that 25.6 ksample/s in the financial report is an illustrative assumption, not an as-built specification.

### F07 — Sampling Rate vs. True Sensor Bandwidth (ADXL335 / DATA-03)
- **Source**: Thomas et al. (`DATA-03`, Scientific Data 2025) and Analog Devices ADXL335 datasheet.
- **Physical Limit**: Sampling an **ADXL335** accelerometer at **50 kHz** does **NOT** establish usable calibrated vibration coverage up to 10 kHz. Analog Devices specifies the ADXL335 selectable analog bandwidth at **up to 1.6 kHz for X/Y axes and 550 Hz for the Z axis**. Faster ADC sampling only oversamples the sensor's band-limited output; always verify actual filter configuration, mounting resonance, and calibration records.

### Unit Integrity and Sensor-Quality Checks
- **Peak vs. RMS Velocity**: Never compare `mm/s peak` directly to an `mm/s RMS` limit as if they were equivalent. Even for a pure single-frequency sine wave, `peak = sqrt(2) * RMS` (~1.414x), and for complex multi-harmonic or impacting industrial waveforms the crest factor varies significantly. Any comparison requires matching amplitude convention (RMS vs. peak), frequency band, measurement location, and machine applicability.
- **Sensor / Acquisition Faults**: Before confirming a machine fault from an alarm, consider measurement-quality hypotheses including loose magnetic/stud sensor mounting, cable noise, ADC clipping/saturation, and calibration drift; request raw waveform quality, mounting, and calibration evidence.

## Dataset Licensing, Rights, and Generalization Limits (F08–F09)

### F08 & F09 — Commercial Rights, Open Access, and Lab-to-Field Generalization (DATA-01, DATA-02, DATA-03)
- **CWRU (`DATA-01`)**: Controlled seeded EDM lab defects; commercial reuse rights not established on inspected download page; high lab accuracy does not guarantee field performance on OCP industrial pumps.
- **Paderborn University (`DATA-02`)**: Licensed under **CC BY-NC 4.0** (non-commercial restriction); the provider explicitly directs commercial users to contact the author before commercial use.
- **Thomas et al. Scientific Data 2025 (`DATA-03`)**: Article is open access under **CC BY-NC-ND 4.0**, while the linked Figshare repository API (`27216219`) returned **null licence fields**. Open-access status of a paper does **NOT** establish commercial rights to raw dataset recordings; article rights and dataset rights are separate and remain unresolved.
- **Inventory Check (`F09`)**: DATA-03 Figshare lists a label CSV at ~3.21 GB versus a label MAT file at ~160 kB; verify schemas, sample counts, units, and format equivalence before numerical use.
- **Generalization Rule**: High laboratory classifier accuracy on CWRU, Paderborn, or DATA-03 must NEVER be promised as equivalent field accuracy on OCP plant pumps without independent field validation on representative OCP assets.
