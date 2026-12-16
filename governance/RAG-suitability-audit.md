# RAG suitability and completeness audit

Audited 16 December 2026. Covers the 16 entries in `sources.json`, the research guide, and the existing project report. Supplemental evidence: the ADXL335 manufacturer specification, the IEEE 519 catalogue and the linked Figshare catalogue response.

**Decision: do not put all material into one unrestricted RAG index. The collection is a useful foundation for a technical reference assistant, but it is incomplete for dependable diagnosis of the project's machines.** Selected document sections are candidates for a controlled prototype after rights and extraction checks. Six standards are represented by catalogue information, not usable full diagnostic procedures. Raw experimental recordings serve a different purpose from explanatory documentation.

This is an evidence and coverage audit. No RAG implementation was available to test; no response-accuracy percentage or field-diagnostic performance has been measured.

## 1. What was actually examined

- Reviewed the complete local source register and research guide and the project's stated vibration-monitoring scope.
- Acquired the SKF diagnostic guide and ABB low-voltage manual as original public PDFs; extracted their text and visually inspected selected complete pages. Both PDFs contain 32 pages. Visual checks covered SKF printed pages 10 and 16 and ABB printed page 16.
- Rechecked publisher material for the other five practical references, including selected SKF bearing-handbook and ABB bearing-current passages, and the seven-reference coverage as a whole. This was targeted review, not a line-by-line certification of every page.
- Rechecked the six official ISO catalogue entries and scopes. Full licensed standards were unavailable and their technical tables were not audited.
- Reviewed dataset-provider descriptions and supporting research passages. Inspected the linked Figshare API metadata and file inventory, not waveform values. An attempted paper-PDF download returned HTML and was excluded.

The source PDFs and extracted text are review evidence under `tmp/pdfs/motor-fault-audit/`; they are not a production corpus. Original files should remain separate from any corrected or annotated derivative.

## 2. Admission decisions for every source

Technical usefulness and permission to ingest are separate decisions. All current entries remain unapproved for production ingestion. The table describes the intended destination once the stated conditions are met.

| ID | Intended destination | Admission decision |
|---|---|---|
| DOC-01 | Selected explanatory sections | Conditional candidate; quarantine historical limits and categorical rules. Confirmed issue date is May 2011. |
| DOC-02 | Bearing reference collection | Conditional candidate; preserve damage-versus-root-cause distinction and resolve reproduction rights. |
| DOC-03 | Manuals filtered by motor applicability | Conditional candidate; quarantine Table 6.1 pending clarification; preserve all model and operating conditions. |
| DOC-04 | Drive-related diagnostic references | Conditional candidate; retain product-specific qualification and required measurement methods. |
| DOC-05 | Background/explanation collection | Supporting reference; remove marketing and old compliance references from operational answers. |
| DOC-06 | Pump hydraulic explanations | Conditional candidate; preserve distinctions between cavitation criteria. |
| DOC-07 | Pump suction/NPSH explanations | Conditional candidate; preserve criterion, operating point and reference level. Equations need visual extraction checks. |
| STD-01 | Standards catalogue now; licensed text later | Metadata only at present. No technical procedure may be inferred from the abstract. |
| STD-02 | Standards catalogue now; licensed text later | Metadata only at present; electrical methods need appropriate electrical measurements. |
| STD-03 | Standards catalogue now; licensed text later | Metadata only at present; restrict to applicable vibration evaluation questions. |
| STD-04 | Standards catalogue now; licensed text later | Metadata only at present; retain revision status and pump-specific applicability. |
| STD-05 | Standards catalogue now; licensed text later | Metadata only at present; obtain full inspection/classification content before answering detailed cases. |
| STD-06 | Standards catalogue now; licensed text later | Metadata only at present; useful design reference once acquired. |
| DATA-01 | Dataset documentation plus separate measurement store | Documentation-only candidate; verify rights, units, channels, sampling and labels before experiments. |
| DATA-02 | Restricted research collection | Commercial use unresolved. Do not admit raw recordings into the text index. |
| DATA-03 | Hold for further review | Research passages may inform critique; exclude broad performance claims from operational guidance. Article and dataset rights must be distinguished. |

Do not put the generated README, this audit or the financial model into the authoritative fault-diagnosis index. Keep them in project planning. They contain assumptions and recommendations, which could otherwise be retrieved as if they were manufacturer evidence. An approved policy distilled from this audit can govern retrieval without becoming engineering evidence.

## 3. Contradictions, ambiguities and misleading combinations

### F01 — Apparent source-table error: ABB voltage conditions
Table 6.1, printed/PDF page 16, displays `500V > U_N <= 600V` after a row for voltages up to 500 V. Quarantine the complete table for equipment-selection answers; do not silently reverse a comparison sign.

### F02 — Rules that become contradictory when their qualifications are lost
SKF printed page 16 gives strong 2x/1x ratio-based interpretations while also explaining that 2x can be absent. Printed page 10 shows identical directional indications for imbalance and misalignment and requires phase information to distinguish them. Retain qualifications; forbid conversion into universal diagnosis or severity rules.

### F03 — Outdated references mixed with current criteria
The older guide uses ISO 2372 tables; Fluke cites IEEE 519-1992 while IEEE lists 519-2022 as active (applied at point of common coupling). Use explicit edition and application fields.

### F04 — NPSH criteria can look inconsistent while describing different outcomes
KSB distinguishes cavitation inception from a 3% head-drop criterion (NPSH3 / NPSHR). Meeting a head-drop criterion does not establish absence of bubbles.

### F05 — Overall vibration evaluation and fault diagnosis are different tasks
ISO 20816-3 expressly excludes diagnostic evaluation of rolling bearings and gears. ISO 13373-9 covers motor vibration diagnosis; ISO 20958 covers electrical signature analysis. A condition-zone classification alone must not become a bearing diagnosis.

### F06 — Reference methods exceed the proposed measurement capability
SKF discusses SEE acoustic-emission sensing at 150–500 kHz with a dedicated sensor. An illustrative 25.6 ksample/s acquisition rate has a 12.8 kHz Nyquist frequency and cannot directly capture that ultrasonic band.

### F07 — Dataset sampling rate is not sensor bandwidth
DATA-03 identifies an ADXL335 and motivates 50 kHz sampling partly through ~10 kHz content, whereas Analog Devices specifies selectable bandwidths up to 1.6 kHz for X/Y and 550 Hz for Z.

### F08 — Open access, article rights and dataset rights differ
DATA-03 paper states CC BY-NC-ND 4.0 while the linked Figshare API returned null licence fields. Paderborn states CC BY-NC 4.0 and asks commercial users to contact the author.

### F09 — Dataset inventory needs verification before numerical analysis
Figshare label CSV (~3.21 GB) vs label MAT (~160 kB) requires schema, dimension, and unit verification before numerical loading.
