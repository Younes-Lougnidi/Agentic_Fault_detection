"""Structure-aware ingestion for Grundfos OEM PDF datasheets and Markdown knowledge base.

Key design choices for high BM25 recall & precision:
- Strips Grundfos page header/footer boilerplate so IDF weights are not distorted
- Reconstructs vertical key-value pairs ('Rated speed:\\n1475 rpm' -> 'Rated speed: 1475 rpm')
- Parses Spare Parts tables across page boundaries so multi-page kits stay intact
- Tags every chunk with equipment_id, aliases, doc_type, section, page_numbers, and extracted codes
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from rag.models import DocumentChunk

DEFAULT_MAX_CHUNK_SIZE: int = 2000
DEFAULT_CHUNK_OVERLAP: int = 200

# Known equipment registry matching the datasheets in Datasheets/Datasheets/
EQUIPMENT_PROFILES: dict[str, dict[str, object]] = {
    "Motor_MG160MA_datasheet.pdf": {
        "equipment_id": "MG160MA",
        "equipment_type": "motor",
        "title": "Grundfos MG160MA 11 kW 4-Pole 1470 rpm Motor Datasheet",
        "aliases": [
            "MG160MA",
            "MG160MA4-42-H3",
            "160MA",
            "87420033",
            "11 kW motor",
            "1470 rpm motor",
            "NK80-250 motor",
        ],
    },
    "Motor_MG180MB_datasheet.pdf": {
        "equipment_id": "MG180MB",
        "equipment_type": "motor",
        "title": "Grundfos MG180MB 22 kW 2-Pole 2950 rpm Motor Datasheet",
        "aliases": [
            "MG180MB",
            "MG180MB2-48-F1",
            "180MB",
            "87470022",
            "22 kW motor",
            "2950 rpm motor",
            "NK80-160 motor",
        ],
    },
    "Pump_NK80-160_datasheet.pdf": {
        "equipment_id": "NK80-160",
        "equipment_type": "pump",
        "title": "Grundfos NK 80-160/167 Centrifugal Pump Datasheet",
        "aliases": [
            "NK80-160",
            "NK 80-160",
            "NK 80-160/167",
            "NK 80-160/167 AA2F2AESBQQEQW1",
            "98663370",
            "22 kW pump",
            "2950 rpm pump",
            "MG180MB pump",
        ],
    },
    "Pump_NK80-250_datasheet.pdf": {
        "equipment_id": "NK80-250",
        "equipment_type": "pump",
        "title": "Grundfos NK 80-250/270 Centrifugal Pump Datasheet",
        "aliases": [
            "NK80-250",
            "NK 80-250",
            "NK 80-250/270",
            "NK 80-250/270 AA2F2AESBQQENW3",
            "98476530",
            "11 kW pump",
            "1475 rpm pump",
            "MG160MA pump",
        ],
    },
}

_BOILERPLATE_LINES: frozenset[str] = frozenset(
    {
        "company name:",
        "created by:",
        "phone:",
        "date:",
        "project:",
        "contact:",
        "fax:",
        "client number:",
        "reference number:",
        "qty.",
        "description",
        "value",
        "note! product picture may differ from actual product",
    }
)

_BOILERPLATE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^printed from grundfos product centre.*$", re.IGNORECASE),
    re.compile(r"^\d{2}/\d{2}/\d{4}$"),
    re.compile(r"^\d{1,2}/\d{1,2}$"),  # Page numbers like 1/15
    re.compile(r"^grundfos a/s reserves the right to change.*$", re.IGNORECASE),
    re.compile(r"^discrepancies between calculated and rating plate values\.$", re.IGNORECASE),
]

_SECTION_HEADINGS: frozenset[str] = frozenset(
    {
        "technical:",
        "technical data",
        "installation:",
        "electrical data:",
        "mechanical data:",
        "materials:",
        "controls:",
        "liquid:",
        "others:",
        "general data:",
        "ambient conditions:",
        "explosion protection:",
        "protection:",
        "terminal box:",
        "pump",
        "motor",
        "further product details",
        "ordering data",
        "vibration measurement report",
        "sound measurement report",
    }
)

_PART_NO_RE = re.compile(r"\b\d{8}\b")
_BEARING_RE = re.compile(r"\b6\d{3}(?:\.[A-Za-z0-9]+)*\b")
_STANDARD_RE = re.compile(r"\b(?:ISO|IEC|EN|DIN)\s*\d+(?:[\-:]\d+)*\b", re.IGNORECASE)


def _clean_page_lines(raw_text: str) -> list[str]:
    """Remove Grundfos header/footer boilerplate and normalize whitespace."""
    cleaned: list[str] = []
    for raw_line in raw_text.splitlines():
        line = " ".join(raw_line.split()).strip()
        if not line:
            continue
        low = line.lower()
        if low in _BOILERPLATE_LINES:
            continue
        if any(pat.match(line) for pat in _BOILERPLATE_PATTERNS):
            continue
        cleaned.append(line)
    return cleaned


_ORDERING_KEYS: tuple[str, ...] = (
    "frequency",
    "rated motor voltage",
    "rated motor power",
    "rated motor speed",
    "rated motor torque",
    "wiring connection",
    "rated motor current",
    "max motor current",
    "efficiency class",
    "full load efficiency %",
    "power factor",
    "moment of inertia",
    "drain holes",
    "bearing de",
    "bearing nde",
    "bearing arrangement",
    "type of bearing de",
    "type of bearing nde",
    "regreasing device",
    "type of lubrication",
    "relubrication interval",
    "quantity of grease for relubrication",
    "frame size",
    "weight, without optional accessories",
    "frame material",
    "degree of protection",
    "vibration class",
    "insulation class",
    "duty type",
    "built-in protection",
    "ambient temperature",
)


def _merge_key_value_lines(lines: list[str], *, is_ordering_page: bool = False) -> list[str]:
    """Merge Grundfos 'Key:\\nValue' (and Ordering Data 2-column) pairs into 'Key: Value'."""
    merged: list[str] = []
    i = 0
    while i < len(lines):
        curr = lines[i]
        low = curr.lower()
        # Keep true section headings on their own line
        if low in _SECTION_HEADINGS:
            merged.append(curr)
            i += 1
            continue
        # If line ends with ':' and next line is a value
        if curr.endswith(":") and i + 1 < len(lines):
            nxt = lines[i + 1]
            if nxt.lower() not in _SECTION_HEADINGS and not nxt.endswith(":"):
                merged.append(f"{curr} {nxt}")
                i += 2
                continue
        # Ordering Data pages use colon-less 'Key\nValue' rows (e.g., 'Bearing DE\n6309.Z.C4')
        if is_ordering_page and low in _ORDERING_KEYS and i + 1 < len(lines):
            nxt = lines[i + 1]
            if nxt.lower() not in _SECTION_HEADINGS and nxt.lower() not in _ORDERING_KEYS:
                merged.append(f"{curr}: {nxt}")
                i += 2
                continue
        merged.append(curr)
        i += 1
    return merged


def _format_vibration_report_lines(lines: list[str]) -> list[str]:
    """Reconstruct flattened PyMuPDF tables in Grundfos IEC 60034-14 Vibration Reports."""
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        low = line.lower()

        # Reconstruct 'Measuring point / [mm/s] RMS / 1 / 0,20 ...' table
        if low == "measuring point" and i + 1 < n and "mm/s" in lines[i + 1].lower():
            out.append("Factory No-Load Measuring Points ([mm/s] RMS):")
            i += 2
            while i + 1 < n and re.fullmatch(r"\d+", lines[i]) and re.fullmatch(r"\d+[.,]\d+", lines[i + 1]):
                val = lines[i + 1].replace(",", ".")
                out.append(f"  - Measuring point {lines[i]}: {val} mm/s RMS")
                i += 2
            continue

        # Reconstruct IEC 60034-14 limits table ('Vibration grade / A / B / Free / Free / Rigid / Rigid ...')
        if low == "vibration grade":
            # Advance to 'Frame size H in [mm]'
            j = i + 1
            while j < n and "frame size" not in lines[j].lower():
                j += 1
            if j < n:
                out.append(
                    "IEC 60034-14 Maximum Vibration Velocity Limits (mm/s RMS) by Frame Size H:"
                )
                i = j + 1
                while i + 4 < n and ("h" in lines[i].lower() and ("<=" in lines[i] or "<" in lines[i])):
                    frame_range = lines[i]
                    vals = [lines[i + k].replace(",", ".") for k in (1, 2, 3, 4)]
                    out.append(
                        f"  - Frame size {frame_range} mm: "
                        f"Free suspension Grade A = {vals[0]} mm/s, Grade B = {vals[1]} mm/s | "
                        f"Rigid mounting Grade A = {vals[2]} mm/s, Grade B = {vals[3]} mm/s"
                    )
                    i += 5
                continue

        out.append(line)
        i += 1
    return out


def _extract_keywords(text: str, extra: list[str] | None = None) -> list[str]:
    """Extract high-value technical identifiers for BM25 keyword field boosting."""
    kws: list[str] = []
    if extra:
        kws.extend(extra)
    kws.extend(_PART_NO_RE.findall(text))
    kws.extend(_BEARING_RE.findall(text))
    kws.extend(_STANDARD_RE.findall(text))
    for special in (
        "UNIREX N3",
        "BQQE",
        "EPDM",
        "SiC",
        "PTC",
        "IE3",
        "IP55",
        "PN 16",
        "DN 100",
        "DN 80",
        "BPFO",
        "BPFI",
        "BSF",
        "FTF",
        "VPF",
        "GMF",
        "CUSUM",
        "MCSA",
        "ADXL1005",
        "ADXL345",
        "IEPE",
    ):
        if special.lower() in text.lower():
            kws.append(special)
    # Preserve order, deduplicate case-insensitively
    seen: set[str] = set()
    deduped: list[str] = []
    for k in kws:
        kl = k.lower()
        if kl not in seen:
            seen.add(kl)
            deduped.append(k)
    return deduped


def _is_drawing_or_plot_page(lines: list[str]) -> bool:
    """Detect pages that are mostly CAD dimensions, exploded-view callouts, or curve axes."""
    if not lines:
        return True
    joined = " ".join(lines).lower()
    if "vibration measurement report" in joined or "sound measurement report" in joined:
        return False
    if "spare parts" in joined or "pos" in lines[:6] and "part no." in joined:
        return False
    if "ordering data" in joined or "technical:" in joined or "electrical data:" in joined:
        return False
    if "note! all units are in [mm]" in joined or "exploded view" in joined or "sectional drawing" in joined:
        return True
    # High ratio of pure numeric lines indicates a chart/drawing coordinate dump
    numeric_lines = sum(1 for l in lines if re.fullmatch(r"[\d.,\-+/%\s]+", l))
    if len(lines) >= 8 and numeric_lines / len(lines) > 0.55 and len(joined) < 700:
        return True
    return False


def _parse_spare_parts_pages(
    pages_lines: list[tuple[int, list[str]]],
    equipment_id: str,
    equipment_type: str,
    title: str,
    aliases: list[str],
    source_file: str,
) -> list[DocumentChunk]:
    """Merge multi-page Grundfos spare parts tables and chunk by Kit / Spare item groups."""
    table_headers = {"pos", "description", "annotation", "classification data", "part no.", "qty.", "unit"}
    entries: list[tuple[int, str]] = []
    for pno, lines in pages_lines:
        for line in lines:
            if line.lower() in table_headers:
                continue
            if line.lower().startswith("produced after "):
                continue
            entries.append((pno, line))

    # Group lines into kits/top-level spare records
    groups: list[tuple[str, set[int], list[str]]] = []
    current_name = "Spare Parts Summary"
    current_pages: set[int] = set()
    current_lines: list[str] = []

    def _flush() -> None:
        if current_lines:
            groups.append((current_name, set(current_pages), list(current_lines)))

    i = 0
    while i < len(entries):
        pno, line = entries[i]
        # Start a new kit whenever we see "Kit, ..." or "Spare, ..." or "Bulk, ..." or "Impeller"
        is_kit_start = (
            line.startswith("Kit,")
            or line.startswith("Spare,")
            or line == "Impeller"
            or (line == "-" and i + 1 < len(entries) and entries[i + 1][1].startswith(("Kit,", "Spare,")))
        )
        if is_kit_start and current_lines:
            _flush()
            current_lines = []
            current_pages = set()
            if line == "-" and i + 1 < len(entries):
                i += 1
                pno, line = entries[i]
            current_name = line
        elif is_kit_start:
            if line == "-" and i + 1 < len(entries):
                i += 1
                pno, line = entries[i]
            current_name = line

        current_pages.add(pno)
        current_lines.append(line)
        i += 1
    _flush()

    # Pack small kits into clean ~3-kit chunks (so BM25 gets compact, focused chunks with part numbers)
    chunks: list[DocumentChunk] = []
    batch_lines: list[str] = []
    batch_names: list[str] = []
    batch_pages: set[int] = set()
    chunk_idx = 1

    def _emit_batch() -> None:
        nonlocal chunk_idx
        if not batch_lines:
            return
        content = f"Spare Parts for {equipment_id} ({title}):\n" + "\n".join(batch_lines)
        section_label = "Spare Parts: " + "; ".join(batch_names[:4])
        if len(batch_names) > 4:
            section_label += f" (+{len(batch_names) - 4} more)"
        chunks.append(
            DocumentChunk(
                chunk_id=f"{equipment_id.lower()}_spares_{chunk_idx:02d}",
                title=title,
                section=section_label,
                content=content,
                source_file=source_file,
                doc_type="oem_datasheet",
                equipment_id=equipment_id,
                equipment_aliases=aliases,
                equipment_type=equipment_type,  # type: ignore[arg-type]
                page_numbers=sorted(batch_pages),
                keywords=_extract_keywords(content, ["spare parts", "kit", equipment_id]),
                metadata={"kit_names": list(batch_names)},
            )
        )
        chunk_idx += 1

    for name, pages, lines in groups:
        # Format each kit cleanly as a compact block
        formatted = f"- {name}: " + " | ".join(lines[1:] if lines and lines[0] == name else lines)
        if batch_lines and (len("\n".join(batch_lines)) + len(formatted) > 1200 or len(batch_names) >= 4):
            _emit_batch()
            batch_lines = []
            batch_names = []
            batch_pages = set()
        batch_lines.append(formatted)
        batch_names.append(name)
        batch_pages.update(pages)

    _emit_batch()
    return chunks


def ingest_grundfos_pdf(pdf_path: Path) -> list[DocumentChunk]:
    """Ingest a Grundfos motor or pump PDF datasheet into structured DocumentChunks."""
    filename = pdf_path.name
    profile = EQUIPMENT_PROFILES.get(
        filename,
        {
            "equipment_id": pdf_path.stem,
            "equipment_type": "pump" if "pump" in filename.lower() else "motor",
            "title": pdf_path.stem.replace("_", " "),
            "aliases": [pdf_path.stem],
        },
    )
    equipment_id = str(profile["equipment_id"])
    equipment_type = str(profile["equipment_type"])
    title = str(profile["title"])
    aliases = list(profile["aliases"])  # type: ignore[arg-type]

    doc = pymupdf.open(str(pdf_path))
    chunks: list[DocumentChunk] = []
    spare_pages: list[tuple[int, list[str]]] = []
    narrative_sections: list[tuple[str, list[int], list[str]]] = []

    in_spare_parts = False
    for page_idx, page in enumerate(doc):
        pno = page_idx + 1
        raw_lines = _clean_page_lines(page.get_text("text"))
        if not raw_lines:
            continue

        joined_low = " ".join(raw_lines).lower()

        # Detect start of Spare Parts section
        if "spare parts" in joined_low or (in_spare_parts and "part no." in joined_low):
            in_spare_parts = True
            spare_pages.append((pno, raw_lines))
            continue

        # Skip CAD / curve / order-placeholder pages with negligible text
        if _is_drawing_or_plot_page(raw_lines):
            continue
        if "order data:" in joined_low and len(raw_lines) < 12:
            continue

        lines = _merge_key_value_lines(raw_lines, is_ordering_page=("ordering data" in joined_low))

        # Special high-value pages: Vibration Measurement Report & Sound Measurement Report
        if "vibration measurement report" in joined_low:
            formatted = _format_vibration_report_lines(lines)
            content = f"{equipment_id} Vibration Measurement Report (IEC 60034-14):\n" + "\n".join(formatted)
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{equipment_id.lower()}_vibration_report",
                    title=title,
                    section="Vibration Measurement Report (IEC 60034-14)",
                    content=content,
                    source_file=filename,
                    doc_type="oem_datasheet",
                    equipment_id=equipment_id,
                    equipment_aliases=aliases,
                    equipment_type=equipment_type,  # type: ignore[arg-type]
                    page_numbers=[pno],
                    keywords=_extract_keywords(
                        content,
                        ["vibration", "IEC 60034-14", "severity", "RMS", "mm/s", "baseline", equipment_id],
                    ),
                )
            )
            continue

        if "sound measurement report" in joined_low:
            content = f"{equipment_id} Sound Measurement Report:\n" + "\n".join(lines)
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{equipment_id.lower()}_sound_report",
                    title=title,
                    section="Sound Measurement Report",
                    content=content,
                    source_file=filename,
                    doc_type="oem_datasheet",
                    equipment_id=equipment_id,
                    equipment_aliases=aliases,
                    equipment_type=equipment_type,  # type: ignore[arg-type]
                    page_numbers=[pno],
                    keywords=_extract_keywords(content, ["sound", "noise", "dB(A)", equipment_id]),
                )
            )
            continue

        # Split page into semantic sub-sections based on headings
        curr_heading = "Overview & Product Description"
        if "ordering data" in joined_low:
            curr_heading = "Ordering & Mechanical Bearing Data"
        curr_buf: list[str] = []

        for line in lines:
            if line.lower() in _SECTION_HEADINGS:
                if curr_buf:
                    narrative_sections.append((curr_heading, [pno], curr_buf))
                curr_heading = line.rstrip(":")
                if "ordering data" in joined_low and curr_heading.lower() != "ordering data":
                    curr_heading = f"Ordering Data - {curr_heading}"
                curr_buf = []
            else:
                curr_buf.append(line)
        if curr_buf:
            narrative_sections.append((curr_heading, [pno], curr_buf))

    # Merge tiny adjacent narrative sections and emit clean chunks
    merged_sections: list[tuple[str, list[int], list[str]]] = []
    for heading, pages, lines in narrative_sections:
        text = "\n".join(lines)
        if len(text) < 40 and merged_sections:
            prev_h, prev_p, prev_l = merged_sections[-1]
            merged_sections[-1] = (prev_h, sorted(set(prev_p + pages)), prev_l + [f"{heading}:"] + lines)
            continue
        # Avoid duplicate identical content across repeated summary pages (e.g., Pump page 3 vs page 6)
        if merged_sections and any("\n".join(prev_l) == text for _, _, prev_l in merged_sections):
            continue
        merged_sections.append((heading, pages, lines))

    for idx, (heading, pages, lines) in enumerate(merged_sections, start=1):
        # Skip raw curve data dumps that slipped past numeric filter
        text = "\n".join(lines)
        if len(text) < 60:
            continue
        content = f"{equipment_id} — {heading}:\n{text}"
        chunks.append(
            DocumentChunk(
                chunk_id=f"{equipment_id.lower()}_sec_{idx:02d}",
                title=title,
                section=heading,
                content=content,
                source_file=filename,
                doc_type="oem_datasheet",
                equipment_id=equipment_id,
                equipment_aliases=aliases,
                equipment_type=equipment_type,  # type: ignore[arg-type]
                page_numbers=pages,
                keywords=_extract_keywords(content, [equipment_id, heading]),
            )
        )

    # Parse accumulated spare parts pages
    if spare_pages:
        chunks.extend(
            _parse_spare_parts_pages(
                spare_pages,
                equipment_id=equipment_id,
                equipment_type=equipment_type,
                title=title,
                aliases=aliases,
                source_file=filename,
            )
        )

    doc.close()
    return chunks


def _infer_md_doc_type(filename: str) -> str:
    low = filename.lower()
    if "architecture" in low or "ocp" in low:
        return "system_architecture"
    if "catalogue" in low or "sources" in low:
        return "standards_catalogue"
    if "dataset" in low:
        return "dataset_catalog"
    return "standard_reference"


def _infer_md_equipment_type(heading: str, content: str) -> str:
    low = (heading + " " + content[:300]).lower()
    if "gearbox" in low and "pump" not in low and "motor" not in low:
        return "gearbox"
    if any(k in low for k in ("cavitation", "impeller", "centrifugal pump", "nk80")):
        return "pump"
    if any(k in low for k in ("rotor bar", "stator", "mg160ma", "mg180mb")):
        return "motor"
    if "architecture" in low or "acquisition box" in low or "sensor" in low or "behaviour analytics" in low:
        return "system"
    return "general"


def ingest_markdown_file(md_path: Path) -> list[DocumentChunk]:
    """Split a Markdown knowledge document by ## / ### headings into structured chunks."""
    raw = md_path.read_text(encoding="utf-8")
    doc_type = _infer_md_doc_type(md_path.name)
    doc_title = md_path.stem.replace("_", " ").title()

    sections: list[tuple[str, list[str]]] = []
    current_h2 = ""
    current_heading = doc_title
    current_lines: list[str] = []

    for line in raw.splitlines():
        if line.startswith("# "):
            doc_title = line[2:].strip()
            current_heading = doc_title
            continue
        if line.startswith("## "):
            if current_lines:
                sections.append((current_heading, current_lines))
                current_lines = []
            current_h2 = line[3:].strip()
            current_heading = current_h2
            continue
        if line.startswith("### "):
            if current_lines:
                sections.append((current_heading, current_lines))
                current_lines = []
            sub = line[4:].strip()
            current_heading = f"{current_h2} > {sub}" if current_h2 else sub
            continue
        current_lines.append(line)

    if current_lines:
        sections.append((current_heading, current_lines))

    chunks: list[DocumentChunk] = []
    stem_slug = re.sub(r"[^a-z0-9]+", "_", md_path.stem.lower()).strip("_")

    for idx, (heading, lines) in enumerate(sections, start=1):
        body = "\n".join(lines).strip()
        if len(body) < 30:
            continue

        # Detect any specific equipment referenced in this section
        aliases: list[str] = []
        for eq in ("MG160MA", "MG180MB", "NK80-250", "NK80-160"):
            if eq.lower() in body.lower() or eq.lower() in heading.lower():
                aliases.append(eq)

        content = f"{heading}\n{body}"
        chunks.append(
            DocumentChunk(
                chunk_id=f"{stem_slug}_{idx:02d}",
                title=doc_title,
                section=heading,
                content=content,
                source_file=md_path.name,
                doc_type=doc_type,  # type: ignore[arg-type]
                equipment_id="general",
                equipment_aliases=[],
                equipment_type=_infer_md_equipment_type(heading, body),  # type: ignore[arg-type]
                page_numbers=[],
                keywords=_extract_keywords(content, [heading] + aliases),
            )
        )
    return chunks


def _split_long_text(
    text: str,
    *,
    header: str,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into pieces <= max_chunk_size along line/word boundaries, preserving header."""
    if len(text) <= max_chunk_size:
        return [text]

    prefix = f"{header}\n" if header else ""
    body = text[len(prefix) :] if prefix and text.startswith(prefix) else text
    max_body = max(200, max_chunk_size - len(prefix))
    overlap = min(max(0, chunk_overlap), max_body // 4)

    # Break body into lines; hard-wrap any single line that itself exceeds max_body
    units: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.rstrip()
        if len(line) <= max_body:
            units.append(line)
        else:
            words = line.split()
            cur = ""
            for w in words:
                cand = f"{cur} {w}".strip() if cur else w
                if len(cand) <= max_body:
                    cur = cand
                else:
                    if cur:
                        units.append(cur)
                    # Fallback for a single massive token
                    while len(w) > max_body:
                        units.append(w[:max_body])
                        w = w[max_body:]
                    cur = w
            if cur:
                units.append(cur)

    parts: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for unit in units:
        add_len = len(unit) + (1 if buf else 0)
        if buf and buf_len + add_len > max_body:
            parts.append(prefix + "\n".join(buf))
            # Build overlap tail from the end of buf
            tail: list[str] = []
            tail_len = 0
            if overlap > 0:
                for prev in reversed(buf):
                    prev_add = len(prev) + (1 if tail else 0)
                    if tail_len + prev_add > overlap:
                        break
                    tail.insert(0, prev)
                    tail_len += prev_add
            buf = tail + [unit]
            buf_len = sum(len(x) for x in buf) + max(0, len(buf) - 1)
            # Guard in case overlap + unit slightly exceeds max_body
            while len(buf) > 1 and buf_len > max_body:
                removed = buf.pop(0)
                buf_len -= len(removed) + 1
        else:
            buf.append(unit)
            buf_len += add_len

    if buf:
        parts.append(prefix + "\n".join(buf))

    return parts


def enforce_max_chunk_size(
    chunks: list[DocumentChunk],
    *,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Ensure every chunk's content length is <= max_chunk_size, splitting oversized chunks cleanly."""
    if max_chunk_size <= 0:
        return chunks

    bounded: list[DocumentChunk] = []
    for chunk in chunks:
        if len(chunk.content) <= max_chunk_size:
            bounded.append(chunk)
            continue

        first_line = chunk.content.splitlines()[0] if chunk.content else chunk.section
        header = first_line if len(first_line) <= max_chunk_size // 4 else chunk.section[: max_chunk_size // 4]
        parts = _split_long_text(
            chunk.content,
            header=header,
            max_chunk_size=max_chunk_size,
            chunk_overlap=chunk_overlap,
        )
        total = len(parts)
        for idx, part in enumerate(parts, start=1):
            extra_kws = [chunk.section]
            if chunk.equipment_id != "general":
                extra_kws.append(chunk.equipment_id)
            bounded.append(
                chunk.model_copy(
                    update={
                        "chunk_id": f"{chunk.chunk_id}_p{idx:02d}",
                        "section": f"{chunk.section} (part {idx}/{total})",
                        "content": part,
                        "keywords": _extract_keywords(part, extra_kws),
                        "metadata": {**chunk.metadata, "parent_chunk_id": chunk.chunk_id, "part": idx, "total_parts": total},
                    }
                )
            )
    return bounded


def build_corpus(
    datasheets_dir: Path,
    knowledge_base_dir: Path,
    *,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Ingest all OEM PDF datasheets and curated Markdown knowledge files."""
    chunks: list[DocumentChunk] = []

    if datasheets_dir.exists():
        for pdf_path in sorted(datasheets_dir.rglob("*.pdf")):
            chunks.extend(ingest_grundfos_pdf(pdf_path))

    if knowledge_base_dir.exists():
        for md_path in sorted(knowledge_base_dir.rglob("*.md")):
            chunks.extend(ingest_markdown_file(md_path))

    return enforce_max_chunk_size(
        chunks,
        max_chunk_size=max_chunk_size,
        chunk_overlap=chunk_overlap,
    )
