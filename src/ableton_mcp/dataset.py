"""Extract warp marker and onset data from Ableton .als projects into SQLite.

Usage:
    python -m src.ableton_mcp.dataset extract [--category beats|loops|other]
    python -m src.ableton_mcp.dataset stats
    python -m src.ableton_mcp.dataset analyze
"""

import argparse
import gzip
import os
import sqlite3
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timezone

from tqdm import tqdm

ABLETON_PROJECTS_ROOT = Path(
    os.environ.get("ABLETON_PROJECTS_ROOT", Path.home() / "Music" / "Ableton" / "Projects")
)
DB_PATH = Path("data/warp_dataset.db")

# ── Schema ────────────────────────────────────────────────────────────────────

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    category TEXT NOT NULL,  -- beats, loops, other
    tempo REAL,              -- project BPM
    clip_count INTEGER DEFAULT 0,
    extracted_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clips (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id),
    clip_name TEXT,
    source_file TEXT,
    source_path TEXT,
    is_warped INTEGER,       -- boolean
    warp_mode INTEGER,
    markers_generated INTEGER, -- boolean
    pitch_coarse INTEGER,
    pitch_fine REAL,
    sample_volume REAL,
    transient_resolution INTEGER,
    default_duration INTEGER,
    default_sample_rate INTEGER,
    clip_start_beat REAL,
    clip_end_beat REAL,
    loop_on INTEGER,
    loop_start REAL,
    loop_end REAL
);

CREATE TABLE IF NOT EXISTS warp_markers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id INTEGER NOT NULL REFERENCES clips(id),
    sec_time REAL NOT NULL,
    beat_time REAL NOT NULL,
    marker_index INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS onsets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id INTEGER NOT NULL REFERENCES clips(id),
    time REAL NOT NULL,
    energy REAL,
    is_volatile INTEGER  -- boolean
);

CREATE INDEX IF NOT EXISTS idx_clips_project ON clips(project_id);
CREATE INDEX IF NOT EXISTS idx_clips_source ON clips(source_file);
CREATE INDEX IF NOT EXISTS idx_warp_markers_clip ON warp_markers(clip_id);
CREATE INDEX IF NOT EXISTS idx_onsets_clip ON onsets(clip_id);
CREATE INDEX IF NOT EXISTS idx_clips_markers_generated ON clips(markers_generated);
"""


# ── Discovery ─────────────────────────────────────────────────────────────────

@dataclass
class ProjectInfo:
    path: Path
    name: str
    category: str  # beats, loops, other


def discover_projects(root: Path = ABLETON_PROJECTS_ROOT, category_filter: str | None = None) -> list[ProjectInfo]:
    """Find all .als files under the Ableton projects root, categorized."""
    projects = []
    if not root.exists():
        print(f"Projects root not found: {root}")
        return projects

    for year_dir in sorted(root.iterdir()):
        if not year_dir.is_dir():
            continue
        for sub_dir in sorted(year_dir.iterdir()):
            if not sub_dir.is_dir() or sub_dir.name == "Backup":
                continue

            # Determine category
            if sub_dir.name == "beats":
                cat = "beats"
                # Scan project folders inside beats/
                for proj_dir in sorted(sub_dir.iterdir()):
                    if not proj_dir.is_dir() or proj_dir.name == "Backup":
                        continue
                    for als in sorted(proj_dir.glob("*.als")):
                        projects.append(ProjectInfo(als, als.stem, cat))
            elif sub_dir.name == "loops":
                cat = "loops"
                for proj_dir in sorted(sub_dir.iterdir()):
                    if not proj_dir.is_dir() or proj_dir.name == "Backup":
                        continue
                    for als in sorted(proj_dir.glob("*.als")):
                        projects.append(ProjectInfo(als, als.stem, cat))
            else:
                # Other: could be a project folder directly or a category folder
                cat = "other"
                als_files = list(sub_dir.glob("*.als"))
                if als_files:
                    # Direct project folder under year/
                    for als in sorted(als_files):
                        projects.append(ProjectInfo(als, als.stem, cat))
                else:
                    # Category folder (e.g., instrumental_album/) with project dirs inside
                    for proj_dir in sorted(sub_dir.iterdir()):
                        if not proj_dir.is_dir() or proj_dir.name == "Backup":
                            continue
                        for als in sorted(proj_dir.glob("*.als")):
                            projects.append(ProjectInfo(als, als.stem, cat))

    if category_filter:
        projects = [p for p in projects if p.category == category_filter]

    return projects


# ── XML Parsing ───────────────────────────────────────────────────────────────

def _attr_float(el: ET.Element | None, attr: str = "Value") -> float | None:
    if el is None:
        return None
    v = el.get(attr)
    if v is None:
        return None
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def _attr_int(el: ET.Element | None, attr: str = "Value") -> int | None:
    if el is None:
        return None
    v = el.get(attr)
    if v is None:
        return None
    try:
        return int(v)
    except (ValueError, TypeError):
        # Handle float-like strings (e.g., "0.0")
        try:
            return int(float(v))
        except (ValueError, TypeError):
            return None


def _attr_bool(el: ET.Element | None, attr: str = "Value") -> int | None:
    """Return 1/0/None for boolean XML attributes."""
    if el is None:
        return None
    v = el.get(attr)
    if v is None:
        return None
    return 1 if v.lower() == "true" else 0


def _resolve_source_path(file_ref: ET.Element, project_dir: Path) -> tuple[str, str]:
    """Extract source file name and resolve path from FileRef element.

    Returns (file_name, resolved_path).
    """
    name_el = file_ref.find("Name")
    file_name = name_el.get("Value", "") if name_el is not None else ""

    rel_path_el = file_ref.find("RelativePath")
    if rel_path_el is None:
        return file_name, ""

    elements = rel_path_el.findall("RelativePathElement")
    if not elements:
        return file_name, ""

    # Build path: empty Dir = go up one level, non-empty = enter directory
    current = project_dir
    for elem in elements:
        dir_name = elem.get("Dir", "")
        if dir_name == "":
            current = current.parent
        else:
            current = current / dir_name

    resolved = str(current / file_name)
    return file_name, resolved


def _extract_tempo(root: ET.Element) -> float | None:
    """Extract project tempo from XML root."""
    for tempo in root.iter("Tempo"):
        manual = tempo.find("Manual")
        if manual is not None:
            return _attr_float(manual)
    return None


def extract_project(als_path: Path, db: sqlite3.Connection, project_id: int) -> tuple[int, float | None]:
    """Parse one .als file and insert clips/markers/onsets into db.

    Returns (clip_count, tempo).
    """
    project_dir = als_path.parent

    try:
        with gzip.open(als_path, "rb") as f:
            tree = ET.parse(f)
    except Exception as e:
        print(f"  Error parsing {als_path.name}: {e}")
        return 0, None

    root = tree.getroot()
    tempo = _extract_tempo(root)
    clip_count = 0
    cursor = db.cursor()

    for clip_el in root.iter("AudioClip"):
        clip_name = clip_el.get("Name", "")

        # Source file
        file_ref = clip_el.find(".//SampleRef/FileRef")
        source_file = ""
        source_path = ""
        if file_ref is not None:
            source_file, source_path = _resolve_source_path(file_ref, project_dir)

        # Warp state
        is_warped = _attr_bool(clip_el.find(".//IsWarped"))
        warp_mode = _attr_int(clip_el.find(".//WarpMode"))
        markers_generated = _attr_bool(clip_el.find(".//MarkersGenerated"))

        # Audio properties
        pitch_coarse = _attr_int(clip_el.find(".//PitchCoarse"))
        pitch_fine = _attr_float(clip_el.find(".//PitchFine"))
        sample_volume = _attr_float(clip_el.find(".//SampleVolume"))
        transient_resolution = _attr_int(clip_el.find(".//TransientResolution"))

        # Sample info from SampleRef
        default_duration = _attr_int(clip_el.find(".//SampleRef/DefaultDuration"))
        default_sample_rate = _attr_int(clip_el.find(".//SampleRef/DefaultSampleRate"))

        # Clip timing
        clip_start_beat = _attr_float(clip_el.find("CurrentStart"))
        clip_end_beat = _attr_float(clip_el.find("CurrentEnd"))

        # Loop
        loop_on = _attr_bool(clip_el.find(".//Loop/LoopOn"))
        loop_start = _attr_float(clip_el.find(".//Loop/LoopStart"))
        loop_end = _attr_float(clip_el.find(".//Loop/LoopEnd"))

        # Insert clip
        cursor.execute(
            """INSERT INTO clips (
                project_id, clip_name, source_file, source_path,
                is_warped, warp_mode, markers_generated,
                pitch_coarse, pitch_fine, sample_volume, transient_resolution,
                default_duration, default_sample_rate,
                clip_start_beat, clip_end_beat,
                loop_on, loop_start, loop_end
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                project_id,
                clip_name, source_file, source_path,
                is_warped, warp_mode, markers_generated,
                pitch_coarse, pitch_fine, sample_volume, transient_resolution,
                default_duration, default_sample_rate,
                clip_start_beat, clip_end_beat,
                loop_on, loop_start, loop_end,
            ),
        )
        clip_id = cursor.lastrowid

        # Warp markers
        warp_markers = clip_el.findall(".//WarpMarkers/WarpMarker")
        for idx, wm in enumerate(warp_markers):
            sec_time = _attr_float(wm, "SecTime")
            beat_time = _attr_float(wm, "BeatTime")
            if sec_time is not None and beat_time is not None:
                cursor.execute(
                    "INSERT INTO warp_markers (clip_id, sec_time, beat_time, marker_index) VALUES (?, ?, ?, ?)",
                    (clip_id, sec_time, beat_time, idx),
                )

        # User onsets
        onset_events = clip_el.findall(".//UserOnsets/OnsetEvent")
        for oe in onset_events:
            time_val = _attr_float(oe, "Time")
            energy = _attr_float(oe, "Energy")
            is_volatile = 1 if oe.get("IsVolatile", "false").lower() == "true" else 0
            if time_val is not None:
                cursor.execute(
                    "INSERT INTO onsets (clip_id, time, energy, is_volatile) VALUES (?, ?, ?, ?)",
                    (clip_id, time_val, energy, is_volatile),
                )

        clip_count += 1

    return clip_count, tempo


def run_extraction(category: str | None = None, root: Path | None = None) -> None:
    """Discover and extract all Ableton projects."""
    projects = discover_projects(root=root or ABLETON_PROJECTS_ROOT, category_filter=category)
    if not projects:
        print("No projects found.")
        return

    print(f"Found {len(projects)} .als files")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.executescript(SCHEMA)

    # Clear existing data for re-extraction
    db.execute("DELETE FROM onsets")
    db.execute("DELETE FROM warp_markers")
    db.execute("DELETE FROM clips")
    db.execute("DELETE FROM projects")
    db.commit()

    total_clips = 0
    total_markers = 0
    total_onsets = 0

    for proj in tqdm(projects, desc="Extracting"):
        now = datetime.now(timezone.utc).isoformat()
        cursor = db.cursor()
        cursor.execute(
            "INSERT INTO projects (path, name, category, tempo, clip_count, extracted_at) VALUES (?, ?, ?, NULL, 0, ?)",
            (str(proj.path), proj.name, proj.category, now),
        )
        project_id = cursor.lastrowid

        clip_count, tempo = extract_project(proj.path, db, project_id)

        # Update clip count and tempo
        cursor.execute("UPDATE projects SET clip_count = ?, tempo = ? WHERE id = ?", (clip_count, tempo, project_id))
        total_clips += clip_count

        db.commit()

    # Final counts
    total_markers = db.execute("SELECT COUNT(*) FROM warp_markers").fetchone()[0]
    total_onsets = db.execute("SELECT COUNT(*) FROM onsets").fetchone()[0]

    print(f"\nDone: {len(projects)} projects, {total_clips} clips, {total_markers} warp markers, {total_onsets} onsets")
    db.close()


# ── Stats ─────────────────────────────────────────────────────────────────────

def run_stats() -> None:
    """Print summary statistics from the database."""
    if not DB_PATH.exists():
        print(f"Database not found: {DB_PATH}. Run 'extract' first.")
        return

    db = sqlite3.connect(DB_PATH)

    print("=== Warp Dataset Stats ===\n")

    # Projects by category
    print("Projects by category:")
    for cat, count in db.execute("SELECT category, COUNT(*) FROM projects GROUP BY category ORDER BY count(*) DESC"):
        print(f"  {cat}: {count}")
    total_projects = db.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
    print(f"  Total: {total_projects}\n")

    # Clips
    total_clips = db.execute("SELECT COUNT(*) FROM clips").fetchone()[0]
    warped_clips = db.execute("SELECT COUNT(*) FROM clips WHERE is_warped = 1").fetchone()[0]
    manual_clips = db.execute("SELECT COUNT(*) FROM clips WHERE markers_generated = 0").fetchone()[0]
    auto_clips = db.execute("SELECT COUNT(*) FROM clips WHERE markers_generated = 1").fetchone()[0]
    print(f"Clips: {total_clips}")
    print(f"  Warped: {warped_clips}")
    print(f"  Manual warp (markers_generated=false): {manual_clips}")
    print(f"  Auto warp (markers_generated=true): {auto_clips}\n")

    # Warp markers
    total_markers = db.execute("SELECT COUNT(*) FROM warp_markers").fetchone()[0]
    manual_markers = db.execute(
        "SELECT COUNT(*) FROM warp_markers w JOIN clips c ON w.clip_id = c.id WHERE c.markers_generated = 0"
    ).fetchone()[0]
    print(f"Warp markers: {total_markers}")
    print(f"  In manual clips: {manual_markers}\n")

    # Marker count distribution (manual clips only)
    print("Warp markers per clip (manual clips):")
    rows = db.execute("""
        SELECT w.cnt, COUNT(*) as clips FROM (
            SELECT c.id, COUNT(wm.id) as cnt
            FROM clips c JOIN warp_markers wm ON wm.clip_id = c.id
            WHERE c.markers_generated = 0
            GROUP BY c.id
        ) w GROUP BY w.cnt ORDER BY w.cnt
    """).fetchall()
    for cnt, clips in rows:
        print(f"  {cnt} markers: {clips} clips")

    # Onsets
    total_onsets = db.execute("SELECT COUNT(*) FROM onsets").fetchone()[0]
    clips_with_onsets = db.execute(
        "SELECT COUNT(DISTINCT clip_id) FROM onsets"
    ).fetchone()[0]
    print(f"\nOnsets: {total_onsets}")
    print(f"  Clips with onsets: {clips_with_onsets}")

    if total_onsets > 0:
        avg_energy = db.execute("SELECT AVG(energy) FROM onsets WHERE energy IS NOT NULL").fetchone()[0]
        print(f"  Avg energy: {avg_energy:.4f}" if avg_energy else "  Avg energy: N/A")

    # Top source files
    print("\nTop 10 most-warped source files:")
    for name, cnt in db.execute("""
        SELECT source_file, COUNT(*) FROM clips
        WHERE markers_generated = 0 AND source_file != ''
        GROUP BY source_file ORDER BY COUNT(*) DESC LIMIT 10
    """):
        print(f"  {cnt:3d}x  {name}")

    db.close()


# ── Analysis ──────────────────────────────────────────────────────────────────

def run_analysis() -> None:
    """Analyze onset-to-marker correlation and distributions."""
    if not DB_PATH.exists():
        print(f"Database not found: {DB_PATH}. Run 'extract' first.")
        return

    db = sqlite3.connect(DB_PATH)

    print("=== Onset-to-Marker Correlation Analysis ===\n")

    # Find clips that have BOTH manual warp markers AND onsets
    clips_both = db.execute("""
        SELECT c.id, c.source_file, c.clip_name
        FROM clips c
        WHERE c.markers_generated = 0
          AND EXISTS (SELECT 1 FROM warp_markers wm WHERE wm.clip_id = c.id)
          AND EXISTS (SELECT 1 FROM onsets o WHERE o.clip_id = c.id)
    """).fetchall()

    print(f"Clips with both manual warp markers and onsets: {len(clips_both)}\n")

    if not clips_both:
        print("No clips have both markers and onsets. Analysis requires overlap.")
        db.close()
        return

    # For each such clip, check how many warp markers fall near an onset
    thresholds_ms = [10, 20, 50, 100]
    threshold_hits = {t: 0 for t in thresholds_ms}
    total_markers_checked = 0

    for clip_id, source_file, clip_name in clips_both:
        markers = db.execute(
            "SELECT sec_time FROM warp_markers WHERE clip_id = ? ORDER BY sec_time",
            (clip_id,),
        ).fetchall()
        onsets = db.execute(
            "SELECT time FROM onsets WHERE clip_id = ? ORDER BY time",
            (clip_id,),
        ).fetchall()

        onset_times = [o[0] for o in onsets]

        for (sec_time,) in markers:
            total_markers_checked += 1
            # Find nearest onset
            nearest_dist = float("inf")
            for ot in onset_times:
                dist = abs(sec_time - ot)
                if dist < nearest_dist:
                    nearest_dist = dist
                elif dist > nearest_dist:
                    break  # onset_times is sorted, distances will only grow

            nearest_ms = nearest_dist * 1000
            for t in thresholds_ms:
                if nearest_ms <= t:
                    threshold_hits[t] += 1

    print(f"Warp markers checked: {total_markers_checked}")
    print(f"\nMarker-onset alignment (marker falls within X ms of nearest onset):")
    for t in thresholds_ms:
        pct = threshold_hits[t] / total_markers_checked * 100 if total_markers_checked > 0 else 0
        print(f"  ≤{t:3d}ms: {threshold_hits[t]:5d} / {total_markers_checked} ({pct:.1f}%)")

    # Onset energy distribution
    print("\nOnset energy distribution:")
    for lo, hi, label in [(0, 0.1, "0.0-0.1"), (0.1, 0.3, "0.1-0.3"), (0.3, 0.5, "0.3-0.5"), (0.5, 0.7, "0.5-0.7"), (0.7, 1.0, "0.7-1.0")]:
        count = db.execute(
            "SELECT COUNT(*) FROM onsets WHERE energy >= ? AND energy < ?", (lo, hi + 0.001)
        ).fetchone()[0]
        print(f"  {label}: {count}")

    # BPM distribution from warp markers (estimate from first two markers)
    print("\nEstimated BPM from manual warp markers (first-pair ratio):")
    bpm_estimates = []
    sample = db.execute("""
        SELECT c.id FROM clips c
        WHERE c.markers_generated = 0
          AND (SELECT COUNT(*) FROM warp_markers wm WHERE wm.clip_id = c.id) >= 3
        LIMIT 500
    """).fetchall()

    for (clip_id,) in sample:
        markers = db.execute(
            "SELECT sec_time, beat_time FROM warp_markers WHERE clip_id = ? ORDER BY marker_index LIMIT 3",
            (clip_id,),
        ).fetchall()
        if len(markers) >= 2:
            dt_sec = markers[1][0] - markers[0][0]
            dt_beat = markers[1][1] - markers[0][1]
            if dt_sec > 0 and dt_beat > 0:
                bpm = (dt_beat / dt_sec) * 60
                if 40 < bpm < 300:
                    bpm_estimates.append(bpm)

    if bpm_estimates:
        bpm_estimates.sort()
        n = len(bpm_estimates)
        print(f"  Samples: {n}")
        print(f"  Median: {bpm_estimates[n // 2]:.1f}")
        print(f"  P10-P90: {bpm_estimates[n // 10]:.1f} - {bpm_estimates[9 * n // 10]:.1f}")

        # Bucket into ranges
        buckets = [(60, 80), (80, 100), (100, 120), (120, 140), (140, 160), (160, 200)]
        for lo, hi in buckets:
            cnt = sum(1 for b in bpm_estimates if lo <= b < hi)
            print(f"  {lo}-{hi} BPM: {cnt}")

    db.close()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Ableton warp dataset extractor")
    sub = parser.add_subparsers(dest="command")

    extract_p = sub.add_parser("extract", help="Extract warp data from .als files")
    extract_p.add_argument("--root", type=Path, default=None,
                           help="Ableton projects root (default: $ABLETON_PROJECTS_ROOT or ~/Music/Ableton/Projects)")
    extract_p.add_argument("--category", choices=["beats", "loops", "other"], help="Filter by category")

    sub.add_parser("stats", help="Show dataset statistics")
    sub.add_parser("analyze", help="Onset-to-marker correlation analysis")

    args = parser.parse_args()

    if args.command == "extract":
        run_extraction(category=args.category, root=args.root)
    elif args.command == "stats":
        run_stats()
    elif args.command == "analyze":
        run_analysis()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
