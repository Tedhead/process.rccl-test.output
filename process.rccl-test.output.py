#!/usr/bin/env python3
"""
Load tabular text from files in a directory whose names end with a chosen suffix
(default ``.out``). Set the suffix with ``-S`` / ``--suffix`` / ``--data-suffix`` (include
the dot, e.g. ``.csv``). By default all subdirectories are scanned; use ``--no-recursive``
for the top-level folder only.
Slurm logs named ``*.slurm.out`` are ignored when scanning ``.out``-style names.
Each table is keyed by its file name.

Rows are read from RCCL/rccl-tests-style text: a whitespace-separated table after a line matching
``# size ... count ... type ... redop``. Files without that header fall back to tolerant comma CSV
only when column names include ``size``; otherwise an empty table is stored (e.g. MPI/slurm logs only).
By default returns a dict mapping file name -> pandas DataFrame.
Use --add-source-column to add a column with the source file on every row.
Use ``--dry-run`` or ``--dryrun`` to list paths matching your suffix without reading them
(alone). With ``--html`` or ``--excel``, the list is printed first, then data is loaded
and the report is written.
Use --excel to write one .xlsx worksheet per distinct node count (see --node-count-column).
If no such column exists in the data, node count is inferred from each file name
(``single-node`` -> 1, ``.N-nodes.`` -> N), with ``aws`` and ``NGDRLVL`` parsed from
``AWS-on``/``AWS-off`` and ``NGDRLVL-XXX`` in the name. Use ``--node-count-from-filename``
to always use file names, even when a column like ``nodes`` could be auto-detected.

If you see ``SyntaxError: future feature annotations is not defined``, your default
``python3`` is too old (before 3.7) for the installed pandas (or another library).
Use a newer interpreter, e.g. ``python3.12 import_csv_directory.py``, and install
packages with that same command: ``python3.12 -m pip install --user pandas openpyxl``.

Use ``--html`` to emit a self-contained page with tables and interactive Chart.js graphs;
filters include node count, AWS on/off, NGDRLVL, test name, and message size.
The HTML embeds a copy of each source file for a terminal-style viewer (toggle + download).
``--html`` alone writes ``rccl_perf_data_lockhart.html``.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple

DEFAULT_DATA_SUFFIX = ".out"

# RCCL / rccl-tests text output: whitespace-separated table after a ``# size ... count ...`` header.
_RCCL_TABLE_HEADER_REGEX = re.compile(
    r"^\s*#\s+size\s+.*\bcount\b.*\btype\b.*\bredop\b",
    re.IGNORECASE,
)

_NODE_COUNT_COLUMN_CANDIDATES = (
    "node_count",
    "nodes",
    "num_nodes",
    "n_nodes",
    "NodeCount",
    "node count",
)


def _normalize_data_suffix(suffix: str) -> str:
    if not suffix.startswith("."):
        return "." + suffix
    return suffix


def discover_data_files(
    directory: Path,
    *,
    recursive: bool = True,
    ignore_single_node: bool = False,
    suffix: str = DEFAULT_DATA_SUFFIX,
) -> Iterator[Tuple[str, Path]]:
    """
    Yield ``(relative_key, path)`` for each ``*.out`` (or ``suffix``) file under ``directory``.

    By default ``recursive`` is True (all subdirectories). Set ``recursive=False`` for
    the top-level directory only.

    ``relative_key`` uses forward slashes; ``path`` is absolute.
    If ``ignore_single_node`` is True, skip files whose path contains
    ``single-node`` (case-insensitive), e.g. multi-GPU single-node perf outputs.
    Files whose names end with ``.slurm.out`` (case-insensitive) are always skipped.
    """
    root = directory.resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    suf = _normalize_data_suffix(suffix)
    pattern = "**/*{s}".format(s=suf) if recursive else "*{s}".format(s=suf)
    for path in sorted(root.glob(pattern)):
        if not path.is_file():
            continue
        key = path.relative_to(root).as_posix()
        if key.lower().endswith(".slurm.out"):
            continue
        if ignore_single_node and "single-node" in key.replace("\\", "/").lower():
            continue
        yield key, path


def _find_rccl_table_header_line_index(lines: List[str]) -> Optional[int]:
    for i, line in enumerate(lines):
        if _RCCL_TABLE_HEADER_REGEX.search(line):
            return i
    return None


def _rccl_header_unit_row(lines: List[str], header_idx: int) -> bool:
    if header_idx + 1 >= len(lines):
        return False
    nxt = lines[header_idx + 1].strip()
    if not nxt.startswith("#"):
        return False
    return ("(B)" in nxt) or ("(elements)" in nxt) or ("(us)" in nxt)


def _unique_perf_column_names(tokens: List[str]) -> List[str]:
    seen: dict[str, int] = {}
    out: List[str] = []
    for raw in tokens:
        t = raw.strip()
        if t.startswith("#"):
            t = t[1:].strip() or "hash_col"
        key = t.lower()
        if key not in seen:
            seen[key] = 0
            out.append(t)
        else:
            seen[key] += 1
            out.append("{}_{}".format(t, seen[key]))
    return out


def _parse_rccl_header_column_tokens(header_line: str) -> List[str]:
    s = header_line.strip()
    if s.startswith("#"):
        s = s[1:].strip()
    return re.split(r"\s+", s)


def _legacy_read_csv_if_has_size_column(pd, path: Path, read_kw: dict):
    """
    Comma-separated tables (or mixed lines): tolerate bad rows; keep only if a size-like
    column name suggests real perf data (avoids turning MPI/slurm logs into fake tables).
    """
    kw = dict(read_kw)
    try:
        df = pd.read_csv(path, on_bad_lines="skip", **kw)
    except TypeError:
        kw.pop("on_bad_lines", None)
        try:
            df = pd.read_csv(path, **kw)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    for c in df.columns:
        if "size" in str(c).lower():
            return df
    return pd.DataFrame()


def _read_perf_dataframe(path: Path, read_kw: dict):
    """
    Load one ``.out`` file: prefer RCCL whitespace table after ``# size ...`` header;
    otherwise fall back to tolerant comma CSV only when column names include ``size``.
    """
    import pandas as pd

    enc = read_kw.get("encoding")
    try:
        if enc is not None:
            text = path.read_text(encoding=enc, errors="replace")
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
    except (OSError, UnicodeError) as exc:
        raise OSError("Could not read {}: {}".format(path, exc)) from exc

    lines = text.splitlines()
    hidx = _find_rccl_table_header_line_index(lines)
    if hidx is not None:
        tokens = _parse_rccl_header_column_tokens(lines[hidx])
        colnames = _unique_perf_column_names(tokens)
        skip_unit = 1 if _rccl_header_unit_row(lines, hidx) else 0
        skiprows = list(range(hidx + 1 + skip_unit))
        rccl_kw = dict(read_kw)
        rccl_kw.update(
            {
                "skiprows": skiprows,
                "header": None,
                "names": colnames,
                "sep": r"\s+",
                "engine": "python",
                "comment": "#",
            }
        )
        try:
            df = pd.read_csv(path, on_bad_lines="skip", **rccl_kw)
        except TypeError:
            rccl_kw.pop("on_bad_lines", None)
            df = pd.read_csv(path, **rccl_kw)
        if "size" in df.columns:
            df = df[pd.to_numeric(df["size"], errors="coerce").notna()].copy()
        rename_map = {}
        if "size" in df.columns:
            rename_map["size"] = "size_B"
        if "count" in df.columns:
            rename_map["count"] = "count_elements"
        if rename_map:
            df = df.rename(columns=rename_map)
        return df

    return _legacy_read_csv_if_has_size_column(pd, path, read_kw)


def load_data_files_from_directory(
    directory: Path,
    *,
    recursive: bool = True,
    ignore_single_node: bool = False,
    suffix: str = DEFAULT_DATA_SUFFIX,
    add_source_column: bool = False,
    source_column: str = "source_file",
    encoding: Optional[str] = None,
):
    """
    Read every matching text file (default ``*.out``) under ``directory`` as a table.

    Keys are the file name (e.g. ``report.out``), not the full path.

    Parameters
    ----------
    directory
        Folder to scan.
    recursive
        If True (default), include files in subdirectories (keys are relative paths
        with forward slashes, e.g. ``subdir/run.out``). Use False for the top directory only.
    suffix
        File suffix to match, including the leading dot (default ``.out``).
    add_source_column
        If True, each DataFrame gets ``source_column`` set to that key.
    source_column
        Column name when ``add_source_column`` is True.
    encoding
        Passed to ``pandas.read_csv`` (None uses pandas default).
    ignore_single_node
        If True, omit files whose relative path contains ``single-node``.

    Returns
    -------
    dict
        ``{ file_name_or_relative_path: DataFrame, ... }``
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas is required. Install with: pip install pandas"
        ) from exc

    result = {}
    read_kw = {}
    if encoding is not None:
        read_kw["encoding"] = encoding

    for key, path in discover_data_files(
        directory,
        recursive=recursive,
        ignore_single_node=ignore_single_node,
        suffix=suffix,
    ):
        try:
            df = _read_perf_dataframe(path, read_kw)
        except Exception as exc:
            raise RuntimeError(
                "Failed to parse data file {!r}: {}".format(key, exc)
            ) from exc
        if add_source_column:
            df = df.copy()
            df[source_column] = key
        result[key] = df

    return result


load_csvs_from_directory = load_data_files_from_directory

# Max bytes of each file embedded into HTML (decoded text); avoids huge single-file pages.
MAX_RAW_TEXT_BYTES_PER_FILE = 400_000


def read_raw_data_files(
    directory: Path,
    *,
    recursive: bool = True,
    ignore_single_node: bool = False,
    suffix: str = DEFAULT_DATA_SUFFIX,
    encoding: Optional[str] = None,
):
    """
    Read raw text from each matched data file (same discovery as loading tables).
    Used for the HTML report terminal viewer. Oversized files are truncated with a note.
    Returns ``{ relative_key: text, ... }`` in discovery order.
    """
    read_enc = encoding or "utf-8"
    truncate_note = (
        "\n\n[… truncated for embed: file exceeds {n} bytes; see original on disk …]\n"
    ).format(n=MAX_RAW_TEXT_BYTES_PER_FILE)
    out = {}
    for key, path in discover_data_files(
        directory,
        recursive=recursive,
        ignore_single_node=ignore_single_node,
        suffix=suffix,
    ):
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            out[key] = "[Could not read file: {}]\n".format(exc)
            continue
        truncated = len(raw_bytes) > MAX_RAW_TEXT_BYTES_PER_FILE
        chunk = raw_bytes[:MAX_RAW_TEXT_BYTES_PER_FILE]
        try:
            text = chunk.decode(read_enc, errors="replace")
        except LookupError:
            text = chunk.decode("utf-8", errors="replace")
        if truncated:
            text += truncate_note
        out[key] = text
    return out


_ERROR_PATTERNS = [
    ("Slurm", "slurmstepd error", re.compile(r"slurmstepd:.*error", re.IGNORECASE)),
    ("Slurm", "Job cancelled", re.compile(r"CANCELLED", re.IGNORECASE)),
    ("Slurm", "Time limit exceeded", re.compile(r"DUE TO TIME LIMIT", re.IGNORECASE)),
    ("Slurm", "OOM killed", re.compile(r"oom-kill|Exceeded.*memory.*limit|OUT_OF_MEMORY", re.IGNORECASE)),
    ("Slurm", "Node failure", re.compile(r"NODE_FAIL")),
    ("Slurm", "srun error", re.compile(r"srun:.*error", re.IGNORECASE)),
    ("Slurm", "Step aborted", re.compile(r"Job step aborted", re.IGNORECASE)),
    ("MPI", "MPI abort", re.compile(r"MPI_ABORT", re.IGNORECASE)),
    ("MPI", "ORTE error log", re.compile(r"ORTE_ERROR_LOG")),
    ("MPI", "PMIx error", re.compile(r"PMIX ERROR", re.IGNORECASE)),
    ("MPI", "Process rank failure", re.compile(r"mpirun.*noticed.*process", re.IGNORECASE)),
    ("MPI", "MPI error code", re.compile(r"MPI_ERR_")),
    ("NCCL/RCCL", "NCCL warning", re.compile(r"NCCL WARN")),
    ("NCCL/RCCL", "RCCL warning", re.compile(r"RCCL WARN")),
    ("NCCL/RCCL", "NCCL/RCCL error", re.compile(r"(?:NCCL|RCCL)\s+[Ee]rror")),
    ("System", "Segmentation fault", re.compile(r"Segmentation fault|SIGSEGV", re.IGNORECASE)),
    ("System", "Bus error", re.compile(r"Bus error|SIGBUS", re.IGNORECASE)),
    ("System", "Process killed", re.compile(r"SIGKILL")),
    ("System", "Core dump", re.compile(r"core dumped", re.IGNORECASE)),
    ("System", "Abort signal", re.compile(r"SIGABRT")),
    ("GPU", "CUDA/HIP error", re.compile(r"(?:CUDA|HIP)\s+error|cuda[Ee]rror|hip[Ee]rror")),
    ("GPU", "HSA error", re.compile(r"HSA_STATUS_ERROR")),
    ("GPU", "Device OOM", re.compile(r"out of memory", re.IGNORECASE)),
    ("Network", "Connection error", re.compile(r"Connection refused|Connection reset", re.IGNORECASE)),
    ("Network", "Network unreachable", re.compile(r"UNREACHABLE", re.IGNORECASE)),
]

_MAX_ERRORS_PER_FILE = 50
_MAX_ERROR_LINE_LENGTH = 200


def analyze_raw_file_errors(raw_texts: dict) -> dict:
    """
    Scan raw file texts for common Slurm, MPI, NCCL/RCCL, system, GPU, and
    network error patterns.  Returns a dict suitable for JSON embedding in the
    HTML dashboard.
    """
    files = []
    category_totals: dict[str, int] = {}
    clean_count = 0
    timeout_count = 0
    slurm_count = 0
    error_only_count = 0

    for key in sorted(raw_texts.keys()):
        text = raw_texts[key]
        tags = parse_perf_csv_filename_tags(key)
        node_count = tags.get("node_count")
        aws = tags.get("aws")
        ngdrlvl = tags.get("NGDRLVL")
        test_name = test_name_from_csv_filename_key(key)

        errors: list[dict] = []
        for line_num, line in enumerate(text.splitlines(), 1):
            if len(errors) >= _MAX_ERRORS_PER_FILE:
                break
            for category, label, pattern in _ERROR_PATTERNS:
                if pattern.search(line):
                    errors.append(
                        {
                            "category": category,
                            "pattern": label,
                            "line_num": line_num,
                            "text": line.strip()[:_MAX_ERROR_LINE_LENGTH],
                        }
                    )
                    break

        is_timeout = any("DUE TO TIME LIMIT" in line for line in text.splitlines())

        file_categories: dict[str, int] = {}
        for e in errors:
            cat = e["category"]
            file_categories[cat] = file_categories.get(cat, 0) + 1
            category_totals[cat] = category_totals.get(cat, 0) + 1

        has_non_slurm_error = any(
            c for c in file_categories if c != "Slurm"
        )
        has_slurm_error = "Slurm" in file_categories

        if has_non_slurm_error:
            status = "ERROR"
            error_only_count += 1
        elif is_timeout:
            status = "TIMEOUT"
            timeout_count += 1
        elif has_slurm_error:
            status = "SLURM"
            slurm_count += 1
        else:
            status = "OK"
            clean_count += 1

        files.append(
            {
                "key": key,
                "node_count": node_count,
                "aws": aws,
                "NGDRLVL": ngdrlvl,
                "test_name": test_name,
                "status": status,
                "error_count": len(errors),
                "categories": file_categories,
                "errors": errors,
            }
        )

    return {
        "files": files,
        "total_files": len(files),
        "clean_count": clean_count,
        "timeout_count": timeout_count,
        "slurm_count": slurm_count,
        "error_file_count": error_only_count,
        "by_category": category_totals,
    }


def infer_node_count_column(columns: List[str]) -> Optional[str]:
    """Pick a column that likely holds GPU/MPI node counts, or None."""
    normalized = {re.sub(r"\s+", "_", c.strip().lower()): c for c in columns}
    for cand in _NODE_COUNT_COLUMN_CANDIDATES:
        key = re.sub(r"\s+", "_", cand.strip().lower())
        if key in normalized:
            return normalized[key]
    for c in columns:
        cl = c.lower()
        if "node" in cl and "count" in cl:
            return c
    return None


def _sanitize_excel_sheet_name(name: str, max_len: int = 31) -> str:
    """Excel sheet names cannot include []:*?/\\ and are limited to 31 characters."""
    for ch in "[]:*?/\\":
        name = name.replace(ch, "_")
    name = name.strip() or "nodes"
    return name[:max_len]


def _allocate_excel_sheet_name(node_val: Any, used_sheet_names: set) -> str:
    """Pick a unique sheet name within Excel's 31-character limit."""
    base = _sanitize_excel_sheet_name(str(node_val))
    sheet = base
    n = 1
    while sheet in used_sheet_names:
        suffix = "_{}".format(n)
        room = 31 - len(suffix)
        if room < 1:
            room = 1
        sheet = base[:room] + suffix
        n += 1
    used_sheet_names.add(sheet)
    return sheet


def _node_count_sort_key(value: Any) -> Tuple[int, Any]:
    """Sort numeric node counts first (2, 4, 8), then other values by string."""
    if value is None or (isinstance(value, float) and value != value):  # NaN
        return (2, str(value))
    if isinstance(value, bool):
        return (1, str(value))
    if isinstance(value, int):
        return (0, value)
    if isinstance(value, float) and value.is_integer():
        return (0, int(value))
    try:
        return (0, int(value))
    except (TypeError, ValueError):
        try:
            f = float(value)
            if f.is_integer():
                return (0, int(f))
        except (TypeError, ValueError):
            pass
    return (1, str(value))


def merged_frames_from_loaded(data):
    """Concatenate all DataFrames from :func:`load_data_files_from_directory` (single table)."""
    import pandas as pd

    frames = list(data.values())
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def parse_perf_csv_filename_tags(key: str):
    """
    Parse metadata from common ``all_reduce_perf_mpi...`` output file names (e.g. ``.out``).

    Recognizes:

    - ``node_count``: ``.N-nodes.`` -> N; ``single-node`` -> 1
    - ``aws``: ``.AWS-on.`` / ``.AWS-off.`` -> the strings ``on`` or ``off``
    - ``NGDRLVL``: ``.NGDRLVL-XXX.`` -> site token ``XXX`` (e.g. LOC, SYS), uppercased

    Missing tokens return ``None``.
    """
    empty = {"node_count": None, "aws": None, "NGDRLVL": None}
    if not key:
        return dict(empty)
    name = str(key).replace("\\", "/")

    node_count = None
    lname = name.lower()
    if "single-node" in lname:
        node_count = 1
    else:
        match_nodes = re.search(r"\.(\d+)-nodes\.", name)
        if match_nodes:
            node_count = int(match_nodes.group(1))

    aws = None
    match_aws = re.search(r"\.AWS-(on|off)\.", name, flags=re.IGNORECASE)
    if match_aws:
        aws = match_aws.group(1).lower()

    ngdrlvl = None
    match_lvl = re.search(r"\.NGDRLVL-([A-Za-z0-9]+)\.", name, flags=re.IGNORECASE)
    if match_lvl:
        ngdrlvl = match_lvl.group(1).upper()

    return {"node_count": node_count, "aws": aws, "NGDRLVL": ngdrlvl}


def test_name_from_csv_filename_key(key: str) -> str:
    """
    First part of the file name before the first dot, e.g.
    ``all_reduce_perf_mpi.NGDRLVL-LOC....out`` -> ``all_reduce_perf_mpi``.
    """
    if not key:
        return ""
    base = str(key).replace("\\", "/").split("/")[-1]
    if "." in base:
        return base.split(".", 1)[0]
    return base


def node_count_from_perf_csv_filename(key: str):
    """
    Derive node count from common RCCL/all_reduce perf output file names.

    Examples: ``...10-nodes....out`` -> 10; ``...single-node...`` -> 1.
    Returns int or ``None`` if no pattern matches.
    """
    return parse_perf_csv_filename_tags(key)["node_count"]


def merged_frames_with_node_count_from_file_keys(data):
    """
    Like :func:`merged_frames_from_loaded`, but add columns from each output file name:

    ``node_count``, ``aws`` (``on`` / ``off``), ``NGDRLVL`` (site code after
    ``NGDRLVL-``).
    """
    import numpy as np
    import pandas as pd

    if not data:
        return pd.DataFrame()
    parts = []
    for key in sorted(data.keys()):
        frame = data[key].copy()
        tags = parse_perf_csv_filename_tags(key)
        frame["node_count"] = (
            tags["node_count"] if tags["node_count"] is not None else np.nan
        )
        frame["aws"] = tags["aws"]
        frame["NGDRLVL"] = tags["NGDRLVL"]
        parts.append(frame)
    return pd.concat(parts, ignore_index=True, sort=False)


def merged_frames_for_html_dashboard(data):
    """
    Merge all loaded tables with filename tags plus ``source_file`` and ``test_name``
    (prefix of the file name before the first ``.``) for the interactive HTML report.
    """
    import numpy as np
    import pandas as pd

    if not data:
        return pd.DataFrame()
    parts = []
    for key in sorted(data.keys()):
        frame = data[key].copy()
        tags = parse_perf_csv_filename_tags(key)
        frame["node_count"] = (
            tags["node_count"] if tags["node_count"] is not None else np.nan
        )
        frame["aws"] = tags["aws"]
        frame["NGDRLVL"] = tags["NGDRLVL"]
        frame["source_file"] = key
        frame["test_name"] = test_name_from_csv_filename_key(key)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True, sort=False)


def coerce_dashboard_numeric_columns(df):
    """
    After ``concat``, numeric columns may become ``object`` if some input files are empty.
    Coerce known numeric fields back for charting.
    """
    import pandas as pd

    string_cols = {
        "aws",
        "NGDRLVL",
        "source_file",
        "test_name",
        "type",
        "redop",
    }
    out = df.copy()
    for col in out.columns:
        if col in string_cols:
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _infer_chart_y_columns(df):
    """Numeric columns suitable as Y-axis metrics (exclude size / element count)."""
    import pandas as pd

    skip = {"size_B", "count_elements"}
    out = []
    for col in df.columns:
        if col in skip or col == "node_count":
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            out.append(col)
    out.sort(key=lambda c: (0 if ("bw" in c.lower() or "GB" in c) else 1, c))
    return out


def _resolve_message_size_column(df):
    if "size_B" in df.columns:
        return "size_B"
    for col in df.columns:
        if "size" in col.lower():
            return col
    return None


def _chart_x_axis_choices(df, size_col):
    """Ordered options for chart X-axis; node count first when present."""
    choices = []
    if "node_count" in df.columns:
        choices.append("node_count")
    if size_col and size_col in df.columns and size_col not in choices:
        choices.append(size_col)
    return choices


def normalize_html_output_path(path: Path) -> Path:
    """
    Ensure ``path`` ends with ``.html``, then avoid overwriting an existing file
    by appending an incrementing three-digit number (e.g. ``.000.html``,
    ``.001.html``, …) when the target already exists.
    """
    path = Path(path)
    if path.suffix.lower() != ".html":
        path = path.with_suffix(".html")
    if not path.exists():
        return path
    stem = path.stem
    parent = path.parent
    for n in range(1000):
        candidate = parent / "{}.{:03d}.html".format(stem, n)
        if not candidate.exists():
            return candidate
    raise RuntimeError(
        "Could not find an available filename after 1000 attempts for {!r}".format(
            str(path)
        )
    )


HTML_DASHBOARD_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>RCCL Performance Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
    :root {
      --bg: #1a1a2e; --surface: #161b22;
      --primary: #58a6ff; --primary-dark: #0d1117;
      --primary-light: #79c0ff; --accent: #0f3460;
      --cyan: #00d9ff; --red: #e94560;
      --text: #eee; --text-sec: #c9d1d9;
      --text-muted: #8b949e; --border: #30363d; --border-lt: #21262d;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
      color: var(--text);
    }
    * { box-sizing: border-box; margin: 0; }
    body { background: var(--bg); }
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: var(--bg); }
    ::-webkit-scrollbar-thumb { background: #444; border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: #666; }

    .topbar {
      background: var(--primary-dark); border-bottom: 2px solid var(--border);
      color: #fff; padding: 0.65rem 1.5rem;
      display: flex; align-items: center; gap: 1rem;
      box-shadow: 0 2px 6px rgba(0,0,0,.3);
      position: sticky; top: 0; z-index: 100;
    }
    .topbar h1 { font-size: 1.1rem; font-weight: 600; }
    #btn-home {
      display: none; padding: 0.28rem 0.65rem; font-size: 0.82rem;
      cursor: pointer; border-radius: 4px;
      border: 1px solid rgba(255,255,255,.15);
      background: rgba(255,255,255,.06); color: #c9d1d9;
    }
    #btn-home:hover { background: rgba(255,255,255,.12); }

    #landing {
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      min-height: calc(100vh - 2.8rem); padding: 2rem 1rem;
    }
    .landing-heading {
      font-size: 1.5rem; font-weight: 700; color: var(--primary-light); margin-bottom: 0.35rem;
    }
    .landing-sub {
      font-size: 0.92rem; color: var(--text-muted); margin-bottom: 2.5rem;
      text-align: center; max-width: 42rem; line-height: 1.55;
    }
    .card-row { display: flex; gap: 1.75rem; flex-wrap: wrap; justify-content: center; }
    .card-btn {
      width: 270px; padding: 2.2rem 1.5rem 1.8rem;
      border: 1px solid var(--border); border-radius: 14px;
      background: var(--surface); cursor: pointer; text-align: center;
      transition: border-color 0.2s, box-shadow 0.2s, transform 0.15s;
      box-shadow: 0 2px 10px rgba(0,0,0,.2); position: relative;
    }
    .card-btn:hover {
      border-color: var(--primary);
      box-shadow: 0 6px 20px rgba(88,166,255,.15);
      transform: translateY(-3px);
    }
    .card-icon {
      width: 48px; height: 48px; margin: 0 auto 1rem; border-radius: 12px;
      display: flex; align-items: center; justify-content: center;
      background: rgba(88,166,255,0.1);
    }
    .card-icon svg {
      width: 26px; height: 26px; stroke: var(--primary); fill: none;
      stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round;
    }
    .card-title {
      font-size: 1.05rem; font-weight: 600; color: var(--primary); margin-bottom: 0.4rem;
    }
    .card-desc { font-size: 0.83rem; color: var(--text-muted); line-height: 1.45; }
    .card-btn.placeholder-card { opacity: 0.55; }
    .card-btn.placeholder-card:hover {
      opacity: 0.75; border-color: var(--primary-light);
      box-shadow: 0 4px 14px rgba(88,166,255,.08); transform: translateY(-2px);
    }
    .badge {
      position: absolute; top: 0.75rem; right: 0.75rem;
      font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.04em;
      padding: 0.15rem 0.45rem; border-radius: 4px;
      background: rgba(88,166,255,0.15); color: var(--primary); font-weight: 600;
    }

    .view { display: none; padding: 1.25rem 1.5rem 2rem; max-width: 1400px; margin: 0 auto; }
    .view.active { display: block; }

    .panel {
      background: var(--surface); border-radius: 10px; padding: 1rem 1.15rem;
      margin-bottom: 1rem; box-shadow: 0 1px 4px rgba(0,0,0,.15);
      border: 1px solid var(--border);
    }
    p.hint { color: var(--text-sec); font-size: 0.88rem; margin: 0 0 1rem; line-height: 1.5; }
    .filters {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 0.75rem;
    }
    label.f {
      display: block; font-weight: 600; font-size: 0.8rem; margin-bottom: 0.25rem; color: var(--text-sec);
    }
    select[multiple] {
      width: 100%; min-height: 7rem; font-size: 0.85rem; padding: 0.25rem;
      border: 1px solid var(--border); border-radius: 4px;
      background: var(--primary-dark); color: var(--text);
    }
    select {
      background: var(--primary-dark); color: var(--text);
      border: 1px solid var(--border); border-radius: 4px; padding: 0.25rem;
    }
    select option { background: var(--primary-dark); color: var(--text); }
    .row2 { display: flex; flex-wrap: wrap; gap: 1rem; align-items: flex-end; margin-top: 0.75rem; }
    .row2 label { font-size: 0.85rem; }
    .row2 select, .row2 input { margin-left: 0.35rem; }
    input[type="checkbox"] { accent-color: var(--primary); }
    .chart-wrap {
      resize: both; overflow: hidden; min-width: 280px; min-height: 220px;
      height: 26rem; max-width: 100%; border: 1px solid var(--border);
      border-radius: 6px; position: relative; background: var(--primary-dark);
    }
    .chart-wrap canvas { display: block; width: 100% !important; height: 100% !important; }
    table { width: 100%; border-collapse: collapse; font-size: 0.8rem; }
    th, td { border: 1px solid var(--border); padding: 0.35rem 0.5rem; text-align: left; }
    th {
      background: var(--primary-dark); position: sticky; top: 0;
      font-weight: 600; color: var(--primary);
    }
    .table-wrap {
      resize: both; overflow: auto; margin-top: 0.5rem;
      min-width: 12rem; min-height: 8rem; height: 20rem; max-width: 100%;
      border: 1px solid var(--border); border-radius: 6px;
    }
    .muted { color: var(--text-muted); font-size: 0.85rem; }
    button:not(#btn-home):not(.card-btn) {
      padding: 0.35rem 0.75rem; font-size: 0.85rem; cursor: pointer; border-radius: 5px;
      border: 1px solid var(--border); background: var(--primary-dark); color: var(--text-sec);
      transition: all 0.2s;
    }
    button:not(#btn-home):not(.card-btn):hover {
      background: rgba(88,166,255,0.1); border-color: var(--primary); color: var(--primary);
    }
    .filter-subhint { font-size: 0.75rem; margin-bottom: 0.2rem; color: var(--text-muted); }
    .terminal-pre {
      background: var(--primary-dark); color: #c9d1d9;
      font-family: "SF Mono", "Consolas", "Monaco", "Courier New", monospace;
      font-size: 0.8rem; line-height: 1.45;
      padding: 1rem 1.15rem; margin: 0; border-radius: 8px; border: 1px solid var(--border);
      overflow: auto; max-height: min(75vh, 44rem); white-space: pre; tab-size: 4;
    }
    .placeholder-msg { text-align: center; padding: 4rem 2rem; color: var(--text-muted); }
    .placeholder-msg h2 { font-size: 1.2rem; margin-bottom: 0.5rem; color: var(--primary-light); }
    .placeholder-msg p { font-size: 0.9rem; line-height: 1.55; }

    /* Failure Analysis (mirrors LL_MOD1_T2) */
    .t2-page { max-width: 1600px; margin: 0 auto; }
    .t2-page h2 { color: #79c0ff; font-size: 16px; margin: 20px 0 10px; }
    .t2-subtitle { color: #8b949e; font-size: 12px; margin-bottom: 16px; }
    .stat-row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; }
    .stat-card { padding: 24px 36px; border-radius: 12px; border: 1px solid #30363d; background: #161b22; min-width: 160px; text-align: center; }
    .stat-card .num { font-size: 44px; font-weight: bold; }
    .stat-card .label { font-size: 14px; color: #8b949e; text-transform: uppercase; }
    .num-ok { color: #3fb950; } .num-error { color: #f85149; } .num-timeout { color: #d29922; } .num-slurm { color: #a371f7; } .num-total { color: #c9d1d9; }
    .section { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; margin-bottom: 16px; }
    .var-block { margin-bottom: 14px; }
    .var-name { font-family: monospace; font-size: 13px; color: #d2a8ff; font-weight: bold; margin-bottom: 4px; }
    .var-row { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
    .var-chip { display: inline-flex; align-items: center; gap: 4px; padding: 3px 10px; border-radius: 12px; font-size: 11px; font-family: monospace; border: 1px solid #30363d; }
    .var-chip .val { color: #c9d1d9; }
    .var-chip .counts { display: inline-flex; gap: 2px; }
    .var-chip .cnt { padding: 1px 5px; border-radius: 8px; font-size: 9px; font-weight: bold; }
    .cnt-ok { background: rgba(63,185,80,0.2); color: #3fb950; }
    .cnt-err { background: rgba(248,81,73,0.2); color: #f85149; }
    .cnt-timeout { background: rgba(210,153,34,0.2); color: #d29922; }
    .cnt-slurm { background: rgba(163,113,247,0.2); color: #a371f7; }
    .tbl-controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; }
    .tbl-controls input { padding: 6px 10px; border: 1px solid #30363d; border-radius: 6px; background: #0d1117; color: #c9d1d9; font-size: 12px; width: 220px; }
    .tbl-controls input:focus { outline: none; border-color: #58a6ff; }
    .sa-filter-btn { padding: 4px 10px; border: 1px solid #30363d; border-radius: 4px; background: #0d1117; color: #8b949e; font-size: 11px; cursor: pointer; }
    .sa-filter-btn:hover { border-color: #58a6ff; }
    .sa-filter-btn.active { border-color: #58a6ff; color: #58a6ff; background: rgba(88,166,255,0.1); }
    .run-table { width: 100%; border-collapse: collapse; font-size: 11px; }
    .run-table th { text-align: left; padding: 6px 8px; border-bottom: 2px solid #30363d; color: #8b949e; font-size: 10px; text-transform: uppercase; position: sticky; top: 0; background: #161b22; white-space: nowrap; }
    .run-table td { padding: 5px 8px; border-bottom: 1px solid #21262d; font-family: monospace; white-space: nowrap; }
    .run-table td.path-col { white-space: normal; word-break: break-all; font-size: 10px; }
    .run-table tr { cursor: pointer; }
    .run-table tr:hover { background: rgba(88,166,255,0.05); }
    .run-table tr.row-ok td:first-child { border-left: 3px solid #3fb950; }
    .run-table tr.row-error td:first-child { border-left: 3px solid #f85149; }
    .run-table tr.row-timeout td:first-child { border-left: 3px solid #d29922; }
    .run-table tr.row-slurm td:first-child { border-left: 3px solid #a371f7; }
    .tbl-scroll { overflow-x: auto; max-height: 70vh; overflow-y: auto; }
    td.td-ok { color: #3fb950; } td.td-error { color: #f85149; } td.td-timeout { color: #d29922; } td.td-slurm { color: #a371f7; }
    .modal-overlay { display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,0.8); z-index: 1000; justify-content: center; align-items: center; }
    .modal-overlay.active { display: flex; }
    .modal { background: #1a1a2e; border: 2px solid #58a6ff; border-radius: 10px; max-width: 90%; max-height: 90%; overflow: hidden; display: flex; flex-direction: column; }
    .modal-header { padding: 15px 20px; background: rgba(88,166,255,0.1); border-bottom: 1px solid #58a6ff; display: flex; justify-content: space-between; align-items: center; }
    .modal-header h3 { color: #58a6ff; font-size: 16px; }
    .modal-close { background: none; border: none; color: #888; font-size: 24px; cursor: pointer; padding: 0 5px; }
    .modal-close:hover { color: #e94560; }
    .modal-body { padding: 20px; overflow: auto; flex: 1; }
  </style>
</head>
<body>

<div class="topbar">
  <button id="btn-home" type="button">&#8592; Home</button>
  <h1>RCCL Performance Dashboard</h1>
</div>

<div id="landing">
  <div class="landing-heading">RCCL Test Results</div>
  <div class="landing-sub">Browse raw output files, visualize performance metrics
    with interactive graphs, or review a summary of all test results.</div>
  <div class="card-row">
    <div class="card-btn" data-view="raw-view">
      <div class="card-icon"><svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><polyline points="10 9 9 9 8 9"/></svg></div>
      <div class="card-title">Raw File Viewer</div>
      <div class="card-desc">Select an output file and view its unprocessed contents in a terminal-style display.</div>
    </div>
    <div class="card-btn" data-view="graphs-view">
      <div class="card-icon"><svg viewBox="0 0 24 24"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg></div>
      <div class="card-title">Performance Graphs</div>
      <div class="card-desc">Filter and chart bandwidth, latency, and other metrics across node counts and message sizes.</div>
    </div>
    <div class="card-btn" data-view="summary-view">
      <div class="card-icon"><svg viewBox="0 0 24 24"><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><rect x="8" y="2" width="8" height="4" rx="1" ry="1"/><line x1="9" y1="12" x2="15" y2="12"/><line x1="9" y1="16" x2="15" y2="16"/></svg></div>
      <div class="card-title">Failure Analysis</div>
      <div class="card-desc">Error scan &amp; correlation across all output files — Slurm, MPI, NCCL/RCCL, GPU, system.</div>
    </div>
  </div>
</div>

<!-- View 1: Raw file viewer -->
<div id="raw-view" class="view">
  <div class="panel">
    <div style="display:flex;gap:0.75rem;align-items:center;flex-wrap:wrap;margin-bottom:0.75rem;">
      <div>
        <label class="f" for="raw-node-select">Node count</label>
        <select id="raw-node-select" style="width:12rem;"></select>
      </div>
      <div id="raw-file-select-wrap" style="flex:1;min-width:16rem;">
        <label class="f" for="raw-file-select">File</label>
        <select id="raw-file-select" style="width:100%;"></select>
      </div>
      <div style="align-self:flex-end;">
        <button type="button" id="btn-raw-download">Download as .txt</button>
      </div>
      <span class="muted" id="raw-file-count" style="align-self:flex-end;"></span>
    </div>
    <pre id="raw-terminal" class="terminal-pre" aria-label="Raw file contents"></pre>
  </div>
</div>

<!-- View 2: Performance graphs -->
<div id="graphs-view" class="view">
  <p class="hint">Filter by node count, AWS, NGDRLVL, test name, and message size. In each list,
    <strong>Ctrl+click</strong> (Windows/Linux) or <strong>&#8984;+click</strong> (Mac) toggles an entry;
    <strong>Shift+click</strong> selects a range. Plain click selects only that row.
    Default chart X-axis is node count (switch to message size for bandwidth vs size curves).</p>
  <div class="panel">
    <div class="filters">
      <div>
        <label class="f" for="f-node">Node count <span class="muted">(Ctrl/&#8984;+click multi)</span></label>
        <select id="f-node" multiple></select>
        <div><button type="button" data-sel="f-node" data-all>All</button>
          <button type="button" data-sel="f-node" data-none>None</button></div>
      </div>
      <div>
        <label class="f" for="f-aws">AWS <span class="muted">(Ctrl/&#8984;+click multi)</span></label>
        <select id="f-aws" multiple></select>
        <div><button type="button" data-sel="f-aws" data-all>All</button>
          <button type="button" data-sel="f-aws" data-none>None</button></div>
      </div>
      <div>
        <label class="f" for="f-lvl">NGDRLVL <span class="muted">(Ctrl/&#8984;+click multi)</span></label>
        <select id="f-lvl" multiple></select>
        <div><button type="button" data-sel="f-lvl" data-all>All</button>
          <button type="button" data-sel="f-lvl" data-none>None</button></div>
      </div>
      <div>
        <label class="f" for="f-test">Test name <span class="muted">(Ctrl/&#8984;+click multi)</span></label>
        <div class="filter-subhint">Prefix before first dot in file name</div>
        <select id="f-test" multiple></select>
        <div><button type="button" data-sel="f-test" data-all>All</button>
          <button type="button" data-sel="f-test" data-none>None</button></div>
      </div>
      <div>
        <label class="f" for="f-size">Message size <span class="muted">(Ctrl/&#8984;+click multi)</span></label>
        <select id="f-size" multiple></select>
        <div><button type="button" data-sel="f-size" data-all>All</button>
          <button type="button" data-sel="f-size" data-none>None</button></div>
      </div>
    </div>
    <div class="row2">
      <label>X axis <select id="x-axis"></select></label>
      <label>Y metric <select id="y-metric"></select></label>
      <label><input type="checkbox" id="log-x"/> Logarithmic X axis</label>
      <span class="muted" id="status"></span>
    </div>
  </div>
  <div class="panel">
    <span class="muted">Drag the bottom-right corner of the chart area to resize.</span>
    <div class="chart-wrap" id="chart-wrap" title="Drag the bottom-right corner to resize">
      <canvas id="chart"></canvas>
    </div>
  </div>
  <div class="panel">
    <strong>Filtered rows</strong> <span class="muted" id="row-count"></span>
    <span class="muted"> &mdash; drag the table area corner to resize.</span>
    <div class="table-wrap" title="Drag the bottom-right corner to resize">
      <table id="data-table"><thead></thead><tbody></tbody></table>
    </div>
  </div>
</div>

<!-- View 3: Failure Analysis -->
<div id="summary-view" class="view">
<div class="t2-page">
  <div class="t2-subtitle" id="sa-subtitle"></div>
  <div class="stat-row" id="sa-stats"></div>

  <div style="display:flex;gap:10px;margin-bottom:16px;" id="sa-section-btns">
    <button class="sa-filter-btn" id="sa-btn-corr">Error Correlation</button>
    <button class="sa-filter-btn" id="sa-btn-details">Run Details</button>
    <button class="sa-filter-btn" id="sa-btn-charts">Charts</button>
  </div>

  <div class="section" id="sa-correlation" style="display:none;">
    <h2>Error Correlation by Configuration</h2>
    <p style="font-size:11px;color:#8b949e;margin-bottom:10px;">
      OK/Error counts for each configuration value. Helps identify which settings correlate with failures.</p>
    <div id="sa-var-blocks"></div>
  </div>

  <div class="section" id="sa-run-details" style="display:none;">
    <h2>Run Details</h2>
    <div class="tbl-controls">
      <input type="text" id="sa-search" placeholder="Search file name, NGDRLVL, test...">
      <span id="sa-filter-btns"></span>
    </div>
    <div class="tbl-scroll">
      <table class="run-table" id="sa-table">
        <thead><tr>
          <th>Status</th><th>File</th><th>Nodes</th><th>NGDRLVL</th><th>AWS</th><th>Test</th><th>Errors</th><th>Categories</th>
        </tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div class="section" id="sa-charts-section" style="display:none;">
    <h2>Charts</h2>
    <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:12px;">
      <select id="sa-chart-select" style="padding:6px 10px;border:1px solid #30363d;border-radius:6px;background:#0d1117;color:#c9d1d9;font-size:12px;">
        <option value="status-by-node">Status by Node Count (OK / Error / Timeout)</option>
        <option value="fail-by-aws">Error + Timeout by Node Count &amp; AWS</option>
      </select>
      <span id="sa-chart-toggles-status" style="display:none;">
        <button class="sa-filter-btn active" data-series="0" style="border-color:#3fb950;color:#3fb950;">OK</button>
        <button class="sa-filter-btn active" data-series="1" style="border-color:#f85149;color:#f85149;">Error</button>
        <button class="sa-filter-btn active" data-series="2" style="border-color:#d29922;color:#d29922;">Timeout</button>
        <button class="sa-filter-btn active" data-series="3" style="border-color:#a371f7;color:#a371f7;">Slurm</button>
      </span>
      <span id="sa-chart-toggles-aws" style="display:none;">
        <button class="sa-filter-btn active" data-series="0" style="border-color:#58a6ff;color:#58a6ff;">AWS on</button>
        <button class="sa-filter-btn active" data-series="1" style="border-color:#a371f7;color:#a371f7;">AWS off</button>
        <button class="sa-filter-btn active" data-series="2" style="border-color:#8b949e;color:#8b949e;">AWS unset</button>
      </span>
    </div>
    <div style="position:relative;max-width:1000px;height:450px;">
      <canvas id="sa-chart-canvas"></canvas>
    </div>
  </div>
</div>

<div class="modal-overlay" id="sa-modal">
  <div class="modal" onclick="event.stopPropagation()">
    <div class="modal-header">
      <h3 id="sa-modal-title">Error Details</h3>
      <button class="modal-close" id="sa-modal-close">&times;</button>
    </div>
    <div class="modal-body">
      <table class="run-table" id="sa-modal-table">
        <thead><tr><th>Line</th><th>Category</th><th>Pattern</th><th>Text</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>
</div>
</div>

<script>
const RAW_DATA = __DATA_JSON__;
const Y_METRICS = __Y_METRICS_JSON__;
const SIZE_COLUMN = __SIZE_COLUMN__;
const X_AXIS_CHOICES = __X_AXIS_CHOICES_JSON__;
const RAW_FILE_TEXTS = __RAW_SOURCES_JSON__;
const ERROR_SUMMARY = __ERROR_SUMMARY_JSON__;

const COL_NODE = "node_count";
const COL_AWS  = "aws";
const COL_LVL  = "NGDRLVL";
const COL_TEST = "test_name";
const COL_SIZE = SIZE_COLUMN;

/* ---------- Navigation ---------- */
(function () {
  const BASE_TITLE = "RCCL Performance Dashboard";
  const VIEW_TITLES = {
    "raw-view": "Raw File Viewer",
    "graphs-view": "Performance Graphs",
    "summary-view": "Failure Analysis"
  };
  const landing = document.getElementById("landing");
  const btnHome = document.getElementById("btn-home");
  const views   = document.querySelectorAll(".view");
  const cards   = document.querySelectorAll(".card-btn");

  function showLanding() {
    views.forEach(v => v.classList.remove("active"));
    landing.style.display = "";
    btnHome.style.display = "none";
    document.title = BASE_TITLE;
  }

  window._showView = function (id) {
    landing.style.display = "none";
    views.forEach(v => v.classList.toggle("active", v.id === id));
    btnHome.style.display = "inline-block";
    document.title = BASE_TITLE + " \u2014 " + (VIEW_TITLES[id] || id);
    if (id === "graphs-view")  requestAnimationFrame(window._initGraphs);
    if (id === "raw-view")     window._initRawViewer();
    if (id === "summary-view") window._initSummary();
  };

  cards.forEach(card => {
    card.addEventListener("click", () => window._showView(card.getAttribute("data-view")));
  });
  btnHome.addEventListener("click", showLanding);
})();

/* ---------- Helpers ---------- */
function canon(v) {
  if (v === null || v === undefined) return "__null__";
  if (typeof v === "number" && Number.isNaN(v)) return "__null__";
  return String(v);
}

function uniq(key) {
  const s = new Set();
  RAW_DATA.forEach(r => s.add(canon(r[key])));
  return Array.from(s).sort((a, b) => {
    const na = parseFloat(a), nb = parseFloat(b);
    if (!Number.isNaN(na) && !Number.isNaN(nb) && a === String(na) && b === String(nb))
      return na - nb;
    return a.localeCompare(b, undefined, { numeric: true });
  });
}

function fillMulti(selId, values) {
  const el = document.getElementById(selId);
  el.innerHTML = "";
  values.forEach(v => {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v === "__null__" ? "(empty)" : v;
    opt.selected = true;
    el.appendChild(opt);
  });
}

function selectedValues(selId) {
  const el = document.getElementById(selId);
  return Array.from(el.selectedOptions).map(o => o.value);
}

const multiSelectAnchor = {};

function setupMultiSelectModifiers(selId) {
  const sel = document.getElementById(selId);
  if (!sel) return;
  sel.addEventListener("mousedown", function (e) {
    if (e.button !== 0) return;
    const opt = e.target;
    if (!opt || opt.tagName !== "OPTION") return;
    e.preventDefault();
    const idx = opt.index;
    if (e.ctrlKey || e.metaKey) {
      opt.selected = !opt.selected;
      multiSelectAnchor[selId] = idx;
    } else if (e.shiftKey && multiSelectAnchor[selId] != null) {
      const anchor = multiSelectAnchor[selId];
      const lo = Math.min(anchor, idx);
      const hi = Math.max(anchor, idx);
      for (let i = lo; i <= hi; i++) sel.options[i].selected = true;
      multiSelectAnchor[selId] = idx;
    } else {
      for (let i = 0; i < sel.options.length; i++) sel.options[i].selected = (i === idx);
      multiSelectAnchor[selId] = idx;
    }
    refresh();
  });
}

function filterRows() {
  const sn = new Set(selectedValues("f-node"));
  const sa = new Set(selectedValues("f-aws"));
  const sl = new Set(selectedValues("f-lvl"));
  const st = new Set(selectedValues("f-test"));
  const ss = new Set(selectedValues("f-size"));
  return RAW_DATA.filter(r =>
    sn.has(canon(r[COL_NODE])) &&
    sa.has(canon(r[COL_AWS])) &&
    sl.has(canon(r[COL_LVL])) &&
    st.has(canon(r[COL_TEST])) &&
    ss.has(canon(r[COL_SIZE]))
  );
}

function seriesLabel(r, xKey) {
  const parts = [];
  if (xKey !== COL_NODE) parts.push("n=" + canon(r[COL_NODE]));
  parts.push("aws=" + canon(r[COL_AWS]));
  parts.push(canon(r[COL_LVL]));
  parts.push(canon(r[COL_TEST]));
  if (xKey !== COL_SIZE) parts.push(COL_SIZE + "=" + canon(r[COL_SIZE]));
  return parts.join(" ");
}

let chart;
let chartResizeObserver;

function ensureChartResizeObserver() {
  const wrap = document.getElementById("chart-wrap");
  if (!wrap || chartResizeObserver) return;
  chartResizeObserver = new ResizeObserver(function () {
    if (chart) chart.resize();
  });
  chartResizeObserver.observe(wrap);
}

function buildChart() {
  const xKey = document.getElementById("x-axis").value;
  const yKey = document.getElementById("y-metric").value;
  const logX = document.getElementById("log-x").checked;
  const rows = filterRows();
  document.getElementById("status").textContent = rows.length + " points after filters";

  const bySeries = new Map();
  rows.forEach(r => {
    const lbl = seriesLabel(r, xKey);
    if (!bySeries.has(lbl)) bySeries.set(lbl, []);
    const x = r[xKey];
    const y = r[yKey];
    if (x === null || x === undefined || y === null || y === undefined) return;
    if (typeof y === "number" && Number.isNaN(y)) return;
    const xv = Number(x);
    if (Number.isNaN(xv)) return;
    if (logX && xv <= 0) return;
    bySeries.get(lbl).push({ x: xv, y: Number(y) });
  });

  const datasets = [];
  const colors = [
    "#58a6ff", "#f85149", "#3fb950", "#d29922", "#a371f7", "#00d9ff", "#ff6b35", "#79c0ff"
  ];
  let ci = 0;
  for (const [label, pts] of bySeries) {
    pts.sort((a, b) => a.x - b.x);
    if (pts.length === 0) continue;
    datasets.push({
      label,
      data: pts,
      borderColor: colors[ci % colors.length],
      backgroundColor: "transparent",
      tension: 0.15,
      pointRadius: 3,
      pointHitRadius: 8
    });
    ci++;
  }

  const ctx = document.getElementById("chart");
  if (chart) chart.destroy();
  chart = new Chart(ctx, {
    type: "line",
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "nearest", intersect: false },
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 10 }, color: "#c9d1d9" } },
        title: { display: true, text: yKey + " vs " + xKey, color: "#c9d1d9" }
      },
      scales: {
        x: {
          type: logX ? "logarithmic" : "linear",
          title: { display: true, text: xKey, color: "#c9d1d9" },
          grid: { color: "#21262d" },
          ticks: { color: "#8b949e" }
        },
        y: {
          title: { display: true, text: yKey, color: "#c9d1d9" },
          grid: { color: "#21262d" },
          ticks: { color: "#8b949e" }
        }
      }
    }
  });
  if (chart) chart.resize();
}

function buildTable() {
  const rows = filterRows();
  const xKey = document.getElementById("x-axis").value;
  const yKey = document.getElementById("y-metric").value;
  document.getElementById("row-count").textContent = "(" + rows.length + " rows)";

  const thead = document.querySelector("#data-table thead");
  const tbody = document.querySelector("#data-table tbody");
  const sample = rows[0] || RAW_DATA[0];
  if (!sample) {
    thead.innerHTML = "";
    tbody.innerHTML = "";
    return;
  }
  const prefer = [xKey, yKey, COL_NODE, COL_AWS, COL_LVL, COL_TEST, COL_SIZE, "source_file"];
  const keys = [];
  prefer.forEach(k => { if (k in sample && !keys.includes(k)) keys.push(k); });
  Object.keys(sample).forEach(k => { if (!keys.includes(k)) keys.push(k); });
  thead.innerHTML = "<tr>" + keys.map(k => "<th>" + k + "</th>").join("") + "</tr>";
  tbody.innerHTML = rows.slice(0, 500).map(r =>
    "<tr>" + keys.map(k => {
      let v = r[k];
      if (v === null || v === undefined) v = "";
      return "<td>" + String(v) + "</td>";
    }).join("") + "</tr>"
  ).join("");
  if (rows.length > 500)
    tbody.innerHTML += "<tr><td colspan='" + keys.length + "'><em>Showing first 500 rows</em></td></tr>";
}

function refresh() {
  buildChart();
  buildTable();
}

/* ---------- Deferred: graphs ---------- */
let _graphsReady = false;
window._initGraphs = function () {
  if (_graphsReady) return;
  _graphsReady = true;

  if (!COL_SIZE || !RAW_DATA.length || !X_AXIS_CHOICES.length) {
    document.getElementById("graphs-view").innerHTML =
      "<div class='panel placeholder-msg'><h2>No Data</h2><p>Missing required columns or no data rows.</p></div>";
    return;
  }

  document.getElementById("x-axis").innerHTML =
    X_AXIS_CHOICES.map(c => "<option value='" + c + "'>" + c + "</option>").join("");
  document.getElementById("y-metric").innerHTML =
    Y_METRICS.map(m => "<option value='" + m + "'>" + m + "</option>").join("");
  fillMulti("f-node", uniq(COL_NODE));
  fillMulti("f-aws", uniq(COL_AWS));
  fillMulti("f-lvl", uniq(COL_LVL));
  fillMulti("f-test", uniq(COL_TEST));
  fillMulti("f-size", uniq(COL_SIZE));

  document.querySelectorAll("button[data-all]").forEach(btn => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-sel");
      Array.from(document.getElementById(id).options).forEach(o => o.selected = true);
      delete multiSelectAnchor[id];
      refresh();
    });
  });
  document.querySelectorAll("button[data-none]").forEach(btn => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-sel");
      Array.from(document.getElementById(id).options).forEach(o => o.selected = false);
      delete multiSelectAnchor[id];
      refresh();
    });
  });

  ensureChartResizeObserver();

  ["f-node", "f-aws", "f-lvl", "f-test", "f-size"].forEach(setupMultiSelectModifiers);

  ["x-axis", "y-metric", "log-x"].forEach(id => {
    const el = document.getElementById(id);
    el.addEventListener("change", refresh);
    if (el.type === "checkbox") el.addEventListener("click", refresh);
  });

  refresh();
};

/* ---------- Deferred: raw viewer ---------- */
let _rawReady = false;

window._initRawViewer = function () {
  if (_rawReady) return;
  _rawReady = true;

  const keys = Object.keys(RAW_FILE_TEXTS).sort((a, b) =>
    a.localeCompare(b, undefined, { numeric: true })
  );
  const nodeSel = document.getElementById("raw-node-select");
  const fileSel = document.getElementById("raw-file-select");
  const pre = document.getElementById("raw-terminal");
  const btnDl = document.getElementById("btn-raw-download");
  const countSpan = document.getElementById("raw-file-count");

  if (!keys.length) {
    if (countSpan) countSpan.textContent = "No source files embedded.";
    pre.textContent = "";
    return;
  }
  if (countSpan) countSpan.textContent = keys.length + " file(s) available";

  const groups = new Map();
  const dirPattern = /^N(\d+)\//i;
  keys.forEach(k => {
    const m = k.match(dirPattern);
    const label = m ? m[1] + " Nodes" : "Other";
    const sortKey = m ? parseInt(m[1], 10) : Infinity;
    if (!groups.has(label)) groups.set(label, { sortKey, files: [] });
    groups.get(label).files.push(k);
  });

  const sorted = Array.from(groups.entries()).sort((a, b) => a[1].sortKey - b[1].sortKey);

  sorted.forEach(([label, group]) => {
    const o = document.createElement("option");
    o.value = label;
    o.textContent = label + " (" + group.files.length + ")";
    nodeSel.appendChild(o);
  });

  function populateFiles() {
    const chosen = nodeSel.value;
    const entry = sorted.find(([l]) => l === chosen);
    fileSel.innerHTML = "";
    if (!entry) return;
    entry[1].files.forEach(k => {
      const o = document.createElement("option");
      o.value = k;
      const fname = k.includes("/") ? k.split("/").slice(1).join("/") : k;
      o.textContent = fname;
      fileSel.appendChild(o);
    });
    showText();
  }

  function showText() {
    const k = fileSel.value;
    pre.textContent = RAW_FILE_TEXTS[k] != null ? RAW_FILE_TEXTS[k] : "";
  }

  nodeSel.addEventListener("change", populateFiles);
  fileSel.addEventListener("change", showText);

  if (sorted.length) {
    nodeSel.value = sorted[0][0];
    populateFiles();
  }

  if (btnDl) {
    btnDl.addEventListener("click", function () {
      const k = fileSel.value || "";
      const body = RAW_FILE_TEXTS[k] != null ? RAW_FILE_TEXTS[k] : "";
      const blob = new Blob([body], { type: "text/plain;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = (k || "raw").split("/").join("_") + ".txt";
      a.click();
      URL.revokeObjectURL(a.href);
    });
  }
};

/* ---------- Deferred: summary ---------- */
let _summaryReady = false;

window._initSummary = function () {
  if (_summaryReady) return;
  _summaryReady = true;

  const S = ERROR_SUMMARY;
  if (!S || !S.files) return;

  const CAT_COLORS = {
    "Slurm": "#d29922", "MPI": "#f85149", "NCCL/RCCL": "#a371f7",
    "System": "#ff6b35", "GPU": "#00d9ff", "Network": "#8b949e"
  };
  function catColor(c) { return CAT_COLORS[c] || "#58a6ff"; }
  function esc(s) { return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }

  const nCats = Object.keys(S.by_category).length;
  document.getElementById("sa-subtitle").innerHTML =
    "Generated from <b>" + S.total_files + "</b> output files &mdash; " +
    nCats + " error " + (nCats === 1 ? "category" : "categories") + " detected";

  /* stat cards */
  const statsRow = document.getElementById("sa-stats");
  var toCount = S.timeout_count || 0;
  var slCount = S.slurm_count || 0;
  function addCard(num, label, cls) {
    statsRow.innerHTML += '<div class="stat-card"><div class="num ' + cls + '">' + num +
      '</div><div class="label">' + label + '</div></div>';
  }
  addCard(S.clean_count, "OK", "num-ok");
  addCard(S.error_file_count, "Error", "num-error");
  addCard(toCount, "Timeout", "num-timeout");
  addCard(slCount, "Slurm", "num-slurm");
  addCard(S.total_files, "Total", "num-total");

  /* correlation blocks — group by node_count, NGDRLVL, AWS */
  const VARS = [
    { field: "node_count", label: "Node Count", fmt: function(v) { return v != null ? v + " nodes" : "unknown"; } },
    { field: "NGDRLVL",    label: "NGDRLVL",    fmt: function(v) { return v || "unset"; } },
    { field: "aws",        label: "AWS",         fmt: function(v) { return v || "unset"; } }
  ];
  const varDiv = document.getElementById("sa-var-blocks");
  var hasAnyVar = false;
  VARS.forEach(function(V) {
    var vals = {};
    S.files.forEach(function(f) {
      var v = f[V.field];
      var k = v != null ? String(v) : "__null__";
      if (!vals[k]) vals[k] = { raw: v, ok: 0, err: 0, timeout: 0, slurm: 0 };
      if (f.status === "OK") vals[k].ok++;
      else if (f.status === "TIMEOUT") vals[k].timeout++;
      else if (f.status === "SLURM") vals[k].slurm++;
      else vals[k].err++;
    });
    var keys = Object.keys(vals);
    if (keys.length < 2) return;
    hasAnyVar = true;
    var html = '<div class="var-block"><div class="var-name">' + esc(V.label) + '</div><div class="var-row">';
    keys.sort(function(a,b) {
      var an = Number(vals[a].raw), bn = Number(vals[b].raw);
      if (!isNaN(an) && !isNaN(bn)) return an - bn;
      return String(vals[a].raw).localeCompare(String(vals[b].raw));
    }).forEach(function(k) {
      var d = vals[k];
      html += '<div class="var-chip"><span class="val">' + esc(V.fmt(d.raw)) + '</span>' +
        '<span class="counts">' +
        (d.ok ? '<span class="cnt cnt-ok">' + d.ok + ' ok</span>' : '') +
        (d.err ? '<span class="cnt cnt-err">' + d.err + ' err</span>' : '') +
        (d.timeout ? '<span class="cnt cnt-timeout">' + d.timeout + ' timeout</span>' : '') +
        (d.slurm ? '<span class="cnt cnt-slurm">' + d.slurm + ' slurm</span>' : '') +
        '</span></div>';
    });
    html += '</div></div>';
    varDiv.innerHTML += html;
  });
  var corrSection = document.getElementById("sa-correlation");
  var detailsSection = document.getElementById("sa-run-details");
  var btnCorr = document.getElementById("sa-btn-corr");
  var btnDetails = document.getElementById("sa-btn-details");

  if (!hasAnyVar) btnCorr.style.display = "none";

  btnCorr.addEventListener("click", function() {
    var visible = corrSection.style.display !== "none";
    corrSection.style.display = visible ? "none" : "";
    btnCorr.classList.toggle("active", !visible);
  });
  btnDetails.addEventListener("click", function() {
    var visible = detailsSection.style.display !== "none";
    detailsSection.style.display = visible ? "none" : "";
    btnDetails.classList.toggle("active", !visible);
  });

  /* charts section toggle + rendering */
  var chartsSection = document.getElementById("sa-charts-section");
  var btnCharts = document.getElementById("sa-btn-charts");
  var chartSelect = document.getElementById("sa-chart-select");
  var saChartInstance = null;

  function buildSaChart() {
    var mode = chartSelect.value;
    if (saChartInstance) { saChartInstance.destroy(); saChartInstance = null; }

    var nodeSet = {};
    S.files.forEach(function(f) {
      var n = f.node_count != null ? f.node_count : "unknown";
      if (!nodeSet[n]) nodeSet[n] = { ok: 0, err: 0, timeout: 0, slurm: 0, awsOn: 0, awsOff: 0, awsUnset: 0 };
      var b = nodeSet[n];
      if (f.status === "OK") b.ok++;
      else if (f.status === "TIMEOUT") b.timeout++;
      else if (f.status === "SLURM") b.slurm++;
      else b.err++;
      if (f.status !== "OK") {
        if (f.aws === "on") b.awsOn++;
        else if (f.aws === "off") b.awsOff++;
        else b.awsUnset++;
      }
    });

    var numericKeys = Object.keys(nodeSet).filter(function(k) { return !isNaN(Number(k)); }).map(Number).sort(function(a,b){return a-b;});
    var hasNonNumeric = Object.keys(nodeSet).some(function(k) { return isNaN(Number(k)); });

    var allX = [];
    if (numericKeys.length >= 2) {
      for (var n = numericKeys[0]; n <= numericKeys[numericKeys.length - 1]; n++) {
        allX.push(n);
      }
    } else {
      allX = numericKeys.slice();
    }
    if (hasNonNumeric) allX.push("unknown");

    function pt(x, val) { return { x: x, y: val }; }
    var empty = { ok: 0, err: 0, timeout: 0, slurm: 0, awsOn: 0, awsOff: 0, awsUnset: 0 };

    var datasets;
    if (mode === "status-by-node") {
      datasets = [
        { label: "OK",      data: allX.map(function(x) { var d = nodeSet[x] || empty; return pt(x, d.ok); }),      borderColor: "#3fb950", backgroundColor: "rgba(63,185,80,0.15)", tension: 0.3, pointRadius: 5, fill: true, spanGaps: false },
        { label: "Error",   data: allX.map(function(x) { var d = nodeSet[x] || empty; return pt(x, d.err); }),     borderColor: "#f85149", backgroundColor: "rgba(248,81,73,0.15)", tension: 0.3, pointRadius: 5, fill: true, spanGaps: false },
        { label: "Timeout", data: allX.map(function(x) { var d = nodeSet[x] || empty; return pt(x, d.timeout); }), borderColor: "#d29922", backgroundColor: "rgba(210,153,34,0.15)", tension: 0.3, pointRadius: 5, fill: true, spanGaps: false },
        { label: "Slurm",   data: allX.map(function(x) { var d = nodeSet[x] || empty; return pt(x, d.slurm); }),   borderColor: "#a371f7", backgroundColor: "rgba(163,113,247,0.15)", tension: 0.3, pointRadius: 5, fill: true, spanGaps: false }
      ];
    } else {
      datasets = [
        { label: "AWS on",    data: allX.map(function(x) { var d = nodeSet[x] || empty; return pt(x, d.awsOn); }),    borderColor: "#58a6ff", backgroundColor: "rgba(88,166,255,0.15)", tension: 0.3, pointRadius: 5, fill: true, spanGaps: false },
        { label: "AWS off",   data: allX.map(function(x) { var d = nodeSet[x] || empty; return pt(x, d.awsOff); }),   borderColor: "#a371f7", backgroundColor: "rgba(163,113,247,0.15)", tension: 0.3, pointRadius: 5, fill: true, spanGaps: false },
        { label: "AWS unset", data: allX.map(function(x) { var d = nodeSet[x] || empty; return pt(x, d.awsUnset); }), borderColor: "#8b949e", backgroundColor: "rgba(139,148,158,0.15)", tension: 0.3, pointRadius: 5, fill: true, spanGaps: false }
      ];
    }

    var useLinear = numericKeys.length > 0 && !hasNonNumeric;
    var xScale;
    if (useLinear) {
      xScale = { type: "linear", title: { display: true, text: "Node Count", color: "#8b949e" }, ticks: { color: "#8b949e", stepSize: 1, callback: function(v) { return Number.isInteger(v) ? v : ""; } }, grid: { color: "#21262d" } };
    } else {
      xScale = { type: "category", labels: allX.map(function(x) { return x + " nodes"; }), title: { display: true, text: "Node Count", color: "#8b949e" }, ticks: { color: "#8b949e" }, grid: { color: "#21262d" } };
    }

    var ctx = document.getElementById("sa-chart-canvas").getContext("2d");
    saChartInstance = new Chart(ctx, {
      type: "line",
      data: { datasets: datasets },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: "#c9d1d9", font: { size: 13 } } },
          title: {
            display: true,
            text: mode === "status-by-node" ? "Status by Node Count" : "Error + Timeout by Node Count & AWS",
            color: "#79c0ff", font: { size: 16 }
          },
          tooltip: { callbacks: { title: function(items) { return items[0].raw.x + " nodes"; } } }
        },
        scales: {
          x: xScale,
          y: { title: { display: true, text: "File Count", color: "#8b949e" }, ticks: { color: "#8b949e", stepSize: 1 }, grid: { color: "#21262d" }, beginAtZero: true }
        }
      }
    });
    applySeriesVisibility();
  }

  var togglesStatus = document.getElementById("sa-chart-toggles-status");
  var togglesAws = document.getElementById("sa-chart-toggles-aws");

  function activeToggles() {
    return chartSelect.value === "status-by-node" ? togglesStatus : togglesAws;
  }

  function updateTogglesVisibility() {
    togglesStatus.style.display = chartSelect.value === "status-by-node" ? "" : "none";
    togglesAws.style.display = chartSelect.value === "fail-by-aws" ? "" : "none";
  }

  function applySeriesVisibility() {
    if (!saChartInstance) return;
    activeToggles().querySelectorAll("[data-series]").forEach(function(btn) {
      var idx = parseInt(btn.getAttribute("data-series"));
      saChartInstance.setDatasetVisibility(idx, btn.classList.contains("active"));
    });
    saChartInstance.update();
  }

  function onToggleClick(e) {
    var btn = e.target.closest("[data-series]");
    if (!btn) return;
    btn.classList.toggle("active");
    applySeriesVisibility();
  }
  togglesStatus.addEventListener("click", onToggleClick);
  togglesAws.addEventListener("click", onToggleClick);

  btnCharts.addEventListener("click", function() {
    var visible = chartsSection.style.display !== "none";
    chartsSection.style.display = visible ? "none" : "";
    btnCharts.classList.toggle("active", !visible);
    if (!visible) { updateTogglesVisibility(); requestAnimationFrame(buildSaChart); }
  });
  chartSelect.addEventListener("change", function() {
    updateTogglesVisibility();
    if (chartsSection.style.display !== "none") buildSaChart();
  });

  /* filter buttons */
  var okCount = S.clean_count, errCount = S.error_file_count;
  var btnSpan = document.getElementById("sa-filter-btns");
  btnSpan.innerHTML =
    '<button class="sa-filter-btn active" data-filter="all">All (' + S.total_files + ')</button>' +
    '<button class="sa-filter-btn" data-filter="OK">OK (' + okCount + ')</button>' +
    '<button class="sa-filter-btn" data-filter="ERROR">Error (' + errCount + ')</button>' +
    '<button class="sa-filter-btn" data-filter="TIMEOUT">Timeout (' + toCount + ')</button>' +
    '<button class="sa-filter-btn" data-filter="SLURM">Slurm (' + slCount + ')</button>';

  var saFilter = "all";
  var saSearch = "";
  var saSort = { col: 0, asc: true };
  var tbody = document.querySelector("#sa-table tbody");
  var searchBox = document.getElementById("sa-search");

  function sortKey(f, col) {
    switch (col) {
      case 0: return f.status;
      case 1: return f.key;
      case 2: return f.node_count != null ? f.node_count : -1;
      case 3: return f.NGDRLVL || "";
      case 4: return f.aws || "";
      case 5: return f.test_name || "";
      case 6: return f.error_count;
      case 7: return Object.keys(f.categories || {}).join(",");
      default: return "";
    }
  }

  function renderTable() {
    var files = S.files.filter(function(f) {
      if (saFilter !== "all" && f.status !== saFilter) return false;
      if (saSearch) {
        var q = saSearch.toLowerCase();
        var hay = (f.key + " " + (f.NGDRLVL||"") + " " + (f.aws||"") + " " + (f.test_name||"")).toLowerCase();
        if (hay.indexOf(q) < 0) return false;
      }
      return true;
    });
    files.sort(function(a, b) {
      var av = sortKey(a, saSort.col), bv = sortKey(b, saSort.col);
      var cmp = typeof av === "number" ? av - bv : String(av).localeCompare(String(bv));
      return saSort.asc ? cmp : -cmp;
    });
    tbody.innerHTML = files.map(function(f, i) {
      var cls = f.status === "OK" ? "row-ok" : f.status === "TIMEOUT" ? "row-timeout" : f.status === "SLURM" ? "row-slurm" : "row-error";
      var tdCls = f.status === "OK" ? "td-ok" : f.status === "TIMEOUT" ? "td-timeout" : f.status === "SLURM" ? "td-slurm" : "td-error";
      var cats = Object.entries(f.categories || {}).map(function(p) {
        return '<span style="color:' + catColor(p[0]) + ';">' + esc(p[0]) + '(' + p[1] + ')</span>';
      }).join(" ");
      return '<tr class="' + cls + '" data-idx="' + i + '" data-key="' + esc(f.key) + '">' +
        '<td class="' + tdCls + '">' + f.status + '</td>' +
        '<td class="path-col">' + esc(f.key) + '</td>' +
        '<td>' + (f.node_count != null ? f.node_count : '') + '</td>' +
        '<td>' + (f.NGDRLVL || '') + '</td>' +
        '<td>' + (f.aws || '') + '</td>' +
        '<td>' + esc(f.test_name || '') + '</td>' +
        '<td class="' + tdCls + '">' + f.error_count + '</td>' +
        '<td>' + cats + '</td></tr>';
    }).join("");
  }

  btnSpan.addEventListener("click", function(e) {
    var btn = e.target.closest("[data-filter]");
    if (!btn) return;
    saFilter = btn.getAttribute("data-filter");
    btnSpan.querySelectorAll(".sa-filter-btn").forEach(function(b) { b.classList.remove("active"); });
    btn.classList.add("active");
    renderTable();
  });

  searchBox.addEventListener("input", function() {
    saSearch = searchBox.value;
    renderTable();
  });

  document.querySelectorAll("#sa-table th").forEach(function(th, idx) {
    th.style.cursor = "pointer";
    th.addEventListener("click", function() {
      if (saSort.col === idx) saSort.asc = !saSort.asc;
      else { saSort.col = idx; saSort.asc = true; }
      renderTable();
    });
  });

  renderTable();

  /* modal */
  var modal = document.getElementById("sa-modal");
  var modalTitle = document.getElementById("sa-modal-title");
  var modalClose = document.getElementById("sa-modal-close");
  var modalTbody = document.querySelector("#sa-modal-table tbody");

  tbody.addEventListener("click", function(e) {
    var row = e.target.closest("tr[data-key]");
    if (!row) return;
    var key = row.getAttribute("data-key");
    var file = S.files.find(function(f) { return f.key === key; });
    if (!file) return;
    if (!file.errors || !file.errors.length) {
      modalTitle.textContent = key + " — no errors";
      modalTbody.innerHTML = '<tr><td colspan="4" style="color:#3fb950;text-align:center;padding:2rem;">Clean — no errors detected</td></tr>';
    } else {
      modalTitle.textContent = key + " — " + file.errors.length + " error(s)";
      modalTbody.innerHTML = file.errors.map(function(err) {
        return '<tr><td>' + err.line_num + '</td>' +
          '<td style="color:' + catColor(err.category) + ';">' + esc(err.category) + '</td>' +
          '<td>' + esc(err.pattern) + '</td>' +
          '<td class="path-col">' + esc(err.text) + '</td></tr>';
      }).join("");
    }
    modal.classList.add("active");
  });

  modal.addEventListener("click", function(e) {
    if (e.target === modal) modal.classList.remove("active");
  });
  modalClose.addEventListener("click", function() {
    modal.classList.remove("active");
  });
};
</script>
</body>
</html>

"""


def write_html_dashboard(
    df,
    output_path: Path,
    *,
    raw_sources=None,
    error_summary=None,
) -> None:
    """
    Write a self-contained HTML page with embedded data, filters, and Chart.js graphs.

    If ``raw_sources`` is a dict of ``{relative_path: file_text}``, the page includes a
    terminal-style viewer (toggle button) for those copies.
    If ``error_summary`` is a dict from :func:`analyze_raw_file_errors`, the Summary
    view displays file-level error diagnostics.
    """
    import pandas as pd

    if df.empty:
        raise ValueError("No rows to write to HTML dashboard")

    df = coerce_dashboard_numeric_columns(df)

    size_col = _resolve_message_size_column(df)
    if not size_col:
        raise ValueError(
            "No message-size column found (expected size_B or a column with 'size' in the name)"
        )

    y_metrics = _infer_chart_y_columns(df)
    if not y_metrics:
        raise ValueError("No numeric columns found for Y-axis metrics")

    x_axis_choices = _chart_x_axis_choices(df, size_col)
    if not x_axis_choices:
        raise ValueError("No columns available for chart X-axis")

    records = json.loads(df.to_json(orient="records", date_format="iso"))
    data_json = json.dumps(records, separators=(",", ":"))
    data_json = data_json.replace("</", "<\\/")

    y_json = json.dumps(y_metrics)
    y_json = y_json.replace("</", "<\\/")

    size_json = json.dumps(size_col)

    x_axis_json = json.dumps(x_axis_choices)
    x_axis_json = x_axis_json.replace("</", "<\\/")

    raw_map = raw_sources if raw_sources is not None else {}
    raw_json = json.dumps(raw_map, ensure_ascii=False)
    raw_json = raw_json.replace("</", "<\\/")

    err_map = error_summary if error_summary is not None else {}
    err_json = json.dumps(err_map, ensure_ascii=False, default=str)
    err_json = err_json.replace("</", "<\\/")

    html = HTML_DASHBOARD_TEMPLATE.replace("__DATA_JSON__", data_json)
    html = html.replace("__Y_METRICS_JSON__", y_json)
    html = html.replace("__SIZE_COLUMN__", size_json)
    html = html.replace("__X_AXIS_CHOICES_JSON__", x_axis_json)
    html = html.replace("__RAW_SOURCES_JSON__", raw_json)
    html = html.replace("__ERROR_SUMMARY_JSON__", err_json)

    output_path = Path(output_path)
    output_path.write_text(html, encoding="utf-8")


def normalize_excel_output_path(path: Path) -> Path:
    """If ``path`` does not end with ``.xlsx`` (case-insensitive), set suffix to ``.xlsx``."""
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        return path.with_suffix(".xlsx")
    return path


def write_excel_by_node_count(
    df,
    output_path: Path,
    node_count_column: str,
) -> None:
    """
    Write ``df`` to ``output_path`` as .xlsx with one worksheet per distinct
    ``node_count_column`` value.
    """
    import pandas as pd

    if node_count_column not in df.columns:
        raise ValueError(
            "Node count column {col!r} not found. Available: {avail}".format(
                col=node_count_column,
                avail=list(df.columns),
            )
        )
    try:
        import openpyxl  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Writing Excel requires openpyxl. Install with: pip install openpyxl"
        ) from exc

    output_path = Path(output_path)
    grouped = sorted(
        df.groupby(node_count_column, dropna=False),
        key=lambda item: _node_count_sort_key(item[0]),
    )
    used_sheet_names = set()
    with pd.ExcelWriter(str(output_path), engine="openpyxl") as writer:
        for node_val, group in grouped:
            sheet = _allocate_excel_sheet_name(node_val, used_sheet_names)
            group.to_excel(writer, sheet_name=sheet, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(recursive=True)
    parser.add_argument(
        "directory",
        nargs="?",
        default=".",
        type=Path,
        help="Directory to scan for data files (see --suffix; default: current directory)",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_false",
        dest="recursive",
        help="Only scan DIRECTORY itself, not subfolders (default: include all subfolders)",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        dest="recursive",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--add-source-column",
        action="store_true",
        help="Add a column on each row with the source file name (or relative path)",
    )
    parser.add_argument(
        "--source-column",
        default="source_file",
        help="Name of the source file column (with --add-source-column)",
    )
    parser.add_argument(
        "--encoding",
        default=None,
        help="Text encoding when reading tables (e.g. utf-8, latin-1)",
    )
    parser.add_argument(
        "-S",
        "--data-suffix",
        "--suffix",
        dest="data_suffix",
        default=DEFAULT_DATA_SUFFIX,
        metavar="SUFFIX",
        help=(
            "Only load files whose names end with this suffix (default: %(default)s). "
            "Include the leading dot, e.g. .csv, .txt, .dat."
        ),
    )
    parser.add_argument(
        "--ignore-single",
        action="store_true",
        help=(
            "Skip files whose path/name contains ``single-node`` (case-insensitive)"
        ),
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print loaded file names and row counts, then exit",
    )
    parser.add_argument(
        "--dry-run",
        "--dryrun",
        action="store_true",
        dest="dry_run",
        help=(
            "List files matching --suffix that would be loaded (no pandas). If combined with "
            "--html or --excel, print the list then load data and produce that output. "
            "With --list, print the list then load and show row counts."
        ),
    )
    parser.add_argument(
        "--excel",
        metavar="OUTPUT.xlsx",
        default=None,
        help=(
            "After loading, write an .xlsx file with one worksheet per distinct "
            "node count (requires openpyxl). ``.xlsx`` is added if the path has no "
            "such extension"
        ),
    )
    parser.add_argument(
        "--html",
        nargs="?",
        const="rccl_perf_data_lockhart.html",
        default="rccl_perf_data_lockhart.html",
        metavar="OUTPUT.html",
        help=(
            "Write a self-contained HTML report (default: on). "
            "With no path, writes rccl_perf_data_lockhart.html. "
            "``.html`` is added if the path has no such extension. Uses Chart.js from a CDN."
        ),
    )
    parser.add_argument(
        "--no-html",
        action="store_const",
        const=None,
        dest="html",
        help="Disable HTML output.",
    )
    parser.add_argument(
        "--node-count-column",
        default=None,
        metavar="NAME",
        help=(
            "Column used to split rows into Excel worksheets (default: auto-detect "
            "names like node_count, nodes, num_nodes)"
        ),
    )
    parser.add_argument(
        "--node-count-from-filename",
        action="store_true",
        help=(
            "Use each file name for metadata: node_count (.N-nodes. or single-node), "
            "aws (AWS-on / AWS-off), and NGDRLVL (token after NGDRLVL-). "
            "Ignores --node-count-column."
        ),
    )
    args = parser.parse_args()

    if args.dry_run:
        try:
            found = list(
                discover_data_files(
                    args.directory,
                    recursive=args.recursive,
                    ignore_single_node=args.ignore_single,
                    suffix=args.data_suffix,
                )
            )
        except NotADirectoryError as exc:
            print(exc, file=sys.stderr)
            raise SystemExit(1) from exc
        if not found:
            print(
                "No {suffix} files found in {path}".format(
                    suffix=args.data_suffix,
                    path=args.directory.resolve(),
                ),
                file=sys.stderr,
            )
            raise SystemExit(1)
        root = args.directory.resolve()
        print(
            "Dry run: {n} file(s) matching {suffix!r} under {root}:".format(
                n=len(found),
                suffix=args.data_suffix,
                root=root,
            )
        )
        for key, path in found:
            print(f"  {key}  ({path})")
        if not (args.html or args.excel or args.list):
            return
        print("", flush=True)

    data = load_data_files_from_directory(
        args.directory,
        recursive=args.recursive,
        ignore_single_node=args.ignore_single,
        suffix=args.data_suffix,
        add_source_column=args.add_source_column,
        source_column=args.source_column,
        encoding=args.encoding,
    )

    if not data:
        print(
            "No files matching {suffix!r} found in {path}".format(
                suffix=args.data_suffix,
                path=args.directory.resolve(),
            ),
            file=sys.stderr,
        )
        raise SystemExit(1)

    if args.list:
        for name, df in data.items():
            print(f"{name}\t{len(df)} rows\t{len(df.columns)} columns")

    if args.excel:
        if args.node_count_from_filename:
            merged = merged_frames_with_node_count_from_file_keys(data)
            node_col = "node_count"
        else:
            merged = merged_frames_from_loaded(data)
            node_col = args.node_count_column or infer_node_count_column(
                list(merged.columns)
            )
            if not node_col:
                merged = merged_frames_with_node_count_from_file_keys(data)
                node_col = "node_count"

        if node_col not in merged.columns or not merged[node_col].notna().any():
            print(
                "Could not determine node count. Use --node-count-column NAME, or "
                "--node-count-from-filename if counts are in file names "
                "(e.g. .8-nodes. or single-node).",
                file=sys.stderr,
            )
            print("Columns in merged data: {}".format(list(merged.columns)), file=sys.stderr)
            raise SystemExit(1)
        out = normalize_excel_output_path(args.excel)
        try:
            write_excel_by_node_count(merged, out, node_col)
        except (ImportError, ValueError) as exc:
            print(exc, file=sys.stderr)
            raise SystemExit(1) from exc
        print(
            "Wrote Excel {!r}: {} worksheet(s) by column {!r}".format(
                str(out.resolve()),
                merged[node_col].nunique(dropna=False),
                node_col,
            )
        )

    if args.html:
        merged = merged_frames_for_html_dashboard(data)
        out = normalize_html_output_path(args.html)
        raw_texts = read_raw_data_files(
            args.directory,
            recursive=args.recursive,
            ignore_single_node=args.ignore_single,
            suffix=args.data_suffix,
            encoding=args.encoding,
        )
        error_summary = analyze_raw_file_errors(raw_texts)
        try:
            write_html_dashboard(
                merged, out, raw_sources=raw_texts, error_summary=error_summary
            )
        except ValueError as exc:
            print(exc, file=sys.stderr)
            raise SystemExit(1) from exc
        print(
            "Wrote HTML dashboard {!r} ({} rows, {} raw source file(s) embedded)".format(
                str(out.resolve()),
                len(merged),
                len(raw_texts),
            )
        )

    if not args.list and not args.excel and not args.html and not args.dry_run:
        print(
            "Loaded {n} file(s) matching {suffix!r} from {path}:".format(
                n=len(data),
                suffix=args.data_suffix,
                path=args.directory.resolve(),
            )
        )
        for name, df in data.items():
            print(f"  {name!r}: {len(df)} rows × {len(df.columns)} columns")


if __name__ == "__main__":
    main()
