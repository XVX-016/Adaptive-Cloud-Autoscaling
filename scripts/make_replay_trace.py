"""Convert raw NASA HTTP access logs or wide per-minute CSVs into replay traces."""

from __future__ import annotations

import argparse
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

_CLF_TS_RE = re.compile(r"\[(\d{2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2}(?:\s+[+-]\d{4})?)\]")


def _parse_clf_timestamp(raw_ts: str) -> datetime | None:
    """Parse a Common Log Format timestamp into a UTC datetime floored to the minute."""
    for fmt in ("%d/%b/%Y:%H:%M:%S %z", "%d/%b/%Y:%H:%M:%S"):
        try:
            dt = datetime.strptime(raw_ts.strip(), fmt)
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc)
            else:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.replace(second=0, microsecond=0)
        except ValueError:
            continue
    return None


def parse_nasa_trace(input_path: Path, max_rows: int) -> pd.DataFrame:
    """Parse NASA HTTP access logs (CLF) into per-minute request counts."""
    counts: dict[datetime, int] = {}
    with input_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            match = _CLF_TS_RE.search(line)
            if not match:
                continue
            dt = _parse_clf_timestamp(match.group(1))
            if dt is None:
                continue
            counts[dt] = counts.get(dt, 0) + 1

    if not counts:
        return pd.DataFrame(columns=["timestamp", "requests"])

    sorted_items = sorted(counts.items(), key=lambda x: x[0])[:max_rows]
    rows = [
        {"timestamp": dt.strftime("%Y-%m-%dT%H:%M:%SZ"), "requests": count}
        for dt, count in sorted_items
    ]
    return pd.DataFrame(rows, columns=["timestamp", "requests"])


def parse_wide_trace(input_path: Path, max_rows: int) -> pd.DataFrame:
    """Parse a wide CSV (one row per app/function, numeric columns per minute)."""
    df = pd.read_csv(input_path)
    minute_cols = [c for c in df.columns if str(c).strip().isdigit()]
    if not minute_cols:
        raise ValueError("No numeric-named minute columns found in wide CSV.")

    minute_cols.sort(key=lambda c: int(str(c).strip()))
    minute_cols = minute_cols[:max_rows]

    totals = df[minute_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=0)
    base_time = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    for idx, col in enumerate(minute_cols):
        ts = base_time + timedelta(minutes=idx)
        rows.append(
            {
                "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "requests": int(round(float(totals[col]))),
            }
        )
    return pd.DataFrame(rows, columns=["timestamp", "requests"])


def build_trace(
    input_path: Path,
    fmt: str,
    name: str | None = None,
    max_rows: int = 1440,
    output_dir: Path = Path("frontend/public/traces"),
) -> Path:
    """Build a replay trace CSV and print summary statistics."""
    if fmt == "nasa":
        out_df = parse_nasa_trace(input_path, max_rows=max_rows)
    elif fmt == "wide":
        out_df = parse_wide_trace(input_path, max_rows=max_rows)
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    trace_name = name or input_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{trace_name}.csv"
    out_df.to_csv(output_path, index=False)

    n_rows = len(out_df)
    if n_rows > 0:
        req_min = int(out_df["requests"].min())
        req_mean = float(out_df["requests"].mean())
        req_max = int(out_df["requests"].max())
    else:
        req_min = req_max = 0
        req_mean = 0.0

    print(
        f"source={input_path.name} rows={n_rows} "
        f"min={req_min} mean={req_mean:.2f} max={req_max} output={output_path}"
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert raw NASA CLF or wide per-minute CSVs into replay traces."
    )
    parser.add_argument("input_path", type=Path, help="Path to raw trace file")
    parser.add_argument(
        "--format",
        required=True,
        choices=["nasa", "wide"],
        help="Input trace format",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Output trace name (default: input file stem)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=1440,
        help="Maximum number of minute rows to output (default: 1440)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("frontend/public/traces"),
        help="Output directory (default: frontend/public/traces)",
    )
    args = parser.parse_args()
    build_trace(
        input_path=args.input_path,
        fmt=args.format,
        name=args.name,
        max_rows=args.max_rows,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
