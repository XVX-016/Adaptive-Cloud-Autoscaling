"""Unit tests for scripts/make_replay_trace.py."""

from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from make_replay_trace import build_trace  # noqa: E402


NASA_SAMPLE = """199.72.81.55 - - [01/Jul/1995:00:00:01 -0400] "GET /a HTTP/1.0" 200 100
199.72.81.55 - - [01/Jul/1995:00:00:15 -0400] "GET /b HTTP/1.0" 200 200
199.72.81.55 - - [01/Jul/1995:00:00:45 -0400] "GET /c HTTP/1.0" 200 300
malformed line without timestamp
199.72.81.55 - - [01/Jul/1995:00:01:05 -0400] "GET /d HTTP/1.0" 200 400
199.72.81.55 - - [01/Jul/1995:00:01:25 -0400] "GET /e HTTP/1.0" 200 500
199.72.81.55 - - [99/Bad/1995:00:01:30 -0400] "GET /bad HTTP/1.0" 404 0
199.72.81.55 - - [01/Jul/1995:00:02:10 -0400] "GET /f HTTP/1.0" 200 600
199.72.81.55 - - [01/Jul/1995:00:02:20 -0400] "GET /g HTTP/1.0" 200 700
199.72.81.55 - - [01/Jul/1995:00:02:30 -0400] "GET /h HTTP/1.0" 200 800
"""

WIDE_SAMPLE = """HashOwner,HashApp,1,2,3,4,5
owner1,app1,10,20,30,40,50
owner1,app2,5,5,5,5,5
owner2,app3,0,10,0,10,0
owner2,app4,1,2,3,4,5
owner3,app5,4,3,2,1,0
owner3,app6,10,0,10,0,10
owner4,app7,2,2,2,2,2
owner4,app8,3,3,3,3,3
owner5,app9,5,5,5,5,5
"""


def test_nasa_format(tmp_path: Path) -> None:
    raw = tmp_path / "nasa_sample.log"
    raw.write_text(NASA_SAMPLE, encoding="utf-8")

    out = build_trace(raw, fmt="nasa", name="nasa_out", max_rows=10, output_dir=tmp_path)
    df = pd.read_csv(out)
    assert list(df.columns) == ["timestamp", "requests"]
    assert df["requests"].tolist() == [3, 2, 3]


def test_wide_format(tmp_path: Path) -> None:
    raw = tmp_path / "wide_sample.csv"
    raw.write_text(WIDE_SAMPLE, encoding="utf-8")

    out = build_trace(raw, fmt="wide", name="wide_out", max_rows=4, output_dir=tmp_path)
    df = pd.read_csv(out)
    assert list(df.columns) == ["timestamp", "requests"]
    assert len(df) == 4
    assert df["requests"].tolist() == [40, 50, 60, 70]
