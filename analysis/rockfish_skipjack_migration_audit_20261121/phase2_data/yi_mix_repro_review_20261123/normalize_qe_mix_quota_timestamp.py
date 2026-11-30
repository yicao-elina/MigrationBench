#!/usr/bin/env python3
"""Create a machine-parseable UTC-timestamped derivative while preserving raw quota output."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if len(sys.argv) != 4 or sys.argv[1] not in {"before", "after"}:
        raise SystemExit("usage: normalize_qe_mix_quota_timestamp.py before|after RAW_CAPTURE STATUS_JSON")
    label, raw_name, status_name = sys.argv[1:]
    raw = Path(raw_name).resolve(strict=True)
    status_path = Path(status_name).resolve(strict=True)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    raw_text = raw.read_text(encoding="utf-8")
    lines = raw_text.splitlines()
    if len(lines) < 2 or "mmlsquota:" not in raw_text:
        raise SystemExit("raw quota capture is incomplete")
    first = lines[0].strip()
    if first.startswith("capture_utc="):
        parsed = datetime.fromisoformat(first.split("=", 1)[1].replace("Z", "+00:00")).astimezone(timezone.utc)
    else:
        fields = first.split()
        if len(fields) != 6:
            raise SystemExit("unrecognized remote date header: " + first)
        zone_name = fields[4]
        if zone_name not in {"EST", "EDT"}:
            raise SystemExit("unexpected Rockfish timezone label: " + zone_name)
        try:
            local_naive = datetime.strptime(" ".join(fields[:4] + fields[5:]), "%a %b %d %H:%M:%S %Y")
        except ValueError as exc:
            raise SystemExit("unrecognized remote date header: " + first) from exc
        zone = ZoneInfo("America/New_York")
        expected_zone = "EDT" if local_naive.replace(tzinfo=zone).dst().total_seconds() else "EST"
        if expected_zone != zone_name:
            raise SystemExit("timezone label and date disagree: " + first)
        parsed = local_naive.replace(tzinfo=zone).astimezone(timezone.utc)
    client = datetime.fromisoformat(status["local_observed_utc"].replace("Z", "+00:00")).astimezone(timezone.utc)
    delta = abs((parsed - client).total_seconds())
    if delta > 10:
        raise SystemExit(f"remote quota time and local capture receipt differ by {delta:.1f} seconds")
    capture_utc = parsed.isoformat(timespec="seconds").replace("+00:00", "Z")
    normalized = raw.parent / (raw.stem + ".normalized.txt")
    normalized.write_text(capture_utc + "\n" + "\n".join(lines[1:]) + "\n", encoding="utf-8")
    norm_status = raw.parent / (raw.stem + ".normalized.status.json")
    evidence = {
        "label": label,
        "raw_path": str(raw),
        "raw_sha256": digest(raw),
        "raw_timestamp_line": first,
        "normalized_path": str(normalized),
        "normalized_sha256": digest(normalized),
        "captured_utc": capture_utc,
        "local_capture_receipt_utc": status["local_observed_utc"],
        "timestamp_difference_seconds": delta,
        "normalization_method": "Parsed the exact remote cluster-local date string in America/New_York, converted to UTC, and cross-checked against the local SSH capture timestamp. The original byte-for-byte stdout remains preserved separately.",
    }
    norm_status.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(evidence, sort_keys=True))


if __name__ == "__main__":
    main()
