#!/usr/bin/env python3
"""Reproduce the 2026-12-01 owner-only three-root Rockfish inventory."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, "..", "scoped_personal_inventory_r1"))
sys.path.insert(0, BASE)
import scan_personal_roots as scanner  # noqa: E402

scanner.ROOTS = (
    ("data_yi", "/data/pclancy3/yi"),
    ("scratch4_yi", "/scratch4/pclancy3/yi"),
    ("scratch16_yi", "/scratch16/pclancy3/yi"),
)
scanner.EXCLUDED_PATHS = (
    "/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/"
    "scoped_personal_root_inventories/20261201_r2",
)

if __name__ == "__main__":
    scanner.main()
