# QE mixing reproduction and cleanup evidence

This dated evidence package records the user's QE mixing-restart reproducibility review and the associated targeted cleanup receipts. Experiment input/output paths represented here are under `/data/pclancy3/yi`; the review covers only that user-owned research subtree. No other user's directory tree was inventoried.

External pseudopotential/software paths appear only as named run dependencies in the historical evidence. Their directories and contents were not scanned as part of this package. The captured scheduler receipt contains a scalar queue count and output hash, not job rows or other users' paths. Historical quota output includes a `pclancy3` group aggregate, not an individual post-cleanup quota reading; it is not evidence of bytes reclaimed.

The four generated `__pycache__/*.pyc` files from the source checkout were omitted. The 65 substantive files were copied byte-for-byte and verified against their source SHA-256 values. `SOURCE_SCOPE_MANIFEST.json` records source commit, file paths, byte sizes, and hashes.

This package documents reproducibility and cleanup evidence. It does not upgrade any provisional QE/NEB result to scientific acceptance. Consult `MIX_REPRODUCIBILITY_REVIEW.md`, `REMAINING_QE_MIX_TRIAGE_20261123.md`, and the run manifests for the exact status boundaries.
