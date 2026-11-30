"""accept_audit — pre-registered re-analysis pipeline (PROTOCOL.md v1.0).

The package re-uses the released preprocessing, classifier, training loop and Newton–Puiseux
code of this repository unchanged, and adds: label-free record-wise splits in which every record
is a test record exactly once, deterministic per-anchor seeding, the corrected (unshifted)
NP-onset score next to the released (shifted) one, geometric / Hessian / atypicality baselines,
record-cluster bootstrap inference and the scripts that write the manuscript's tables and figures.
"""

__version__ = "1.0.0"
