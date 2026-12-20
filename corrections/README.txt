Code and measured outputs for "From Double Root to Square Root: The Finite-Width Edge
of Chaos in MLPs and Non-Bipartite Uniform-Input Regular Graphs" (ICLR 2027).

Environment: Python 3.9+, see requirements.txt. All measurements are float64. Most rows are
CPU; rows tagged "platform": "cuda" were measured with the float64 CUDA estimator on a GPU
server and are never pooled with CPU rows. Every command in REPRODUCTION.md runs
from the top directory of the repository. Measurement runners
(--full) are long; the analyses and figure scripts read the outputs shipped here
(e1_out, e2_out, e8_out, e11_merge, r1_out, theory_out, w4_out, iclr_out, sweeps/data).
Pre-registrations are in experiments/PREREG_*.md and theory/PREREG_confirm_checks.md.
PREREG_INDEX.md lists each one with its digest, its amendments, its result files, and
what the version history can and cannot show about when it was written.
