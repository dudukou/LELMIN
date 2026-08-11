# HEN Benchmark Data

The HEN problem equations and strict-LMTD solver kernels live under
`lelmin/problems/hen`. This directory contains benchmark artifacts only:

- `manifest.json` lists the ten public instances and available BKS records.
- `initial_states.json` contains solver-ready starting topologies.
- `bks/*.json` contains physically verified best-known solutions.

Each HEN BKS includes the discrete stage state, strict-LMTD TAC, exchanger heat
duty, area, LMTD, terminal temperature differences, exchanger endpoint
temperatures, stream temperatures, utility duties, and physical residuals.
Zero-duty exchangers are normalized to inactive.

Only Example 7--10 currently have physically complete BKS records. Example 6
is omitted because the available lower-cost state does not yet have a matching
strict-kernel physical snapshot.
