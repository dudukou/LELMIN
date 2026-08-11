# Release Test Checklist

Run these checks from a clean public tree.

## Required

```bash
python -m pip install -e .
python -m unittest discover -s tests -q
python scripts/import_guard.py
python scripts/inspect_bks.py --problem hen
python scripts/inspect_bks.py --problem waterno2
python scripts/inspect_bks.py --problem autocorr_bern
python scripts/verify_hen_solver.py
python scripts/run_hen.py --cases example1 --nt 20 --code strategies/hen/si_g.py
python scripts/run_evolution.py --cases example1 --nt 20 --generations 0 \
  --seed-code strategies/hen/si_g.py --output-dir results/evolution_smoke
python scripts/run_minlp.py --problem waterno2 --split test \
  --cases waterno2_12 --iterations 1 --initial-trials 0
```

## Hygiene

- No previous SI-G variants, teacher code, historical state loaders, or fitted
  score artifacts.
- No paper experiment seed lists, seed-bearing manifests, worker paths, API
  keys, logs, checkpoints, or raw traces.
- No `__pycache__`, `.pytest_cache`, `build`, `dist`, or `*.egg-info`.
- Exactly one SI-G source exists, at `strategies/hen/si_g.py`.
- Waterno2 and Autocorr manifests reference an included model for every case.
- Every published HENS BKS is zero-duty canonical and physically verifiable.
- Strict LMTD is the only TAC definition in the packaged HENS source.

Build and inspect the public tree:

```bash
python scripts/build_public_release.py --output ../LELMIN-public
python -m build
```
