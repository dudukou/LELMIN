# LELMIN

LELMIN is an LLM-enhanced Large Neighborhood Search framework for MINLP. This
repository contains the general evolution framework and its Heat Exchanger
Network Synthesis (HENS) instantiation.

## Repository Layout

- `lelmin/`: LELMIN profiling, prompts, iteration feedback, and evolution.
- `lelmin/lns/`: search algorithms. `common.py` and `minlp.py` are generic;
  `hen/` is the HENS-specific LNS implementation.
- `lelmin/problems/hen/`: HEN instance definitions, thermodynamics, TAC model,
  and fixed-topology solver kernels. This is problem code, not LNS policy.
- `benchmarks/`: benchmark manifests, initial states, model files, and BKS.
- `strategies/hen/si_g.py`: the single canonical HENS scoring strategy.
- `scripts/`: maintained command-line entry points and release builder.
- `docs/`: method contracts and paper-to-code maps.
- `tests/`: public regression tests for LNS, HENS physics, repairs, and BKS.

Research traces, previous score variants, worker launchers, and local solver
outputs are not included in the public release.

## HENS Search

The HENS state stores one integer per candidate match. Zero means inactive;
a positive value selects a stage. At every LNS iteration:

1. The current fixed topology is solved and converted into per-edge physical
   quantities.
2. `compute_neighbor_score` ranks active edges for destroy and inactive edges
   for repair.
3. AOS selects a destroy size and one of four repair families:
   `conditional_reroute`, `split_merge`, `coupled_reroute`, or
   `topology_stage`.
4. A bounded candidate pool is solved by the unified fixed-topology kernel.
5. Simulated-annealing acceptance, cache, and archive state are updated.

The lower-level kernel uses strict LMTD. `fast_serial` is restricted to
confirmed serial acyclic topologies; other structures use the ISO or guarded
NISO mathematical model. Numerical failures remain retryable and are not
treated as physical infeasibility.

`topology_stage_baron` is an optional solver-backed variant of the fourth
family. It fixes discrete decisions outside the score-selected affected
subnetwork, jointly reoptimizes local match/stage decisions and continuous
physics with GAMS/BARON, and submits only independently verified candidates to
the normal pool. BARON is proprietary and is therefore disabled by default:

```bash
LELMIN_HEN_REPAIRS=conditional_reroute,split_merge,coupled_reroute,topology_stage,topology_stage_baron \
LELMIN_HEN_GAMS_ROOT=/path/to/gams \
LELMIN_HEN_BARON_TIME_LIMIT=20 \
python scripts/run_hen.py --cases example6 --code strategies/hen/si_g.py
```

## SI-G Interface

The canonical strategy is [strategies/hen/si_g.py](strategies/hen/si_g.py).
Generated and handwritten strategies use:

```python
def compute_neighbor_score(
    data, state, matches, base=1.0,
    qs=None,
    exploration_history=None, restart_counter=None,
    physical_feature=None, **kwargs
):
    ...
```

For active edges, larger values indicate higher removal priority. For inactive
edges, larger values indicate higher add priority. `physical_feature` contains
the named HENS quantities and current destroy context.

## Installation

```bash
python -m pip install -e .
```

Pyomo is installed as a Python dependency. IPOPT and SCIP executables must be
installed separately.

## Running HENS

```bash
python scripts/run_hen.py \
  --cases example6 example7 example8 example9 example10 \
  --nt 1000 \
  --code strategies/hen/si_g.py
```

The release does not embed paper experiment seed values. When `--seeds` is
omitted, a seed is generated at runtime. Users may pass their own values when
controlled repetition is required.

Useful initial-state modes include:

- `constructive`
- `fixed_feasible`
- `fixed_bad`
- `utility_only`
- `legacy_if_feasible`

`--initial-state-path` also accepts a complete physical snapshot containing
`state` and `q` (optionally exchanger and stream-temperature details). The
snapshot bypasses an unnecessary cold-start solve only after the independent
strict verifier recomputes feasibility and TAC and confirms that zero-duty
normalization does not change the encoded state.

## Running Generic MINLP

Waterno2 and Autocorr each include their Pyomo models and public train/test
split. Both use the same fixed-discrete-variable LNS:

```bash
python scripts/run_minlp.py \
  --problem waterno2 \
  --split test \
  --iterations 1000
```

The generic score interface is
`compute_neighbor_score(model, discrete_names, base=1.0, **kwargs)`.
An optional score file can be supplied with `--score-code`. Random and greedy
repair reconstruct the selected discrete variables, while all continuous
variables are reoptimized by the configured NLP solver.

## Evolving A Score

Set the OpenAI-compatible LLM environment variables:

```bash
LELMIN_LLM_ENDPOINT=https://...
LELMIN_LLM_API_KEY=...
LELMIN_LLM_MODEL=...
```

Then run:

```bash
python scripts/run_evolution.py \
  --cases example1 example2 \
  --nt 1000 \
  --pop-size 4 \
  --generations 5 \
  --offspring-per-generation 4 \
  --seed-code strategies/hen/si_g.py \
  --output-dir results/evolution
```

Evolutionary selection uses the manuscript Eq. (11): the mean relative
objective improvement over initial solutions and training instances.

No API keys are stored in source code.

## Verification

```bash
python -m unittest discover -s tests -q
python scripts/import_guard.py
python scripts/verify_hen_solver.py
```

The strict TAC and kernel contract is documented in
`docs/hen_kernel_contract.md`.

## BKS Data

All best-known solutions are stored under `benchmarks`, never under the
runtime package:

- `benchmarks/hen/bks/*.json`: physically complete HENS records.
- `benchmarks/minlp/waterno2/bks.json`: available Waterno2 records.
- `benchmarks/minlp/autocorr_bern/bks.json`: available Autocorr records.

The HENS BKS files include strict-LMTD TAC, state, exchanger duty, area, LMTD,
terminal differences, endpoint and stream temperatures, utility duties, and
physical residuals. Run `python scripts/inspect_bks.py --problem hen` to list
them.

## Building The Public Repository

The working directory may contain ignored research artifacts. Build the
allowlisted public tree outside it:

```bash
python scripts/build_public_release.py --output ../LELMIN-public
```

Only runtime source, tests, documentation, allowlisted benchmark models, and
the single canonical SI-G score are copied.
