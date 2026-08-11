# Generic MINLP Benchmarks

The bundled Waterno2 and Autocorr Bernasconi models are Pyomo translations of
the corresponding MINLPLib instances. They are loaded by
`scripts/run_minlp.py` and solved with the generic fixed-discrete-variable LNS
in `lelmin/lns/minlp.py`.

Directory contract:

- `manifest.json`: public train/test split and model filenames.
- `models/*.py`: one canonical Pyomo model per instance.
- `bks.json`: best-known discrete states and objective values.

No model cache, pickle, experiment seed list, run trace, or solver output is
part of this benchmark bundle.
