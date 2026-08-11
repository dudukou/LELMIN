# Repository Responsibilities

The public repository separates four responsibilities.

## Algorithms

`lelmin/lns` contains search code. `common.py` and `minlp.py` are generic.
`hen/` contains the HENS-specific destroy, repair, scoring integration, and
search controller.

## Problem Models

`lelmin/problems/hen` contains HEN instance definitions, thermodynamics, TAC
evaluation, and solver kernels. It does not contain BKS or score strategies.

## Benchmark Data

`benchmarks` contains model files, split manifests, initial states, and BKS.
Every BKS is stored under its corresponding problem directory. HENS BKS files
also contain the physical quantities required for independent checking.

## Strategies And Interfaces

`strategies/hen/si_g.py` is the only SI-G implementation. `scripts` contains
maintained command-line entry points, `docs` maps the paper to code, and
`tests` protects the public contracts.
