# Paper Architecture

The paper should separate the general LELMIN method from its HENS
instantiation.

## Section 2: LELMIN

1. MINLP and LNS formulation.
2. Problem-profile construction.
3. Executable `compute_neighbor_score` interface.
4. Iterative search information.
5. Analyzer/Coder evolution.
6. Population management and fitness.
7. AOS, acceptance, cache, and archive.

This section should not contain HENS-specific q, area, LMTD, utility, coverage,
or stage definitions.

## Section 3: HENS Instantiation

1. Stage-wise superstructure and state representation.
2. Physical edge-feature interface.
3. Unified active/inactive SI-G scoring.
4. Score-guided destroy.
5. Four repair families:
   conditional reroute, split/merge, coupled reroute, and joint topology-stage
   repair.
6. Candidate evaluation and AOS selection.
7. Strict-LMTD lower-level kernel and physical verification.

## Supplementary Information

| SI section | Content |
| --- | --- |
| SI-A | Repository and artifact map |
| SI-B | Nomenclature |
| SI-C | Problem profile |
| SI-D | Analyzer and Coder prompts |
| SI-E | Iteration metrics, AOS, and acceptance |
| SI-F | LELMIN/HENS-LNS pseudocode |
| SI-G | Exact `strategies/hen/si_g.py` code |
| SI-H | Physical features and four repair families |
| SI-I | Kernel equations and physical checks |

The release stores SI-G once and links to it from the supplementary map.
Previous SI-G variants and experiment seed records are outside the public
repository.
