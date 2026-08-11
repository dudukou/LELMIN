# Paper-To-Code Map

| Paper component | Public implementation |
| --- | --- |
| Problem profile | `lelmin/profiles.py` |
| Iterative information | `lelmin/iterative.py` |
| Reflection strategy | `lelmin/strategy.py` |
| Analyzer/Coder prompts | `lelmin/prompts.py` |
| Evolution loop | `lelmin/evolution.py`, `lelmin/evolution_runner.py` |
| Generic AOS and acceptance | `lelmin/lns/common.py` |
| Generic MINLP LNS | `lelmin/lns/minlp.py` |
| HENS public API | `lelmin/lns/hen/__init__.py` |
| Physical features and structure | `lelmin/lns/hen/physics.py` |
| HENS strategy integration | `lelmin/lns/hen/strategy.py` |
| Initial solution | `lelmin/lns/hen/initial.py` |
| Lower-level evaluation/cache | `lelmin/lns/hen/evaluation.py` |
| LNS controller | `lelmin/lns/hen/search.py` |
| Conditional reroute | `lelmin/lns/hen/repairs/conditional.py` |
| Split/merge repair | `lelmin/lns/hen/repairs/split_merge.py` |
| Coupled reroute | `lelmin/lns/hen/repairs/coupled.py` |
| Joint topology-stage repair | `lelmin/lns/hen/repairs/topology_stage.py` |
| Optional BARON backend for topology-stage repair | `lelmin/lns/hen/repairs/baron.py` |
| Fixed-duty stage-polish lane | `lelmin/lns/hen/repairs/_topology_stage_polish.py` |
| Candidate portfolio/evaluator | `lelmin/lns/hen/repairs/portfolio.py` |
| HENS instances | `lelmin/problems/hen/instances.py` |
| Strict TAC kernel | `lelmin/problems/hen/thermodynamics.py`, `standalone_solve.py` |
| HENS BKS | `benchmarks/hen/bks/*.json` |
| SI-G score | `strategies/hen/si_g.py` |

The public HENS iteration is:

1. Solve the current topology and construct physical edge quantities.
2. Call the unified SI-G score for active and inactive edges.
3. Use AOS to select destroy size and repair family.
4. Construct bounded remove/add/stage candidates.
5. Evaluate candidates with the unified fixed-topology kernel.
6. Apply acceptance, archive, cache, and AOS updates.

The public release currently targets method and code disclosure. It does not
include a Table 1 reproduction bundle or the original paper experiment seeds.
