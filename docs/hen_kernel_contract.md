# HEN Kernel Contract

The public HEN evaluator uses one physical TAC definition:

\[
\mathrm{TAC} =
\sum_{e:q_e>q_{\mathrm{tol}}}
\left(C_{\mathrm{unit}} + C_{A,e} A_e^{\beta}\right)
+ C_{\mathrm{HU}}\sum_e q_{\mathrm{HU},e}
+ C_{\mathrm{CU}}\sum_e q_{\mathrm{CU},e},
\]

where

\[
A_e = \frac{q_e}{U_e\,\mathrm{LMTD}_e}, \qquad
\mathrm{LMTD}_e =
\frac{\Delta T_{1,e}-\Delta T_{2,e}}
{\ln(\Delta T_{1,e}/\Delta T_{2,e})}.
\]

The implementation evaluates the equal-terminal-difference limit analytically.
The NLP expression uses a machine-scale smooth continuation at that removable
singularity, and every reported TAC is recomputed with the strict numerical
definition.

For a countercurrent exchanger, the terminal differences are always

\[
\Delta T_1=T_{h,\mathrm{in}}-T_{c,\mathrm{out}}, \qquad
\Delta T_2=T_{h,\mathrm{out}}-T_{c,\mathrm{in}}.
\]

For a hot-utility exchanger this gives
`THUIN - cold_out` and `THUOUT - cold_in`. For a cold-utility exchanger it
gives `hot_in - TCUOUT` and `hot_out - TCUIN`.

An encoded edge whose solved duty is numerically zero is not a physical
exchanger. The evaluator returns a canonical state with that edge inactive and
re-evaluates the filtered state. Fixed and area costs are charged only to
positive-duty physical exchangers.

`fast_serial` is permitted only after the structural screen confirms an
acyclic topology with no same-stage split. All other structures use the fixed
ISO or NISO mathematical model.

Failed evaluations expose one of three classes:

- `physical_infeasible`: a deterministic structure/temperature rejection, or
  an explicit global MINLP proof that the fixed model is infeasible;
- `numerical_failure`: timeout, unavailable solver, process error, local NLP
  infeasibility, failure to converge, or an inconsistent returned point;
- `noncanonical_state`: a solved edge has zero/effectively zero duty and must
  be removed before the filtered state is evaluated again.

Only successful and physically infeasible states may be cached. Numerical
failures remain eligible for finite retries with alternative initial points
and primal warm starts.
