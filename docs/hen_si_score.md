# HENS SI-G Score

The canonical strategy is `strategies/hen/si_g.py`. It is the only executable
copy in the public repository; supplementary documentation links to it.

## Interpretation

- Active edge: a larger score means higher destroy priority.
- Inactive edge: a larger score means higher repair-add priority.

The score consumes the current HENS physical context through
`physical_feature["edge_quantities"]`. Its rule groups cover:

1. Nominal and solved heat duty.
2. Area, area per heat, and LMTD margin.
3. Stream residual heat and conditional reroute fit.
4. Temperature overlap, thermal capacity, and stage conflict.
5. Stream coverage and missing-coverage guards.
6. Utility replacement and network utility pressure.
7. Released hot/cold duty and affinity to the destroy set.

Active and inactive edges are normalized separately. The evolved function also
uses shallow stagnation, restart, access-frequency, and random-diversification
terms supplied through the public interface.

The runtime calls this one function for both destroy and repair ranking. The
complete remove/add/stage candidate is still evaluated by the HENS repair
portfolio and fixed-topology kernel.
