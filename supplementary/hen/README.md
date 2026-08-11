# HENS Supplementary Code

The executable SI-G implementation is stored once, at
[`strategies/hen/si_g.py`](../../strategies/hen/si_g.py). This directory documents
the supplementary mapping and intentionally does not duplicate that source.

The score has one interface:

- active edge: larger means higher removal priority;
- inactive edge: larger means higher repair-add priority.

The four public repair families are implemented under
`lelmin/lns/hen/repairs`.
