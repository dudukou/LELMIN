"""Give all discrete variables the same priority. Customize the weights here."""


def compute_neighbor_score(model, discrete_names, base=1.0):
    """Return one finite nonnegative score per discrete variable, in the input order."""
    return [float(base) for name in discrete_names]
