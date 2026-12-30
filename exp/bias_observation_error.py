"""Observation-only error scale for the decoupled residual-bias filter."""


def bias_observation_error_std(observation, train_std, relative_std):
    """Return normalized observation-error std, without prior-ensemble input.

    The 0.45 factor preserves the old dominant branch's calibration. Since
    the normalized base is at least 0.05, the effective minimum is 0.0225.
    """
    train_std = max(float(train_std), 1e-6)
    base_original = max(abs(float(observation)) * float(relative_std), 0.05 * train_std)
    return 0.45 * (base_original / train_std)
