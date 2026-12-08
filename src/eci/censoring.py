"""
Shared parts of the censored Beta likelihood: the default bounds, the
constants, and the log tail probability for PyTensor (the fit) and NumPy
(the evaluation).
"""

import numpy as np
import pytensor.tensor as pt
from scipy import special

# Default censoring bounds (lower, upper).
DEFAULT_CENSOR = (0.05, 0.95)

# Keeps the Beta parameters away from 0 when the curve saturates.
MU_EPS = 1e-6

# log(betainc) underflows to -inf, with NaN gradients, near -700. Below this
# log probability the tails use the asymptotic form instead.
TAIL_SWITCH = -300.0
# The asymptotic form is only used when its series ratio is below this, which
# keeps its error under log(10) nats.
MAX_TAIL_RATIO = 0.9


def validate_censor(censor: "tuple[float, float] | None") -> None:
    if censor is None:
        return
    lower, upper = censor
    if not 0.0 < lower < upper < 1.0:
        raise ValueError(f"censor bounds must satisfy 0 < lower < upper < 1, got {censor}")


def log_beta_lower_tail(x: float, a, b):
    """log P(Y <= x) for Y ~ Beta(a, b), elementwise. Stays finite far into
    the tail.

    PyMC's log CDF is log(betainc), which underflows to -inf near -700 with
    a NaN gradient, and NUTS cannot recover from that. Below TAIL_SWITCH this
    uses the series
    I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) * 2F1(a + b, 1; a + 1; x),
    with the 2F1 factor approximated by a geometric sum of ratio
    r = x (a + b) / (a + 1). The error is at most log(10) nats for r below
    MAX_TAIL_RATIO. The unused branch is given a = b = 1 so its NaN gradient
    does not pass through the switch.
    """
    log_beta = pt.gammaln(a) + pt.gammaln(b) - pt.gammaln(a + b)
    ratio = x * (a + b) / (a + 1.0)
    asymptotic = (
        a * np.log(x) + b * np.log1p(-x) - pt.log(a) - log_beta
        - pt.log1p(-pt.minimum(ratio, MAX_TAIL_RATIO))
    )
    # The series needs ratio < 1. A large b with a small a can give a very
    # negative leading term when the probability is near 1; the direct form
    # handles that case.
    far = (asymptotic < TAIL_SWITCH) & (ratio < MAX_TAIL_RATIO)
    direct = pt.log(pt.betainc(pt.switch(far, 1.0, a), pt.switch(far, 1.0, b), x))
    return pt.switch(far, asymptotic, direct)


def log_beta_cdf(x: float, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The NumPy twin of :func:`log_beta_lower_tail`."""
    with np.errstate(divide="ignore"):
        direct = np.log(special.betainc(a, b, x))
    ratio = x * (a + b) / (a + 1.0)
    asymptotic = (
        a * np.log(x) + b * np.log1p(-x) - np.log(a) - special.betaln(a, b)
        - np.log1p(-np.minimum(ratio, MAX_TAIL_RATIO))
    )
    far = (asymptotic < TAIL_SWITCH) & (ratio < MAX_TAIL_RATIO)
    return np.where(far, asymptotic, direct)
