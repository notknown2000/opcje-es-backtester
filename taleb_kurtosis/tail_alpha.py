"""Market-implied tail exponents for the bounded put kernel.

Diagnostics only: these exponents are read from same-chain option prices
(risk-neutral, conditional on the kernel), not estimated from realized returns.

* ``implied_alpha`` solves  H(K)/H(K1) = P(K)/P(K1)  for each deeper strike.
* ``local_alpha`` solves  P'(K1)/P(K1) = H'(K1)/(S0 H(K1))  at the anchor,
  using the market put slope (a digital-put price, Breeden-Litzenberger).
  It needs no extrapolation, so it is the exponent the near tail implies.

``alpha_implied - alpha_local > 0`` means the far strike is priced with a
thinner tail than the near tail implies, i.e. cheaper than a consistent
power-law extension. Both ratios are monotone in alpha, so the solutions are
unique inside the bracket; values outside it are returned as NaN, never clipped.
"""
from __future__ import annotations

import numpy as np

ALPHA_MIN, ALPHA_MAX = 1.01, 15.
_ITERATIONS = 90


def shape(k, alpha):
    """Vectorized put kernel H(k, alpha) = (1-k)^(1-alpha) - 1 - (alpha-1) k."""
    k, alpha = np.broadcast_arrays(np.asarray(k, float), np.asarray(alpha, float))
    result = np.expm1((1 - alpha) * np.log1p(-k)) - (alpha - 1) * k
    taylor = alpha * (alpha - 1) / 2 * k**2 * (1 + (alpha + 1) * k / 3 + (alpha + 1) * (alpha + 2) * k**2 / 12)
    return np.where(k < 1e-5, taylor, result)


def elasticity(k, alpha):
    """S0 * P'(K) / P(K) under the kernel; increasing in alpha."""
    k, alpha = np.broadcast_arrays(np.asarray(k, float), np.asarray(alpha, float))
    return (alpha - 1) * np.expm1(-alpha * np.log1p(-k)) / shape(k, alpha)


def _solve(fn, target, increasing):
    target = np.asarray(target, float)
    lo = np.full(target.shape, ALPHA_MIN)
    hi = np.full(target.shape, ALPHA_MAX)
    f_lo, f_hi = fn(lo), fn(hi)
    low_value, high_value = (f_lo, f_hi) if increasing else (f_hi, f_lo)
    ok = np.isfinite(target) & (target >= low_value) & (target <= high_value)
    for _ in range(_ITERATIONS):
        mid = (lo + hi) / 2
        value = fn(mid)
        go_right = value < target if increasing else value > target
        lo = np.where(go_right, mid, lo)
        hi = np.where(go_right, hi, mid)
    return np.where(ok, (lo + hi) / 2, np.nan)


def implied_alpha(strikes, reference, anchor_strike, anchor_price, prices):
    """Exponent at which the kernel reproduces each price relative to the anchor."""
    strikes = np.asarray(strikes, float)
    prices = np.asarray(prices, float)
    if not (np.isfinite(reference) and reference > 0 and 0 < anchor_strike < reference
            and np.isfinite(anchor_price) and anchor_price > 0):
        return np.full(strikes.shape, np.nan)
    valid = np.isfinite(strikes) & np.isfinite(prices) & (prices > 0) & (strikes > 0) & (strikes < anchor_strike)
    k = np.where(valid, strikes / reference, .5 * anchor_strike / reference)
    k1 = anchor_strike / reference
    ratio = np.where(valid, prices / anchor_price, np.nan)
    solved = _solve(lambda a: shape(k, a) / shape(k1, a), ratio, increasing=False)
    return np.where(valid, solved, np.nan)


def local_alpha(reference, strike, price, slope):
    """Exponent matching the market elasticity S0 * P'(K1) / P(K1) at the anchor."""
    if not (np.isfinite([reference, strike, price, slope]).all() and reference > 0
            and 0 < strike < reference and price > 0 and slope > 0):
        return np.nan
    k = strike / reference
    return float(_solve(lambda a: elasticity(k, a), np.asarray(slope * reference / price), increasing=True))


def anchor_market_slope(strikes, prices, anchor_index):
    """Central secant through the nearest valid neighbours of the anchor."""
    strikes = np.asarray(strikes, float)
    prices = np.asarray(prices, float)
    if anchor_index <= 0 or anchor_index >= len(strikes) - 1:
        return np.nan
    run = strikes[anchor_index + 1] - strikes[anchor_index - 1]
    if not run > 0:
        return np.nan
    return float((prices[anchor_index + 1] - prices[anchor_index - 1]) / run)
