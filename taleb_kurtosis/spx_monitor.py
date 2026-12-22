"""Read-only SPX delayed feed and same-chain Taleb relative valuation."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from taleb_kurtosis.power_law import PricingConfig, anchor_slope, prepare_chain, price_vector, relative_put_price
from taleb_kurtosis.spx_feed import FeedError, Snapshot, fetch_snapshot, freshness, parse_snapshot
from taleb_kurtosis.tail_alpha import anchor_market_slope, implied_alpha, local_alpha

REFRESH_SECONDS = 300
MODEL_VERSION = "bounded-put-v3-alpha-diagnostics"
COMPARISON_ALPHAS = (2., 2.5, 2.75, 3., 3.5)
COMPARISON_ANCHORS = (2.5, 3., 3.5, 4.)
SENSITIVITY_ALPHAS = (2.5, 3., 3.5)
# SPX minimum price increment is 0.05 below 3.00: a 0.05 bid or a 0.05/0.10 ask
# is the price floor, so such quotes say little about the model value.
TICK_FLOOR_BID, TICK_FLOOR_ASK = .05, .10
DEFAULT_ANCHOR_SPREAD = .15
BELOW, ABOVE, AT = "Poniżej modelu", "Powyżej modelu", "Przy modelu"


def log_ratio(model, price):
    """Symmetric edge: log(model / price); NaN when either side is not positive."""
    model = np.asarray(model, float)
    price = np.asarray(price, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((model > 0) & (price > 0), np.log(model / price), np.nan)


def tick_floor(bid, ask):
    bid = np.asarray(bid, float)
    ask = np.asarray(ask, float)
    return (bid <= TICK_FLOOR_BID + 1e-9) | (ask <= TICK_FLOOR_ASK + 1e-9)


def evaluate_snapshot(snapshot, dte_min=165, dte_max=195, alpha=3., fee=1.,
                      max_spread=.5, basis="mid", anchor_sigma=3., max_anchor_spread=DEFAULT_ANCHOR_SPREAD,
                      exclude_tick_floor=True, min_open_interest=0.):
    if basis not in {"mid", "bid_ask"}:
        raise ValueError("Unknown price basis")
    if not 1 <= dte_min <= dte_max <= 1095:
        raise ValueError("Invalid DTE range")
    if not (np.isfinite(max_anchor_spread) and 0 < max_anchor_spread <= 2) or not min_open_interest >= 0:
        raise ValueError("Invalid anchor spread or open-interest limit")
    cfg = PricingConfig(alpha=alpha, anchor_sigma=anchor_sigma, min_edge=0., fee=fee, max_relative_spread=max_spread)
    fees = 2 * fee / cfg.multiplier
    when = snapshot.underlying_at.tz_convert("America/New_York").tz_localize(None).normalize()
    source = snapshot.puts.assign(dte=(snapshot.puts.expiry - when).dt.days)
    source = source[source.dte.between(dte_min, dte_max)]
    ranked, audits, smiles = [], [], []
    for (series, expiry), chain in source.groupby(["series", "expiry"], sort=True):
        dte = int(chain.dte.iloc[0])
        # Yahoo returns each expiry with its own observation of the index.
        spot = float(chain.reference.iloc[0]) if "reference" in chain else snapshot.spot
        observed = chain.underlying_at.iloc[0] if "underlying_at" in chain else snapshot.underlying_at
        provenance = dict(source=snapshot.source, source_url=snapshot.source_url, delta_method=snapshot.delta_method,
                          source_generated_at=snapshot.generated_at, underlying_at=observed, fetched_at=snapshot.fetched_at)
        q, reason = prepare_chain(chain, spot, dte, cfg)
        audit = dict(series=series, expiry=expiry, dte=dte, raw_quotes=len(chain), eligible_quotes=0,
                     ranked_quotes=0, reason=reason, atm_iv=np.nan, anchor_strike=np.nan,
                     anchor_sigma=np.nan, anchor_mid=np.nan, anchor_spread=np.nan, alpha_local=np.nan,
                     anchor_target=anchor_sigma, alpha=alpha, basis=basis, model_version=MODEL_VERSION,
                     deeper_zero_bid=0, tick_floor_quotes=0, tick_floor_excluded=0, open_interest_excluded=0,
                     **provenance, reference=spot, fee_per_side=fee, multiplier=cfg.multiplier,
                     max_relative_spread=max_spread, max_anchor_spread=max_anchor_spread,
                     duplicate_rows=int(chain.STRIKE.duplicated(keep=False).sum()))
        if q.empty:
            audits.append(audit)
            continue
        smiles.append(q.assign(series=series, expiry=expiry))
        audit.update(atm_iv=float(q.atm_iv.iloc[0]), eligible_quotes=int(q.eligible_quote.sum()))
        prices, anchor_index, reason = price_vector(q, spot, cfg, basis)
        audit["reason"] = reason
        if reason != "ok":
            audits.append(audit)
            continue
        anchor = q.iloc[anchor_index]
        anchor_mid = (anchor.P_BID + anchor.P_ASK) / 2
        anchor_spread = float(anchor.relative_spread)
        # Near-tail exponent from the market put slope at the anchor (mid quotes only).
        eligible = q[q.eligible_quote]
        position = int(np.flatnonzero(eligible.index.to_numpy() == anchor_index)[0])
        slope = anchor_market_slope(eligible.STRIKE, (eligible.P_BID + eligible.P_ASK) / 2, position)
        alpha_local = local_alpha(spot, float(anchor.STRIKE), float(anchor_mid), slope)
        # Puts deeper than the anchor without a bid are dropped by the quote filter;
        # they are typically the cheapest strikes, so their count measures selection bias.
        raw_deeper = pd.to_numeric(chain.STRIKE, errors="coerce").lt(anchor.STRIKE)
        raw_bid = pd.to_numeric(chain.P_BID, errors="coerce")
        audit.update(anchor_strike=float(anchor.STRIKE), anchor_sigma=float(anchor.sigma), anchor_mid=anchor_mid,
                     anchor_spread=anchor_spread, alpha_local=alpha_local,
                     deeper_zero_bid=int((raw_deeper & ~raw_bid.gt(0)).sum()))
        if anchor_spread > max_anchor_spread:
            # A wide anchor rescales every model price; reject rather than pick another anchor.
            audit["reason"] = "wide_anchor_spread"
            audits.append(audit)
            continue
        floor = tick_floor(q.P_BID, q.P_ASK)
        open_interest = pd.to_numeric(q.get("open_interest", pd.Series(np.nan, index=q.index)), errors="coerce")
        oi_ok = open_interest.ge(min_open_interest).to_numpy() if min_open_interest > 0 else np.ones(len(q), bool)
        candidate = np.isfinite(prices) & (prices > 0) & q.sigma.ge(anchor_sigma).to_numpy()
        audit.update(tick_floor_quotes=int((candidate & floor).sum()),
                     tick_floor_excluded=int((candidate & floor).sum()) if exclude_tick_floor else 0,
                     open_interest_excluded=int((candidate & ~oi_ok).sum()))
        keep = candidate & oi_ok & (~floor if exclude_tick_floor else True)
        result = q.loc[keep].copy()
        mid_prices, _, mid_reason = price_vector(q, spot, cfg, "mid")
        bid_prices, _, bid_reason = price_vector(q, spot, cfg, "bid_ask")
        model_mid = mid_prices[keep]
        result["mid"] = (result.P_BID + result.P_ASK) / 2
        market_price = result.mid if basis == "mid" else result.P_ASK
        cost = market_price + fees
        model = prices[keep]
        anchor_price = anchor_mid if basis == "mid" else anchor.P_BID
        strikes = result.STRIKE.to_numpy()
        alpha_implied = implied_alpha(strikes, spot, anchor.STRIKE, anchor_price, market_price.to_numpy())
        result = result.assign(
            series=series, expiry=expiry, model_price=model, mid_model=model_mid,
            discount=1 - cost / model, gross_discount=1 - market_price / model,
            gross_mid_discount=1 - result.mid / model_mid,
            bid_ask_discount=1 - (result.P_ASK + fees) / bid_prices[keep],
            gross_log_edge=log_ratio(model, market_price), net_log_edge=log_ratio(model, cost),
            alpha_implied=alpha_implied,
            # Quote-uncertainty band: dearest ratio (ask / anchor bid) gives the lowest exponent.
            alpha_implied_low=implied_alpha(strikes, spot, anchor.STRIKE, anchor.P_BID, result.P_ASK.to_numpy()),
            alpha_implied_high=implied_alpha(strikes, spot, anchor.STRIKE, anchor.P_ASK, result.P_BID.to_numpy()),
            alpha_local=alpha_local, alpha_gap=alpha_implied - alpha_local,
            tick_floor=floor[keep], mid_check=mid_reason, bid_ask_check=bid_reason,
            cost_usd=cost * cfg.multiplier, anchor_strike=anchor.STRIKE, anchor_spread=anchor_spread,
            anchor_sigma=anchor.sigma, anchor_target=anchor_sigma, anchor_mid=anchor_mid, alpha=alpha, basis=basis,
            **provenance, data_type="delayed_indicative",
            fee_per_side=fee, multiplier=cfg.multiplier, model_version=MODEL_VERSION,
        )
        # Sensitivities reuse the same raw chain and quote/slope screens; gross and net are both kept,
        # so the displayed column always matches the selected cost metric.
        for exponent in SENSITIVITY_ALPHAS:
            alternative, _, why = price_vector(q, spot, replace(cfg, alpha=exponent), basis)
            alt_model = alternative[keep] if why == "ok" else np.full(int(keep.sum()), np.nan)
            result[f"gross_log_edge_alpha_{exponent:g}"] = log_ratio(alt_model, market_price)
            result[f"net_log_edge_alpha_{exponent:g}"] = log_ratio(alt_model, cost)
        result["valuation"] = np.where(result.discount > 0, BELOW, ABOVE)
        result.loc[result.discount.abs() < 1e-10, "valuation"] = AT
        audit.update(ranked_quotes=len(result), reason="ok" if len(result) else "no_quotes_beyond_anchor")
        audits.append(audit)
        if not result.empty:
            ranked.append(result)
    concat = lambda frames: pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    result = concat(ranked)
    if not result.empty:
        result = result.sort_values("discount", ascending=False).reset_index(drop=True)
    return result, pd.DataFrame(audits), concat(smiles)


def preview_unranked(smiles, audit, sigma_range, exclude_tick_floor=True, min_open_interest=0.) -> pd.DataFrame:
    """Illustrate a failed splice using the selected kernel, without producing ranking signals."""
    if smiles.empty or audit.empty:
        return pd.DataFrame()
    frames = []
    for row in audit[audit.reason.eq("anchor_slope_bound")].itertuples():
        q = smiles[smiles.series.eq(row.series) & smiles.expiry.eq(row.expiry) & smiles.eligible_quote]
        if q.empty:
            continue
        # Match price_vector's nearest eligible anchor and next higher strike.
        cfg = PricingConfig(alpha=row.alpha, anchor_sigma=row.anchor_target)
        distance = (q.sigma - cfg.anchor_sigma).abs()
        i = distance.argmin()
        if distance.iloc[i] > cfg.anchor_tolerance or i + 1 >= len(q):
            continue
        anchor, higher = q.iloc[i], q.iloc[i + 1]
        if anchor.relative_spread > row.max_anchor_spread:
            continue
        price = (anchor.P_BID + anchor.P_ASK) / 2 if row.basis == "mid" else anchor.P_BID
        next_price = (higher.P_BID + higher.P_ASK) / 2 if row.basis == "mid" else higher.P_ASK
        slope = anchor_slope(row.reference, anchor.STRIKE, price, cfg.alpha)
        secant = (next_price - price) / (higher.STRIKE - anchor.STRIKE)
        if not secant + 1e-9 < slope <= 1:
            continue
        keep = q.STRIKE.lt(anchor.STRIKE) & q.sigma.ge(cfg.anchor_sigma) & q.sigma.between(*sigma_range)
        if exclude_tick_floor:
            keep &= ~tick_floor(q.P_BID, q.P_ASK)
        if min_open_interest > 0:
            if "open_interest" not in q:
                continue
            keep &= pd.to_numeric(q.open_interest, errors="coerce").ge(min_open_interest)
        if not keep.any():
            continue
        out = q.loc[keep, ["option", "series", "expiry", "STRIKE", "dte", "sigma", "P_BID", "P_ASK"]].copy()
        out["mid"] = (out.P_BID + out.P_ASK) / 2
        out["preview_price"] = relative_put_price(out.STRIKE, row.reference, anchor.STRIKE, price, cfg.alpha)
        out = out[np.isfinite(out.preview_price) & out.preview_price.gt(0)]
        frames.append(out.assign(anchor_strike=anchor.STRIKE, model_slope=slope, market_slope=secant))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def compare_snapshot(snapshot, dte_min=165, dte_max=195, fee=1., max_spread=.5,
                     basis="mid", sigma_min=3., sigma_max=12.,
                     anchors=COMPARISON_ANCHORS, alphas=COMPARISON_ALPHAS, **screens):
    """Compare fixed scenarios on common contracts per root/expiry; never select a winner.

    ``screens`` forwards anchor-spread, tick-floor and open-interest limits unchanged.
    """
    if not anchors or not alphas or not np.isfinite([sigma_min, sigma_max]).all() or sigma_min > sigma_max:
        raise ValueError("Nonempty scenarios and a valid sigma range required")
    frames, checks = [], []
    for anchor in sorted(set(anchors)):
        for alpha in sorted(set(alphas)):
            ranked, audit, _ = evaluate_snapshot(snapshot, dte_min, dte_max, alpha, fee, max_spread, basis, anchor,
                                                 **screens)
            if not ranked.empty:
                frames.append(ranked[ranked.sigma.between(sigma_min, sigma_max)])
            checks.append(audit)
    audit = pd.concat(checks, ignore_index=True)
    if audit.empty:
        return audit
    quotes = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    summaries = []
    for (series, expiry), group in audit.groupby(["series", "expiry"], sort=True):
        contracts = quotes[quotes.series.eq(series) & quotes.expiry.eq(expiry)] if not quotes.empty else quotes
        valid = group[group.reason.eq("ok")]
        common = None
        for row in valid.itertuples():
            subset = contracts[contracts.anchor_target.eq(row.anchor_target) & contracts.alpha.eq(row.alpha)]
            ids = set(subset.option)
            common = ids if common is None else common & ids
        common = common or set()
        for row in group.to_dict("records"):
            row.update(common_contracts=len(common), valid_scenarios=len(valid), total_scenarios=len(group),
                       sigma_min=sigma_min, sigma_max=sigma_max,
                       median_gross_discount=np.nan, median_net_discount=np.nan,
                       median_gross_log_edge=np.nan, median_net_log_edge=np.nan)
            if row["reason"] == "ok":
                selected = contracts[contracts.anchor_target.eq(row["anchor_target"]) & contracts.alpha.eq(row["alpha"])
                                     & contracts.option.isin(common)]
                if selected.empty:
                    row["reason"] = "no_common_contracts"
                else:
                    row.update(median_gross_discount=float(selected.gross_discount.median()),
                               median_net_discount=float(selected.discount.median()),
                               median_gross_log_edge=float(selected.gross_log_edge.median()),
                               median_net_log_edge=float(selected.net_log_edge.median()))
            summaries.append(row)
    return pd.DataFrame(summaries)
