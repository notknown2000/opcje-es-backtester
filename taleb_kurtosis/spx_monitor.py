"""Read-only SPX delayed feed and same-chain Taleb relative valuation."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from taleb_kurtosis.power_law import PricingConfig, prepare_chain, price_vector
from taleb_kurtosis.tail_alpha import anchor_market_slope, implied_alpha, local_alpha

SOURCE_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json"
MAX_BYTES = 40 * 1024 * 1024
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


class FeedError(ValueError):
    pass


@dataclass
class Snapshot:
    puts: pd.DataFrame
    spot: float
    generated_at: pd.Timestamp
    underlying_at: pd.Timestamp
    fetched_at: pd.Timestamp
    raw_contracts: int
    rejected_symbols: int


def timestamp(value, naive_zone):
    if value is None or value == "":
        raise FeedError("Brak czasu danych w odpowiedzi Cboe.")
    try:
        result = pd.Timestamp(value)
        if pd.isna(result):
            raise ValueError("NaT")
        if result.tzinfo is None:
            result = result.tz_localize(naive_zone, ambiguous="raise", nonexistent="raise")
        return result.tz_convert("UTC")
    except (ValueError, TypeError) as exc:
        raise FeedError("Niepoprawny czas danych Cboe.") from exc


def parse_snapshot(payload, fetched_at=None):
    if not isinstance(payload, dict) or payload.get("symbol") not in {"_SPX", "SPX", "^SPX"}:
        raise FeedError("Odpowiedź nie jest łańcuchem SPX.")
    data = payload.get("data")
    if not isinstance(data, dict) or data.get("symbol") not in {"_SPX", "SPX", "^SPX"}:
        raise FeedError("Niepoprawny instrument bazowy.")
    try:
        spot = float(data["current_price"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FeedError("Brak poziomu SPX.") from exc
    if not np.isfinite(spot) or spot <= 0:
        raise FeedError("Niepoprawny poziom SPX.")
    options = data.get("options")
    if not isinstance(options, list) or not options:
        raise FeedError("Cboe nie zwróciło kontraktów opcyjnych.")
    q = pd.DataFrame(options)
    required = {"option", "bid", "ask", "iv", "delta"}
    if not required.issubset(q.columns):
        raise FeedError("Zmieniony format API: brak pól kontraktu, bid/ask lub IV/delta.")
    # OCC identifiers keep AM SPX and PM SPXW series separate, even on the same date.
    parts = q.option.astype(str).str.extract(
        r"^(?P<series>SPXW?)(?P<date>\d{6})(?P<side>[CP])(?P<strike>\d{8})$"
    )
    parts["expiry"] = pd.to_datetime("20" + parts.date, format="%Y%m%d", errors="coerce")
    valid = parts.expiry.notna() & parts.series.notna()
    puts = q.loc[valid & parts.side.eq("P")].copy()
    if puts.empty:
        raise FeedError("Brak poprawnych putów SPX/SPXW.")
    puts["series"] = parts.loc[puts.index, "series"]
    puts["expiry"] = parts.loc[puts.index, "expiry"]
    puts["STRIKE"] = pd.to_numeric(parts.loc[puts.index, "strike"]) / 1000
    for source, target in [("bid", "P_BID"), ("ask", "P_ASK"), ("iv", "P_IV"), ("delta", "P_DELTA")]:
        puts[target] = pd.to_numeric(puts[source], errors="coerce")
    for column in ["volume", "open_interest", "bid_size", "ask_size"]:
        puts[column] = pd.to_numeric(puts.get(column, np.nan), errors="coerce")
    # Snapshot envelope uses UTC; underlying last_trade_time uses New York local time.
    # Neither timestamp certifies freshness of the individual option bid/ask.
    return Snapshot(
        puts.reset_index(drop=True), spot, timestamp(payload.get("timestamp"), "UTC"),
        timestamp(data.get("last_trade_time"), "America/New_York"),
        timestamp(fetched_at if fetched_at is not None else pd.Timestamp.now(tz="UTC"), "UTC"),
        len(options), int((~valid).sum()),
    )


def fetch_snapshot():
    request = Request(SOURCE_URL, headers={"Accept": "application/json", "User-Agent": "SPXTailMonitor/1.0"})
    try:
        with urlopen(request, timeout=30) as response:
            body = response.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise FeedError("Odpowiedź Cboe przekracza limit 40 MB.")
        return parse_snapshot(json.loads(body))
    except HTTPError as exc:
        raise FeedError(f"Cboe HTTP {exc.code}. Feed niedostępny; brak nowych notowań.") from None
    except (URLError, TimeoutError, OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise FeedError("Nie udało się pobrać poprawnego snapshotu Cboe. Sprawdź sieć lub spróbuj później.") from exc


def freshness(snapshot, now=None):
    now = timestamp(now if now is not None else pd.Timestamp.now(tz="UTC"), "UTC")
    generation_age = (now - snapshot.generated_at).total_seconds()
    spot_age = (now - snapshot.underlying_at).total_seconds()
    if min(generation_age, spot_age) < -60 or snapshot.underlying_at > snapshot.generated_at + pd.Timedelta(minutes=1):
        return False, "Niespójny czas danych; ranking zablokowany."
    if generation_age > 1800 or spot_age > 3600:
        return False, "Nieaktualny snapshot / rynek zamknięty. Ranking bieżący zablokowany."
    return True, "Dane opóźnione ok. 15 min; wiek poszczególnych bid/ask nieznany."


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
        q, reason = prepare_chain(chain, snapshot.spot, dte, cfg)
        audit = dict(series=series, expiry=expiry, dte=dte, raw_quotes=len(chain), eligible_quotes=0,
                     ranked_quotes=0, reason=reason, atm_iv=np.nan, anchor_strike=np.nan,
                     anchor_sigma=np.nan, anchor_mid=np.nan, anchor_spread=np.nan, alpha_local=np.nan,
                     anchor_target=anchor_sigma, alpha=alpha, basis=basis, model_version=MODEL_VERSION,
                     deeper_zero_bid=0, tick_floor_quotes=0, tick_floor_excluded=0, open_interest_excluded=0,
                     source_generated_at=snapshot.generated_at, underlying_at=snapshot.underlying_at,
                     fetched_at=snapshot.fetched_at, fee_per_side=fee, multiplier=cfg.multiplier,
                     max_relative_spread=max_spread, max_anchor_spread=max_anchor_spread,
                     duplicate_rows=int(chain.STRIKE.duplicated(keep=False).sum()))
        if q.empty:
            audits.append(audit)
            continue
        smiles.append(q.assign(series=series, expiry=expiry))
        audit.update(atm_iv=float(q.atm_iv.iloc[0]), eligible_quotes=int(q.eligible_quote.sum()))
        prices, anchor_index, reason = price_vector(q, snapshot.spot, cfg, basis)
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
        alpha_local = local_alpha(snapshot.spot, float(anchor.STRIKE), float(anchor_mid), slope)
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
        mid_prices, _, mid_reason = price_vector(q, snapshot.spot, cfg, "mid")
        bid_prices, _, bid_reason = price_vector(q, snapshot.spot, cfg, "bid_ask")
        model_mid = mid_prices[keep]
        result["mid"] = (result.P_BID + result.P_ASK) / 2
        market_price = result.mid if basis == "mid" else result.P_ASK
        cost = market_price + fees
        model = prices[keep]
        anchor_price = anchor_mid if basis == "mid" else anchor.P_BID
        strikes = result.STRIKE.to_numpy()
        alpha_implied = implied_alpha(strikes, snapshot.spot, anchor.STRIKE, anchor_price, market_price.to_numpy())
        result = result.assign(
            series=series, expiry=expiry, model_price=model, mid_model=model_mid,
            discount=1 - cost / model, gross_discount=1 - market_price / model,
            gross_mid_discount=1 - result.mid / model_mid,
            bid_ask_discount=1 - (result.P_ASK + fees) / bid_prices[keep],
            gross_log_edge=log_ratio(model, market_price), net_log_edge=log_ratio(model, cost),
            alpha_implied=alpha_implied,
            # Quote-uncertainty band: dearest ratio (ask / anchor bid) gives the lowest exponent.
            alpha_implied_low=implied_alpha(strikes, snapshot.spot, anchor.STRIKE, anchor.P_BID, result.P_ASK.to_numpy()),
            alpha_implied_high=implied_alpha(strikes, snapshot.spot, anchor.STRIKE, anchor.P_ASK, result.P_BID.to_numpy()),
            alpha_local=alpha_local, alpha_gap=alpha_implied - alpha_local,
            tick_floor=floor[keep], mid_check=mid_reason, bid_ask_check=bid_reason,
            cost_usd=cost * cfg.multiplier, anchor_strike=anchor.STRIKE, anchor_spread=anchor_spread,
            anchor_sigma=anchor.sigma, anchor_target=anchor_sigma, anchor_mid=anchor_mid, alpha=alpha, basis=basis,
            source_generated_at=snapshot.generated_at, underlying_at=snapshot.underlying_at,
            fetched_at=snapshot.fetched_at, data_type="delayed_indicative", source_url=SOURCE_URL,
            fee_per_side=fee, multiplier=cfg.multiplier, model_version=MODEL_VERSION,
        )
        # Sensitivities reuse the same raw chain and quote/slope screens; gross and net are both kept,
        # so the displayed column always matches the selected cost metric.
        for exponent in SENSITIVITY_ALPHAS:
            alternative, _, why = price_vector(q, snapshot.spot, replace(cfg, alpha=exponent), basis)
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
