# SPX Tail Monitor

Separate read-only Streamlit application: <http://localhost:8502>.

```bash
docker compose up -d --build spx-monitor
docker compose run --rm -T --no-deps dashboard python -m unittest tests.test_spx_monitor tests.test_spx_monitor_dashboard
```

Set `SPX_MONITOR_PORT=8503` when 8502 is occupied. The published port binds to
127.0.0.1, not all network interfaces. The repository mount is read-only.
The original dashboard and IBKR adapter are unchanged. No login, API key, order
submission or subscription purchase is required by this Cboe adapter.

## Data

Source: [Cboe delayed SPX quotes](https://www.cboe.com/delayed_quotes/spx/quote_table/),
using its public JSON snapshot at
`https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json` (HTTP redirects followed).
This is a website feed, not a contracted API with a stability or uptime guarantee.
It can change format, throttle requests or become unavailable. No bypass of access
restrictions is implemented. The Cboe quote page explicitly prohibits automated
extraction. A reachable JSON endpoint is not permission to collect, archive or
redistribute quotes. Obtain permission or use a licensed source before operating
this adapter as a public service. This update does not resolve data licensing.

- Delayed approximately 15 minutes, **never labelled real-time or executable**.
- One shared fetch per five minutes while a browser session is open. UI freshness
  is checked every minute when automatic refresh is enabled. No closed-browser worker.
- Manual refresh respects the same five-minute cache. Failures are also cached
  to avoid retry storms; the previous successful session snapshot, if any, is
  explicitly labelled as a failed-refresh fallback, with its original timestamps.
- The top-level naive snapshot timestamp is interpreted as UTC; naive underlying
  `last_trade_time` is interpreted in America/New_York, including DST. These are
  observed feed conventions, not independently verified exchange bid/ask timestamps.
- Snapshot generation time, underlying observation time and retrieval time are separate.
  Individual option last-trade times are **not** used as bid/ask quote times.
  The feed does not certify synchronized, fresh two-sided quotes for every strike.
- Snapshot generation older than 30 minutes or underlying observation older than
  60 minutes blocks the current ranking. An explicit historical-view checkbox can
  display old data, including after the market closes, labelled as historical.
  Future/inconsistent timestamps always block ranking, even in historical mode.
- No historical SPX, synthetic quotes, SPY, futures or crypto are silently substituted.

## Valuation

Defaults: puts at 165-195 calendar DTE, alpha 3, anchor 3 sigma +/-0.25,
mid-to-mid pricing, USD 1 per contract per side, SPX multiplier 100.
DTE is measured from the source underlying observation's New York date, so an
old snapshot is never aged forward while retaining its old prices.

Each root and expiry is independent: SPX and SPXW are not combined. OCC symbols
provide the actual quoted expiry; no monthly-expiry aliases are introduced.
Sigma is `log(S/K) / (ATM_IV * sqrt(DTE/365))`, using the nearest-strike put's IV
of this exact chain and snapshot. The common `power_law.py` bounded downside
kernel is reused, rather than introducing another Taleb formula.

Quote eligibility is shared with the historical heatmap:
positive bid, noncrossed bid/ask, finite IV/delta, spread/mid at most 50%,
valid ATM put delta, duplicate-strike exclusion, anchor tolerance and the
price-basis-specific slope/splice screen. Invalid ATM or absent anchor rejects
the chain, without interpolation. Mid mode tests the mid anchor against the next
higher midpoint; bid/ask mode tests the bid anchor against the next higher ask.
The zero-rate slope bound is checked before pricing, not before rescaling a bid
model to mid. These are partial checks, not a full no-arbitrage calibration.
Only puts beyond the actual anchor and at least the chosen anchor target are
valued. Charts can show other eligible strikes for IV context.

Mid mode anchors the model at anchor mid and compares with target mid plus
round-trip commissions. Bid/ask mode anchors at bid and compares with ask plus
the same commissions. `gross_discount = 1 - market_price/model` excludes fees;
`discount = 1 - (market_price + round_trip_fees)/model` includes them. The default
heatmap, counters and table filter use gross discount; the sidebar can switch all
three to net. Both values remain in the table and CSV. A failed cross-basis model
is NaN, with `mid_check` and `bid_ask_check` exported, never an unchecked price.
This is relative valuation conditional on the anchor and alpha, **not evidence
of absolute undervaluation or positive expected trading returns**.

The heatmap is the median contract discount in each sigma bin, separately for
each expiry/root, not the historical frequency of an opportunity. Empty cells
are unavailable, not zero. Color saturation is +/-50%; values retain full precision.
Alpha 2.5/3/3.5 sensitivity uses the selected price basis and anchor;
the robust flag requires positive discounts for all three, without missing models.
CSV exports include the source, underlying and retrieval timestamps, actual
anchor and its target, price basis, fees, model version, displayed metric and the
delayed-indicative data label.

## Fixed scenario comparison

The default benchmark remains anchor 3 sigma / alpha 3. Anchor targets are
2.5, 3, 3.5 and 4; the comparison tab evaluates each with alphas 2, 2.5, 2.75,
3 and 3.5 against the same already-fetched snapshot. It never fits parameters,
selects a winner or issues a trading recommendation. The main alpha input remains
independent; it does not replace the fixed comparison grid.

For each root/expiry, the comparison uses the intersection of eligible contracts
across the scenarios that passed validation, after the sigma-range filter. The
same contracts enter every available cell. Invalid scenarios remain missing with
an explicit reason, and valid/total scenario counts are displayed. No common
contracts means no comparison, not a zero-valued cell. Each row records the
actual anchor, target, coverage and median gross/net discount. The main ranking's
valuation-status filter does not remove contracts from this comparison.

Alpha is the survival exponent, not the density exponent or a stable-law fit.
The 3-sigma location does not establish the onset of a stable Pareto regime.
See the [formula review](../data/wycena_opcji_metoda_taleba.md) for the bounded
put integral, endpoint asymptotic and distinctions between tail definitions.

## Implied alpha diagnostics and screens (model v3)

Model `bounded-put-v3-alpha-diagnostics` (`taleb_kurtosis/tail_alpha.py`) adds
market-implied exponents next to the fixed-alpha valuation. The bounded put kernel
`power_law.py` is unchanged, so historical scanner hashes are unaffected.

- **Local alpha** solves `P'(K1)/P(K1) = H'(K1)/(S0 H(K1))` at the anchor. The market
  slope is the central secant through the neighbouring eligible mids (a digital-put
  price, Breeden-Litzenberger). No extrapolation is involved.
- **Implied alpha** per deeper strike solves `H(K)/H(K1) = P(K)/P(K1)` with the selected
  basis (mid/mid or ask/anchor bid). The band uses ask / anchor bid (lowest exponent)
  and bid / anchor ask (highest). Both ratios are monotone in alpha, so solutions are
  unique in [1.01, 15]; values outside the bracket are NaN, never clipped.
- **Alpha gap** = implied - local. Positive: the far strike is priced with a thinner tail
  than the near tail implies. This is the Taleb-consistent question and does not depend
  on the assumed alpha. It is a diagnostic, without demonstrated predictive value.
- **Edge** is `log(model / price)`, gross and net of fees: symmetric, unlike
  `1 - price/model`, which is bounded above by 1. Discount columns remain in table and CSV.
  Sensitivity columns `gross_log_edge_alpha_*` / `net_log_edge_alpha_*` follow the
  selected cost metric. `robust_underpriced` was removed: deeper model prices fall
  monotonically with alpha, so it reduced to the alpha-3.5 sign.
- **Anchor spread** above 15% (configurable) rejects the chain with `wide_anchor_spread`;
  another anchor is not searched for. The anchor spread rescales every model price.
- **Tick floor**: quotes with bid <= 0.05 or ask <= 0.10 are flagged and, by default,
  excluded from the ranking. Deeper puts with no bid are counted as `deeper_zero_bid`:
  the quote filter removes them, and they are usually the cheapest strikes (selection bias).
- **Open interest**: optional minimum; contracts with missing OI fail a positive limit.
- Spot is still used instead of a parity forward; the sign of that bias depends on r - q.

## Historical results and storage

Model `bounded-put-v2-basis-splice` changed eligibility of mid-based valuations;
historical heatmap manifests now use version 3. Previously saved reports remain
unchanged and must not be described as recalculated. Resume rejects old model
hashes; use a new results directory for a fresh scan.

No persistent snapshot archive or scheduled collector is implemented. Streamlit's
five-minute cache is transient, not a research archive. Persistent storage is
deferred until a suitable server/storage account and data permissions are available.

General model documentation: [POWER_LAW_TAIL.md](POWER_LAW_TAIL.md).
