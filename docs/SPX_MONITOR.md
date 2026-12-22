# SPX Tail Monitor

Separate read-only Streamlit application: <http://localhost:8502>.

```bash
docker compose up -d --build spx-monitor
docker compose run --rm -T --no-deps spx-monitor python -m unittest tests.test_spx_feed tests.test_spx_monitor tests.test_spx_monitor_dashboard
```

Set `SPX_MONITOR_PORT=8503` when 8502 is occupied. The published port binds to
127.0.0.1, not all network interfaces. The repository mount is read-only.
The original dashboard and IBKR adapter are unchanged. The monitor needs no login
or API key and never submits orders.

## Data

The monitor reads [Yahoo Finance SPX options](https://finance.yahoo.com/quote/%5ESPX/options/)
through [yfinance](https://pypi.org/project/yfinance/). It uses the `^SPX` index
and keeps SPX and SPXW separate. It makes no requests to Cboe. The old snapshot
parser remains available for offline tests. No SPY, futures, historical dataset
or synthetic prices are substituted when Yahoo is unavailable.

- Quotes are delayed by approximately 15 minutes. Yahoo supplies bid, ask, IV,
  volume and open interest. It omits delta. The eligibility checks use the
  European put estimate `−Φ(−d1)`, with
  `d1 = log(S/K)/(IV × √T) + IV × √T / 2`, `T = DTE/365` and zero rates and
  dividends. Only the screens use this estimate. Bid, ask and IV remain as quoted.
  CSV exports identify the source and label the estimate `black_scholes_r0_q0`.
- One request discovers available dates and the underlying observation date.
  The monitor then requests each expiry in the selected DTE window. It verifies
  the OCC root, type, expiry and strike and prices each chain using the SPX level
  returned with that expiry. Contracts with unsupported identifiers are counted
  in **Jakość danych**. An incomplete download triggers a warning.
- The shared cache holds results and failures for five minutes per DTE window.
  Automatic refresh checks the view every minute while a session is open.
  A manual refresh uses the same cache. A failed refresh can display the session's
  last successful snapshot for that same DTE window with its original timestamps
  and a warning.
- Yahoo's `regularMarketTime` is the index observation time. The header shows
  the oldest included observation and the download time. Yahoo supplies no
  snapshot generation time, so `source_generated_at` is blank. The time of an
  option's last trade does not establish when its bid or ask was updated.
- A download older than 30 minutes or any included index observation older than
  60 minutes blocks the current ranking. To inspect old quotes after the
  market closes, select **Podgląd nieaktualnego snapshotu**. Future or inconsistent
  timestamps block the ranking even in historical mode.
- If model screens reject every chain, **Wycena** explains the reasons and shows
  the received puts. **Łańcuch i α** still shows available IV smiles.

Yahoo can rate-limit access, particularly on shared hosts. The yfinance project
describes Yahoo Finance data as intended for personal use. Check the provider's
terms and obtain appropriate rights before publishing or redistributing quotes.

## Valuation

The default view uses puts at 165-195 calendar DTE, alpha 3, an anchor at
3 sigma +/-0.25, automatic price selection, USD 1 per side and a multiplier of 100.
DTE is measured from the source underlying observation's New York date, so an
old snapshot is never aged forward while retaining its old prices.

**Auto** checks **Mid / mid** first. If no contracts pass for the selected series,
DTE and sigma range, it checks **Bid / ask** against the same snapshot with
the same alpha, anchor and quality limits. The ranking, curves and scenario grid
use a single basis. Filtering the table by discount sign never changes that choice.
The ranking CSV records `requested_basis` and the effective `basis`. The selection
can change on refresh. Select either basis explicitly to keep it fixed.

If neither check succeeds, Auto retains the mid diagnostics. When the only
failed model check is the slope comparison against the next higher strike,
**Wycena scenariuszowa poza rankingiem** displays the formula price and both
slopes. This preview keeps the absolute slope bound of 1, the selected price
basis, the original anchor and the liquidity filters. Preview prices never
enter discount calculations, ranking counts, heatmaps or ranking CSV exports.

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
