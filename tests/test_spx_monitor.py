import copy
import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from taleb_kurtosis.power_law import PricingConfig, relative_put_price
from taleb_kurtosis.power_law_heatmap import scan_chain
from taleb_kurtosis.spx_monitor import (
    FeedError, compare_snapshot, evaluate_snapshot, freshness, parse_snapshot, preview_unranked,
)
from tests.test_power_law import chain, inconsistent_mid_chain


def payload(now=None):
    now = pd.Timestamp(now or "2026-10-21T16:00:00Z")
    expiry = (now + pd.Timedelta(days=180)).strftime("%y%m%d")
    options = []
    for _, row in chain().iterrows():
        options.append(dict(option=f"SPX{expiry}P{int(row.STRIKE * 1000):08d}", bid=row.P_BID,
                            ask=row.P_ASK, iv=row.P_IV, delta=row.P_DELTA))
    return dict(symbol="_SPX", timestamp=now.tz_localize(None).isoformat(), data=dict(
        symbol="^SPX", current_price=100.,
        last_trade_time=(now - pd.Timedelta(minutes=15)).tz_convert("America/New_York").tz_localize(None).isoformat(),
        options=options))


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.now = pd.Timestamp("2026-10-21T16:00:00Z")
        self.raw = payload()
        self.snapshot = parse_snapshot(self.raw, self.now)

    def test_identifiers_times_and_decimal_iv(self):
        self.assertEqual(self.snapshot.generated_at, self.now)
        self.assertEqual(self.snapshot.underlying_at, self.now - pd.Timedelta(minutes=15))
        self.assertEqual(self.snapshot.puts.STRIKE.iloc[0], 40)
        self.assertEqual(self.snapshot.puts.P_IV.iloc[0], .2)
        self.assertEqual(self.snapshot.puts.expiry.iloc[0], pd.Timestamp("2027-04-19"))

    def test_timezone_dst_winter_and_explicit_offsets(self):
        raw = payload("2026-12-21T16:00:00Z")
        self.assertEqual(raw["data"]["last_trade_time"], "2026-12-21T10:45:00")
        snapshot = parse_snapshot(raw)
        self.assertEqual(snapshot.underlying_at, pd.Timestamp("2026-12-21T15:45:00Z"))
        raw["data"]["last_trade_time"] = "2026-12-21T15:45:00Z"
        self.assertEqual(parse_snapshot(raw).underlying_at, snapshot.underlying_at)

    def test_missing_times_and_wrong_symbols_rejected(self):
        variants = [dict(symbol="SPY"), dict(timestamp=None), dict(timestamp="garbage")]
        for update in variants:
            with self.subTest(update=update), self.assertRaises(FeedError):
                parse_snapshot({**self.raw, **update})
        for field, value in [("current_price", np.nan), ("last_trade_time", None), ("options", [])]:
            raw = copy.deepcopy(self.raw)
            raw["data"][field] = value
            with self.subTest(field=field), self.assertRaises(FeedError):
                parse_snapshot(raw)

    def test_calls_and_other_roots_not_ranked(self):
        extra = dict(self.raw["data"]["options"][0])
        extra["option"] = "SPX270419C00040000"
        self.raw["data"]["options"].extend([extra, {**extra, "option": "SPY270419P00040000"}])
        snapshot = parse_snapshot(self.raw)
        self.assertEqual(len(snapshot.puts), len(self.snapshot.puts))
        self.assertEqual(snapshot.rejected_symbols, 1)

    def test_freshness_checks_generation_and_underlying(self):
        self.assertTrue(freshness(self.snapshot, self.now)[0])
        self.assertFalse(freshness(self.snapshot, self.now + pd.Timedelta(hours=2))[0])
        self.assertFalse(freshness(replace(self.snapshot, underlying_at=self.now-pd.Timedelta(days=1)), self.now)[0])
        self.assertFalse(freshness(replace(self.snapshot, generated_at=self.now+pd.Timedelta(minutes=2)), self.now)[0])
        self.assertFalse(freshness(replace(self.snapshot, underlying_at=self.now+pd.Timedelta(minutes=2)), self.now)[0])

    def test_mid_anchor_and_costs(self):
        result, audit, _ = evaluate_snapshot(self.snapshot)
        self.assertFalse(result.empty)
        self.assertEqual(audit.reason.iloc[0], "ok")
        row = result.iloc[0]
        self.assertAlmostEqual(row.model_price, relative_put_price(row.STRIKE, 100, row.anchor_strike, row.anchor_mid, 3))
        self.assertAlmostEqual(row.discount, 1-(row.mid+.02)/row.model_price)
        self.assertAlmostEqual(row.cost_usd, row.mid*100+2)
        self.assertTrue(result.STRIKE.lt(result.anchor_strike).all())
        self.assertTrue(result.sigma.ge(3).all())
        self.assertTrue(result.data_type.eq("delayed_indicative").all())

    def test_mid_failure_not_rescaled_from_valid_bid(self):
        puts = inconsistent_mid_chain().assign(series='SPX', expiry=self.snapshot.puts.expiry.iloc[0],
                                               option=['deep', 'anchor', 'higher', 'atm'])
        snapshot = replace(self.snapshot, puts=puts)
        ranked, audit, _ = evaluate_snapshot(snapshot)
        self.assertTrue(ranked.empty)
        self.assertEqual(audit.reason.iloc[0], 'anchor_slope_bound')
        bid, _, _ = evaluate_snapshot(snapshot, basis='bid_ask', max_anchor_spread=.5)
        self.assertFalse(bid.empty)
        self.assertTrue(bid.mid_model.isna().all())
        self.assertTrue(bid.gross_mid_discount.isna().all())
        self.assertTrue(bid.mid_check.eq('anchor_slope_bound').all())

    def test_preview_keeps_failed_splice_separate_from_ranking_for_each_basis(self):
        puts = inconsistent_mid_chain().assign(series="SPX", expiry=self.snapshot.puts.expiry.iloc[0],
                                               option=["deep", "anchor", "higher", "atm"])
        puts.loc[1, ["P_BID", "P_ASK"]] = [1., 1.02]
        puts.loc[2, ["P_BID", "P_ASK"]] = [1.01, 1.05]
        for basis, price, secant in [("mid", 1.01, .02), ("bid_ask", 1., .05)]:
            with self.subTest(basis=basis):
                ranked, audit, smiles = evaluate_snapshot(replace(self.snapshot, puts=puts), basis=basis)
                preview = preview_unranked(smiles, audit, (3, 12))
                self.assertTrue(ranked.empty)
                self.assertEqual(audit.reason.iloc[0], "anchor_slope_bound")
                self.assertEqual(audit.ranked_quotes.iloc[0], 0)
                self.assertEqual(preview.option.tolist(), ["deep"])
                self.assertFalse({"discount", "valuation", "model_price"} & set(preview))
                row = preview.iloc[0]
                self.assertAlmostEqual(row.preview_price, relative_put_price(60, 100, puts.STRIKE.iloc[1], price, 3))
                self.assertAlmostEqual(row.market_slope, secant)
                self.assertGreater(row.model_slope, secant)
                self.assertTrue(preview_unranked(smiles, audit, (4, 12)).empty)
                self.assertTrue(preview_unranked(smiles, audit, (3, 12), min_open_interest=1).empty)

    def test_preview_retains_hard_slope_anchor_spread_and_quote_screens(self):
        puts = inconsistent_mid_chain().assign(series="SPX", expiry=self.snapshot.puts.expiry.iloc[0],
                                               option=["deep", "anchor", "higher", "atm"], open_interest=42)
        puts.loc[0, ["P_BID", "P_ASK"]] = [.05, .06]
        _, audit, smiles = evaluate_snapshot(replace(self.snapshot, puts=puts))
        self.assertTrue(preview_unranked(smiles, audit, (3, 12), exclude_tick_floor=False).empty)
        _, audit, smiles = evaluate_snapshot(replace(self.snapshot, puts=puts), max_anchor_spread=.5)
        self.assertTrue(preview_unranked(smiles, audit, (3, 12)).empty)
        self.assertEqual(len(preview_unranked(smiles, audit, (3, 12), False, 42)), 1)
        self.assertTrue(preview_unranked(smiles, audit, (3, 12), False, 43).empty)
        puts.loc[1, ["P_BID", "P_ASK"]] = [20., 20.1]
        _, audit, smiles = evaluate_snapshot(replace(self.snapshot, puts=puts))
        self.assertEqual(audit.reason.iloc[0], "anchor_slope_bound")
        self.assertTrue(preview_unranked(smiles, audit, (3, 12), exclude_tick_floor=False).empty)

    def test_gross_discount_is_independent_of_commissions(self):
        free, _, _ = evaluate_snapshot(self.snapshot, fee=0)
        paid, _, _ = evaluate_snapshot(self.snapshot, fee=2)
        q = free.merge(paid, on='option', suffixes=('_free', '_paid'))
        np.testing.assert_allclose(q.gross_discount_free, q.gross_discount_paid)
        np.testing.assert_allclose(q.discount_free - q.discount_paid, .04 / q.model_price_paid)

    def test_comparison_uses_common_contracts_and_records_invalid_scenarios(self):
        anchors, alphas = (2.5, 3., 3.5, 4.), (2., 2.5, 2.75, 3., 3.5)
        comparison = compare_snapshot(self.snapshot)
        self.assertEqual(len(comparison), 20)
        self.assertEqual(set(comparison.alpha), set(alphas))
        self.assertEqual(set(comparison.anchor_target), set(anchors))
        valid = comparison[comparison.reason.eq('ok')]
        self.assertGreater(len(valid), 1)
        self.assertEqual(valid.common_contracts.nunique(), 1)
        models = []
        for row in valid.itertuples():
            q, _, _ = evaluate_snapshot(self.snapshot, alpha=row.alpha, anchor_sigma=row.anchor_target)
            models.append(q[q.sigma.between(3, 12)])
        common = set.intersection(*(set(q.option) for q in models))
        self.assertEqual(valid.common_contracts.iloc[0], len(common))
        for row, model in zip(valid.itertuples(), models):
            subset = model[model.option.isin(common)]
            self.assertAlmostEqual(row.median_gross_discount, subset.gross_discount.median())
            self.assertAlmostEqual(row.median_net_discount, subset.discount.median())
        invalid = comparison[~comparison.reason.eq('ok')]
        self.assertTrue(invalid.median_gross_discount.isna().all())

    def test_comparison_no_common_contracts_and_no_chains(self):
        q = compare_snapshot(self.snapshot, sigma_min=14, sigma_max=15)
        self.assertTrue(q.common_contracts.eq(0).all())
        self.assertTrue(q.median_net_discount.isna().all())
        self.assertFalse(q.reason.eq('ok').any())
        self.assertTrue(compare_snapshot(self.snapshot, dte_min=1, dte_max=2).empty)
        with self.assertRaises(ValueError):
            compare_snapshot(self.snapshot, anchors=())

    def test_comparison_does_not_pool_roots_or_expiries(self):
        extra = self.snapshot.puts.assign(series='SPXW', option=lambda q: q.option.str.replace('SPX', 'SPXW'))
        extra['expiry'] += pd.Timedelta(days=1)
        extra['P_BID'] *= 2
        extra['P_ASK'] *= 2
        combined = replace(self.snapshot, puts=pd.concat([self.snapshot.puts, extra], ignore_index=True))
        a = compare_snapshot(self.snapshot)
        b = compare_snapshot(combined)
        self.assertEqual(len(b), 40)
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b[b.series.eq('SPX')].reset_index(drop=True))

    def test_bidask_same_sample_and_more_conservative(self):
        mid, _, _ = evaluate_snapshot(self.snapshot)
        conservative, _, _ = evaluate_snapshot(self.snapshot, basis="bid_ask")
        merged = mid.merge(conservative, on="option", suffixes=("_mid", "_ba"))
        self.assertEqual(len(merged), len(mid))
        self.assertTrue((merged.discount_mid >= merged.discount_ba).all())
        np.testing.assert_allclose(merged.bid_ask_discount_mid, merged.discount_ba)

    def test_exact_heatmap_reconciliation(self):
        result, _, _ = evaluate_snapshot(self.snapshot)
        when = pd.Timestamp("2026-10-21")
        q = self.snapshot.puts.assign(UNDERLYING_LAST=100.)
        records, _ = scan_chain(q, when, q.expiry.iloc[0], [3.],
                                PricingConfig(alpha=3, anchor_sigma=3, min_edge=0), "mid")
        # The historical scanner has no tick-floor screen; compare like with like.
        result, _, _ = evaluate_snapshot(self.snapshot, exclude_tick_floor=False)
        bins = [3, 3.5, 4, 4.5, 5, 6, 7, 8, 10, 12, 15, np.inf]
        labels = ["3-3.5", "3.5-4", "4-4.5", "4.5-5", "5-6", "6-7", "7-8", "8-10", "10-12", "12-15", "15+"]
        result["bin"] = pd.cut(result.sigma, bins, labels=labels, right=False)
        for record in records:
            subset = result[result.bin.eq(record["sigma_bin"])]
            self.assertAlmostEqual(subset.discount.median(), record["discount"])

    def test_no_mixed_series_or_expiries(self):
        extra = []
        for original in self.raw["data"]["options"]:
            extra.append({**original, "option": original["option"].replace("SPX", "SPXW"),
                          "bid": original["bid"]*.5, "ask": original["ask"]*.5})
        self.raw["data"]["options"].extend(extra)
        result, audit, _ = evaluate_snapshot(parse_snapshot(self.raw))
        self.assertEqual(len(audit), 2)
        self.assertEqual(result.series.nunique(), 2)
        self.assertTrue(result.groupby("series").anchor_mid.first().loc["SPX"] > result.groupby("series").anchor_mid.first().loc["SPXW"])

    def test_bad_quotes_duplicates_and_atm(self):
        q = self.snapshot.puts.copy()
        q.loc[0, "P_BID"] = 0
        q.loc[1, "P_ASK"] = q.loc[1, "P_BID"] / 2
        q = pd.concat([q, q.iloc[[2]]])
        result, audit, _ = evaluate_snapshot(replace(self.snapshot, puts=q))
        self.assertFalse(result.STRIKE.isin([40., 42., 44.]).any())
        self.assertEqual(audit.duplicate_rows.iloc[0], 2)
        q.loc[q.STRIKE.eq(100), "P_IV"] = 0
        result, audit, _ = evaluate_snapshot(replace(self.snapshot, puts=q))
        self.assertTrue(result.empty)
        self.assertEqual(audit.reason.iloc[0], "invalid_atm")

    def test_missing_anchor_and_outside_tenor(self):
        result, audit, _ = evaluate_snapshot(replace(self.snapshot, puts=self.snapshot.puts.query("STRIKE >= 90")))
        self.assertTrue(result.empty)
        self.assertEqual(audit.reason.iloc[0], "no_liquid_anchor")
        result, audit, _ = evaluate_snapshot(self.snapshot, dte_min=30, dte_max=60)
        self.assertTrue(result.empty)
        self.assertTrue(audit.empty)

    def test_sensitivity_gross_and_net_match_main_metric(self):
        result, _, _ = evaluate_snapshot(self.snapshot)
        np.testing.assert_allclose(result.gross_log_edge, result["gross_log_edge_alpha_3"])
        np.testing.assert_allclose(result.net_log_edge, result["net_log_edge_alpha_3"])
        np.testing.assert_allclose(result.gross_log_edge, np.log(result.model_price / result.mid))
        np.testing.assert_allclose(result.net_log_edge, np.log(result.model_price / (result.mid + .02)))
        self.assertNotIn("robust_underpriced", result)
        # Deeper model prices fall with alpha, so edges are ordered across exponents.
        # Alpha 3.5 fails the anchor slope bound on this alpha-2.75 chain: NaN, not zero.
        self.assertTrue(result["gross_log_edge_alpha_3.5"].isna().all())
        self.assertTrue((result["gross_log_edge_alpha_2.5"] > result["gross_log_edge_alpha_3"]).all())
        np.testing.assert_array_equal(np.sign(result.gross_log_edge), np.sign(result.gross_discount))

    def test_implied_and_local_alpha(self):
        # Exact alpha 2.75 chain with zero spread: every exponent must be recovered.
        q = self.snapshot.puts.copy()
        q["P_ASK"] = q.P_BID
        result, audit, _ = evaluate_snapshot(replace(self.snapshot, puts=q), exclude_tick_floor=False)
        np.testing.assert_allclose(result.alpha_implied, 2.75, rtol=1e-8)
        np.testing.assert_allclose(result.alpha_implied_low, result.alpha_implied_high, rtol=1e-8)
        self.assertAlmostEqual(audit.alpha_local.iloc[0], 2.75, delta=.05)
        np.testing.assert_allclose(result.alpha_gap, result.alpha_implied - result.alpha_local)
        # A spread widens the band around the selected-basis estimate; out-of-bracket bounds are NaN.
        spread, _, _ = evaluate_snapshot(self.snapshot, exclude_tick_floor=False)
        low = spread.alpha_implied_low.dropna()
        self.assertGreater(len(low), len(spread) // 2)
        self.assertTrue((low <= spread.alpha_implied[low.index]).all())
        self.assertTrue((spread.alpha_implied <= spread.alpha_implied_high).all())

    def test_tick_floor_open_interest_and_anchor_spread(self):
        q = self.snapshot.puts.copy()
        q.loc[q.STRIKE.eq(46), ["P_BID", "P_ASK"]] = [.05, .10]
        snapshot = replace(self.snapshot, puts=q)
        kept, audit, _ = evaluate_snapshot(snapshot, exclude_tick_floor=False)
        self.assertTrue(kept.loc[kept.STRIKE.eq(46), "tick_floor"].all())
        dropped, audit_dropped, _ = evaluate_snapshot(snapshot)
        self.assertFalse(dropped.STRIKE.eq(46).any())
        self.assertFalse(dropped.tick_floor.any())
        self.assertGreaterEqual(audit_dropped.tick_floor_excluded.iloc[0], 1)
        q["open_interest"] = np.where(q.STRIKE.eq(50), 500, 5)
        oi, audit_oi, _ = evaluate_snapshot(replace(self.snapshot, puts=q), min_open_interest=100)
        self.assertEqual(set(oi.STRIKE), {50.})
        self.assertGreater(audit_oi.open_interest_excluded.iloc[0], 0)
        wide, audit_wide, _ = evaluate_snapshot(self.snapshot, max_anchor_spread=.01)
        self.assertTrue(wide.empty)
        self.assertEqual(audit_wide.reason.iloc[0], "wide_anchor_spread")
        self.assertGreater(audit_wide.anchor_spread.iloc[0], .01)

    def test_zero_bid_deep_puts_are_counted(self):
        q = self.snapshot.puts.copy()
        q.loc[q.STRIKE.isin([40., 42.]), "P_BID"] = 0
        _, audit, _ = evaluate_snapshot(replace(self.snapshot, puts=q))
        self.assertEqual(audit.deeper_zero_bid.iloc[0], 2)

    def test_invalid_parameters(self):
        for kwargs in [dict(alpha=1), dict(dte_min=200, dte_max=100), dict(basis="last"), dict(fee=-1),
                       dict(max_anchor_spread=0), dict(min_open_interest=-1)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                evaluate_snapshot(self.snapshot, **kwargs)


if __name__ == "__main__":
    unittest.main()
