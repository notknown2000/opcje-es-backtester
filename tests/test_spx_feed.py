"""Yahoo Finance integration tests with an offline yfinance Ticker."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import call, patch

import numpy as np
import pandas as pd
from yfinance.exceptions import YFRateLimitError

from taleb_kurtosis.spx_feed import FeedError, YAHOO_URL, fetch_snapshot, freshness
from taleb_kurtosis.spx_monitor import evaluate_snapshot
from tests.test_power_law import chain


def yahoo_chain(day="2027-04-19", series="SPX", spot=100., observed="2026-10-21T19:45:00Z"):
    q = chain()
    expiry = pd.Timestamp(day).strftime("%y%m%d")
    puts = pd.DataFrame(dict(
        contractSymbol=[f"{series}{expiry}P{int(k * 1000):08d}" for k in q.STRIKE],
        strike=q.STRIKE, bid=q.P_BID, ask=q.P_ASK, impliedVolatility=q.P_IV, openInterest=123,
        lastTradeDate=pd.Timestamp("2025-01-03T19:00Z"),
    ))
    quote = dict(symbol="^SPX", regularMarketTime=int(pd.Timestamp(observed).timestamp()), regularMarketPrice=spot)
    return SimpleNamespace(puts=puts, underlying=quote)


class YahooFeedTests(unittest.TestCase):
    def setUp(self):
        mock = patch("yfinance.Ticker")
        self.factory = mock.start()
        self.addCleanup(mock.stop)
        self.ticker = self.factory.return_value
        self.ticker.options = ("2026-10-21", "2027-04-19", "2027-04-20", "2027-07-16")
        self.ticker.option_chain.return_value = yahoo_chain()

    def test_selects_dates_and_preserves_quote_provenance(self):
        self.ticker.option_chain.side_effect = [
            yahoo_chain(), yahoo_chain(), yahoo_chain("2027-04-20", "SPXW", 100.1, "2026-10-21T19:45:02Z")]
        snapshot = fetch_snapshot()
        self.factory.assert_called_once_with("^SPX")
        self.assertEqual(self.ticker.option_chain.call_args_list, [call(), call("2027-04-19"), call("2027-04-20")])
        self.assertEqual(snapshot.underlying_at, pd.Timestamp("2026-10-21T19:45Z"))
        self.assertIsNone(snapshot.generated_at)
        self.assertFalse(snapshot.warnings)
        self.assertEqual(snapshot.raw_contracts, len(chain()) * 2)
        self.assertTrue(snapshot.puts.open_interest.eq(123).all())
        self.assertTrue(snapshot.puts.P_IV.eq(.2).all())
        atm = snapshot.puts.query("series == 'SPX' and STRIKE == 100").iloc[0]
        self.assertAlmostEqual(atm.P_DELTA, -.472, places=3)
        ranked, audit, _ = evaluate_snapshot(snapshot)
        self.assertFalse(ranked.empty)
        self.assertTrue(ranked.source_url.eq(YAHOO_URL).all())
        self.assertTrue(ranked.delta_method.eq("black_scholes_r0_q0").all())
        self.assertEqual(audit.set_index("series").reference.to_dict(), {"SPX": 100., "SPXW": 100.1})
        self.assertEqual(audit.set_index("series").underlying_at["SPXW"], pd.Timestamp("2026-10-21T19:45:02Z"))
        self.assertTrue(ranked.source_generated_at.isna().all())
        now = pd.Timestamp("2026-10-21T20:00:00Z")
        self.assertTrue(freshness(replace(snapshot, fetched_at=now), now)[0])
        self.assertFalse(freshness(replace(snapshot, fetched_at=now), pd.Timestamp("2026-10-21T20:31:00Z"))[0])

    def test_expiry_selection_uses_new_york_observation_date(self):
        self.ticker.option_chain.return_value = yahoo_chain(observed="2026-10-22T00:01:00Z")
        snapshot = fetch_snapshot(180, 180)
        self.assertEqual(self.ticker.option_chain.call_args_list, [call(), call("2027-04-19")])
        self.assertTrue(evaluate_snapshot(snapshot)[1].dte.eq(180).all())

    def test_rejects_foreign_symbols_calls_mismatched_strikes_and_expiries(self):
        q = self.ticker.option_chain.return_value.puts
        q.loc[0, "contractSymbol"] = "SPY270419P00040000"
        q.loc[1, "contractSymbol"] = "SPX270419C00042000"
        q.loc[2, "contractSymbol"] = "SPX270420P00044000"
        q.loc[3, "strike"] = 100
        snapshot = fetch_snapshot(180, 180)
        self.assertEqual(snapshot.rejected_symbols, 4)
        self.assertEqual(snapshot.puts.STRIKE.min(), 48.)

    def test_failed_or_empty_response_is_explicit(self):
        absent_bids = yahoo_chain()
        absent_bids.puts["bid"] = np.nan
        for bad in (None, SimpleNamespace(puts=None, underlying=None), yahoo_chain(spot=np.nan),
                    yahoo_chain(series="SPY"), yahoo_chain(observed="2026-10-20T19:45:00Z"), absent_bids):
            self.ticker.option_chain.side_effect = [yahoo_chain(), bad]
            with self.subTest(bad=bad), self.assertRaises(FeedError):
                fetch_snapshot(180, 180)
        for key, value in (("regularMarketTime", None), ("symbol", "SPY"), ("regularMarketPrice", -1.)):
            first = yahoo_chain()
            first.underlying[key] = value
            self.ticker.option_chain.side_effect = [first]
            with self.subTest(key=key), self.assertRaises(FeedError):
                fetch_snapshot()

    def test_rate_limit_and_transport_errors_do_not_leak_urls(self):
        self.ticker.option_chain.side_effect = YFRateLimitError()
        with self.assertRaisesRegex(FeedError, "429"):
            fetch_snapshot()
        self.ticker.option_chain.side_effect = TimeoutError("url?crumb=secret")
        with self.assertRaises(FeedError) as error:
            fetch_snapshot()
        self.assertNotIn("secret", str(error.exception))

    def test_absent_expiries_need_no_extra_requests(self):
        with self.assertRaisesRegex(FeedError, "Brak terminów"):
            fetch_snapshot(30, 60)
        self.ticker.option_chain.assert_called_once_with()

    def test_partial_refresh_is_marked_and_stops_on_rate_limit(self):
        self.ticker.option_chain.side_effect = [yahoo_chain(), yahoo_chain(), YFRateLimitError()]
        snapshot = fetch_snapshot(30, 365)
        self.assertEqual(self.ticker.option_chain.call_count, 3)
        self.assertIn("429", snapshot.warnings[0])
        self.assertEqual(snapshot.puts.expiry.nunique(), 1)

    def test_future_or_stale_quote_in_one_expiry_blocks_current_ranking(self):
        now = pd.Timestamp("2026-10-21T20:00:00Z")
        for quote_time in ("2026-10-21T18:59:00Z", "2026-10-21T20:10:00Z"):
            self.ticker.option_chain.side_effect = [
                yahoo_chain(), yahoo_chain(), yahoo_chain("2027-04-20", "SPXW", observed=quote_time)]
            snapshot = replace(fetch_snapshot(), fetched_at=now)
            fresh, message = freshness(snapshot, now)
            self.assertFalse(fresh)
            self.assertEqual(message.startswith("Niespójny"), pd.Timestamp(quote_time) > now)


if __name__ == "__main__":
    unittest.main()
