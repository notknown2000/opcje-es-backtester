import unittest
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from taleb_kurtosis.spx_monitor import FeedError, parse_snapshot
from tests.test_spx_monitor import payload
from tests.test_power_law import inconsistent_mid_chain


class MonitorDashboardTests(unittest.TestCase):
    def setUp(self):
        st.cache_data.clear()
        self.snapshot = parse_snapshot(payload(pd.Timestamp.now(tz="UTC")))

    def app(self):
        return AppTest.from_file(str(Path(__file__).resolve().parents[1] / "taleb_kurtosis/spx_monitor_dashboard.py"), default_timeout=40)

    def assert_clean(self, app):
        self.assertFalse(app.exception, [e.message for e in app.exception])

    def test_ranking_charts_and_filters(self):
        with patch("taleb_kurtosis.spx_monitor.fetch_snapshot", return_value=self.snapshot):
            app = self.app().run()
            self.assert_clean(app)
            self.assertEqual(len(app.get("plotly_chart")), 4)
            spec = json.loads(app.get("plotly_chart")[0].proto.spec)
            self.assertEqual(spec["layout"]["xaxis"]["type"], "category")
            self.assertTrue(len(app.dataframe[0].value))
            self.assertIn("opóźnienie", app.warning[0].value)
            self.assertIn("alpha_implied", app.dataframe[0].value)
            self.assertTrue(any("α lokalne" in m.label for m in app.metric))
            app.get("segmented_control")[2].set_value("Luka α").run()
            self.assert_clean(app)
            spec = json.loads(app.get("plotly_chart")[0].proto.spec)
            self.assertIn("Luka α", spec["layout"]["title"]["text"])
            app.sidebar.selectbox[0].set_value("SPXW").run()
            self.assert_clean(app)
            self.assertTrue(any("Brak wycenionych" in message.value for message in app.info))

    def test_price_basis_and_alpha(self):
        with patch("taleb_kurtosis.spx_monitor.fetch_snapshot", return_value=self.snapshot):
            app = self.app().run()
            before = app.dataframe[0].value.set_index("option").discount
            app.get("segmented_control")[0].set_value("Bid / ask").run()
            self.assert_clean(app)
            after = app.dataframe[0].value.set_index("option").discount
            self.assertTrue((before.sort_index() >= after.sort_index()).all())
            app.number_input[0].set_value(3.5).run()
            self.assert_clean(app)

    def test_scenarios_anchor_and_display_metric(self):
        with patch("taleb_kurtosis.spx_monitor.fetch_snapshot", return_value=self.snapshot) as fetch:
            app = self.app().run()
            self.assert_clean(app)
            self.assertIn('gross_discount', app.dataframe[0].value)
            app.toggle(key='comparison_enabled').set_value(True).run()
            self.assert_clean(app)
            self.assertEqual(len(app.get('plotly_chart')), 5)
            comparison = next(df.value for df in app.dataframe if 'common_contracts' in df.value)
            self.assertEqual(len(comparison), 20)
            app.select_slider[0].set_value(2.5).run()
            self.assert_clean(app)
            self.assertTrue(any('kotwica K' in c.value for c in app.caption))
            app.get('segmented_control')[1].set_value('Po prowizjach').run()
            self.assert_clean(app)
            spec = json.loads(app.get('plotly_chart')[0].proto.spec)
            self.assertIn('po prowizjach', spec['layout']['title']['text'])
            self.assertEqual(fetch.call_count, 1)

    def test_stale_block_and_explicit_historical_view(self):
        old = parse_snapshot(payload("2020-03-16T16:00:00Z"))
        with patch("taleb_kurtosis.spx_monitor.fetch_snapshot", return_value=old):
            app = self.app().run()
            self.assert_clean(app)
            self.assertTrue(app.error)
            self.assertFalse(app.dataframe)
            app.checkbox[0].check().run()
            self.assert_clean(app)
            self.assertTrue(app.dataframe)
            self.assertTrue(any("ARCHIWALNY" in message.value for message in app.warning))

    def test_api_failure_and_last_good_snapshot_label(self):
        with patch("taleb_kurtosis.spx_monitor.fetch_snapshot", side_effect=FeedError("Cboe HTTP 503")):
            app = self.app().run()
            self.assert_clean(app)
            self.assertIn("503", app.error[0].value)
            self.assertFalse(app.dataframe)
        st.cache_data.clear()
        with patch("taleb_kurtosis.spx_monitor.fetch_snapshot", return_value=self.snapshot):
            app.run()
            self.assert_clean(app)
            self.assertTrue(app.dataframe)
        st.cache_data.clear()
        with patch("taleb_kurtosis.spx_monitor.fetch_snapshot", side_effect=FeedError("Cboe HTTP 503")):
            app.run()
            self.assert_clean(app)
            self.assertTrue(any("Ostatni poprawny" in message.value for message in app.warning))
            self.assertTrue(app.dataframe)

    def test_change_dte_does_not_reuse_another_ranges_snapshot_on_failure(self):
        with patch("taleb_kurtosis.spx_monitor.fetch_snapshot",
                   side_effect=[self.snapshot, FeedError("Yahoo Finance HTTP 429")]) as fetch:
            app = self.app().run()
            self.assertTrue(app.dataframe)
            fetch.assert_called_once_with(165, 195)
            app.slider[0].set_range(30, 60).run()
            self.assert_clean(app)
            fetch.assert_called_with(30, 60)
            self.assertFalse(app.dataframe)
            self.assertIn("429", app.error[0].value)

    def test_market_quotes_visible_when_slope_screen_blocks_ranking(self):
        puts = inconsistent_mid_chain().assign(series="SPX", expiry=self.snapshot.puts.expiry.iloc[0],
                                               option=["deep", "anchor", "higher", "atm"], open_interest=42)
        snapshot = replace(self.snapshot, puts=puts, source="Yahoo Finance", generated_at=None,
                           delta_method="black_scholes_r0_q0", warnings=("Pominięto termin",))
        with patch("taleb_kurtosis.spx_monitor.fetch_snapshot", return_value=snapshot):
            app = self.app().run()
            self.assert_clean(app)
            self.assertIn("Yahoo Finance", app.warning[0].value)
            self.assertTrue(any("Niepełne" in w.value for w in app.warning))
            self.assertTrue(any("deltę" in c.value for c in app.caption))
            self.assertTrue(any("nachylenie" in msg.value for msg in app.info))
            self.assertEqual(len(app.dataframe[0].value), len(puts))
            self.assertNotIn("model_price", app.dataframe[0].value)
            self.assertIn("P_BID", app.dataframe[0].value)
            self.assertEqual(len(app.get("plotly_chart")), 1)


if __name__ == "__main__":
    unittest.main()
