"""Offline browser fixture: streamlit run tests/spx_monitor_fixture_app.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from taleb_kurtosis import spx_monitor_dashboard as dashboard
from taleb_kurtosis.spx_monitor import parse_snapshot
from tests.test_spx_monitor import payload


def fixture_snapshot(dte_min, dte_max):
    return parse_snapshot(payload(pd.Timestamp.now(tz="UTC")))


dashboard.fetch_snapshot = fixture_snapshot
st.warning("DANE SYNTETYCZNE / TEST INTERFEJSU / BRAK NOTOWAŃ RYNKOWYCH")
dashboard.main()
