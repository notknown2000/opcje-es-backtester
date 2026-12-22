"""Streamlit Community Cloud entry point: the delayed SPX tail monitor.

Set this file as "Main file path" when deploying. Local equivalent:
    streamlit run streamlit_app.py
"""
from taleb_kurtosis.spx_monitor_dashboard import main

main()
