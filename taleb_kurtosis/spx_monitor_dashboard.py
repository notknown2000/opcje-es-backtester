"""Standalone delayed SPX tail monitor; no order or account access."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from taleb_kurtosis.spx_feed import YAHOO_URL
from taleb_kurtosis.spx_monitor import (
    ABOVE, AT, BELOW, COMPARISON_ALPHAS, COMPARISON_ANCHORS, DEFAULT_ANCHOR_SPREAD, MODEL_VERSION,
    REFRESH_SECONDS, SENSITIVITY_ALPHAS, FeedError, compare_snapshot, evaluate_snapshot, fetch_snapshot, freshness,
    preview_unranked,
)

GREEN, RED, TEAL, GREY = "#087f4f", "#b42338", "#007c91", "#767676"
DIVERGING = [[0, RED], [.5, "#ffffff"], [1, GREEN]]
SIGMA_EDGES = [2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 10, 12, np.inf]
SIGMA_LABELS = ["2.5-3", "3-3.5", "3.5-4", "4-4.5", "4.5-5", "5-6", "6-7", "7-8", "8-10", "10-12", "12+"]
MAP_EDGE, MAP_GAP = "log(model / cena)", "Luka α"
PRICE_BASES = {"Auto": "auto", "Mid / mid": "mid", "Bid / ask": "bid_ask"}


@st.cache_data(ttl=REFRESH_SECONDS, max_entries=16, show_spinner=False)
def get_snapshot(dte_range):
    try:
        return fetch_snapshot(*dte_range), None
    except FeedError as exc:
        return None, str(exc)


@st.cache_data(ttl=REFRESH_SECONDS, max_entries=16, show_spinner=False)
def get_evaluation(snapshot, dte_range, alpha, fee, spread, basis, anchor_sigma, screens):
    return evaluate_snapshot(snapshot, *dte_range, alpha, fee, spread, basis, anchor_sigma, **dict(screens))


@st.cache_data(ttl=REFRESH_SECONDS, max_entries=8, show_spinner=False)
def get_comparison(snapshot, dte_range, fee, spread, basis, sigma_range, screens):
    return compare_snapshot(snapshot, *dte_range, fee, spread, basis, *sigma_range, **dict(screens))


def select_evaluation(snapshot, dte_range, alpha, fee, spread, requested, anchor_sigma, screens, series, sigma_range):
    """Choose one validated basis for the entire view, before filtering by valuation sign."""
    def evaluate(basis):
        ranked, audit, smiles = get_evaluation(snapshot, tuple(dte_range), alpha, fee, spread, basis,
                                              anchor_sigma, tuple(screens))
        if series != "Wszystkie":
            ranked, audit, smiles = (q[q.series.eq(series)] if not q.empty else q for q in (ranked, audit, smiles))
        if not ranked.empty:
            ranked = ranked[ranked.sigma.between(*sigma_range)]
        return ranked, audit, smiles

    basis = "mid" if requested == "auto" else requested
    ranked, audit, smiles = evaluate(basis)
    if requested == "auto" and ranked.empty and not audit.empty:
        bid_ranked, bid_audit, bid_smiles = evaluate("bid_ask")
        # Both evaluations use exactly the same snapshot. Keep the primary audit
        # if neither basis passes, and expose both reasons in Jakość danych.
        if not bid_ranked.empty:
            basis = "bid_ask"
            ranked, smiles = bid_ranked, bid_smiles
            audit = bid_audit.merge(audit[["series", "expiry", "reason"]].rename(columns={"reason": "mid_reason"}),
                                    on=["series", "expiry"], validate="one_to_one")
        else:
            audit = audit.merge(bid_audit[["series", "expiry", "reason"]].rename(columns={"reason": "bid_ask_reason"}),
                                on=["series", "expiry"], validate="one_to_one")
    return basis, ranked, audit, smiles


def rejection_summary(reasons):
    labels = {
        "anchor_slope_bound": "niespójne nachylenie w kotwicy",
        "no_liquid_anchor": "brak płynnej kotwicy",
        "wide_anchor_spread": "zbyt duży spread kotwicy",
        "invalid_atm": "brak poprawnego kwotowania ATM",
        "invalid_chain": "brak poprawnych kwotowań",
        "no_deeper_quotes": "brak kwotowań poniżej kotwicy",
        "no_quotes_beyond_anchor": "brak kontraktów po filtrach jakości",
        "ok": "kontrakty poza zakresem sigma",
    }
    return " · ".join(f"{labels.get(code, code)} ({n})" for code, n in reasons.value_counts().items())


def chart_style(fig, title, height=390):
    fig.update_layout(title=title, height=height, margin=dict(l=20, r=20, t=55, b=45),
                      paper_bgcolor="white", plot_bgcolor="white", font=dict(color="#25282b", size=12),
                      legend=dict(orientation="h", y=-.2), hovermode="closest")
    fig.update_xaxes(gridcolor="#eeeeee", zeroline=False)
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False)
    return fig


def metric_title(edge_column):
    return "brutto" if edge_column == "gross_log_edge" else "po prowizjach"


def discount_map(q, edge_column="gross_log_edge", map_metric=MAP_EDGE):
    """Median per sigma bin and chain; log ratio is symmetric (+/-0.5 = x1.65 either way)."""
    gap = map_metric == MAP_GAP
    column = "alpha_gap" if gap else edge_column
    q = q.assign(sigma_bin=pd.cut(q.sigma, SIGMA_EDGES, labels=SIGMA_LABELS, right=False),
                 chain=q.series + " / " + q.expiry.dt.strftime("%d.%m.%y") + "<br>" + q.dte.astype(str) + " DTE")
    grid = q.pivot_table(index="chain", columns="sigma_bin", values=column, aggfunc="median", observed=True)
    grid = grid.reindex(columns=SIGMA_LABELS).sort_index()
    counts = q.pivot_table(index="chain", columns="sigma_bin", values="STRIKE", aggfunc="size", observed=True)
    counts = counts.reindex(index=grid.index, columns=SIGMA_LABELS).fillna(0).astype(int)
    z = grid.to_numpy() * (1 if gap else 100)
    text = [[("" if not np.isfinite(v) else (f"{v:+.2f}" if gap else f"{v:+.0f}") + f"<br>n={n}")
             for v, n in zip(row, nrow)] for row, nrow in zip(z, counts.to_numpy())]
    limit, unit = (1., "α") if gap else (50., "log-pkt %")
    fig = go.Figure(go.Heatmap(x=SIGMA_LABELS, y=grid.index, z=z, customdata=counts.to_numpy(), text=text,
                               texttemplate="%{text}", textfont_size=10,
                               colorscale=DIVERGING, zmin=-limit, zmax=limit, hoverongaps=False, xgap=2, ygap=2,
                               colorbar=dict(title=unit, thickness=12),
                               hovertemplate="%{y}<br>%{x} sigma<br>Mediana: %{z:.2f}<br>Kontrakty: %{customdata}"
                                             "<extra></extra>"))
    fig.update_xaxes(title="Sigma z ATM IV", type="category", categoryorder="array", categoryarray=SIGMA_LABELS,
                     tickangle=-45, tickfont_size=10)
    fig.update_yaxes(type="category", tickfont_size=10)
    if gap:
        title = "Luka α w ogonie"
    else:
        title = f"log(model / cena) × 100, {metric_title(edge_column)}"
    return chart_style(fig, title, max(300, 120 + 55 * len(grid)))


def render_comparison(snapshot, dte_range, fee, spread, basis, sigma_range, series, edge_column, screens):
    if not st.toggle("Porównanie kotwic i alf", value=False, key="comparison_enabled"):
        return
    with st.spinner("Obliczanie wariantów..."):
        comparison = get_comparison(snapshot, dte_range, fee, spread, basis, sigma_range, screens)
    if series != "Wszystkie" and not comparison.empty:
        comparison = comparison[comparison.series.eq(series)]
    if comparison.empty:
        st.info("Brak łańcuchów w wybranym zakresie.")
        return
    choices = comparison[["series", "expiry"]].drop_duplicates().sort_values(["expiry", "series"])
    chosen = st.selectbox("Seria / wygasanie", list(zip(choices.series, choices.expiry)),
                          format_func=lambda x: f"{x[0]} / {x[1]:%Y-%m-%d}", key="comparison_chain")
    q = comparison[comparison.series.eq(chosen[0]) & comparison.expiry.eq(chosen[1])]
    row = q.iloc[0]
    st.caption(f"Wspólne kontrakty: {row.common_contracts} | poprawne warianty: "
               f"{row.valid_scenarios}/{row.total_scenarios} | {row.dte} DTE | "
               f"zakres {sigma_range[0]:g}-{sigma_range[1]:g} sigma")
    column = "median_" + edge_column
    grid = q.pivot(index="anchor_target", columns="alpha", values=column).reindex(
        index=COMPARISON_ANCHORS, columns=COMPARISON_ALPHAS)
    if grid.notna().any().any():
        fig = go.Figure(go.Heatmap(
            x=[f"{v:g}" for v in grid.columns], y=[f"{v:g}" for v in grid.index],
            z=grid.to_numpy() * 100, colorscale=DIVERGING,
            zmin=-50, zmax=50, hoverongaps=False, xgap=2, ygap=2,
            colorbar=dict(title="log-pkt %", thickness=12),
            hovertemplate="Alpha %{x}<br>Kotwica %{y} sigma<br>Mediana %{z:.2f}<extra></extra>"))
        fig.update_xaxes(title="Alpha", type="category")
        fig.update_yaxes(title="Kotwica / sigma ATM IV", type="category")
        st.plotly_chart(chart_style(fig, f"Warianty / log(model / cena), {metric_title(edge_column)}", 360),
                        width="stretch", config={"displayModeBar": False})
    else:
        st.info("Brak wspólnych kontraktów lub poprawnych wycen dla tego łańcucha.")
    st.dataframe(q[["anchor_target", "alpha", "anchor_sigma", "anchor_strike", "anchor_mid", "alpha_local",
                    "common_contracts", "median_gross_log_edge", "median_net_log_edge",
                    "median_gross_discount", "median_net_discount", "reason"]],
                 hide_index=True, width="stretch", column_config={
                     **{c: st.column_config.NumberColumn(label, format="%.3f") for c, label in [
                         ("median_gross_log_edge", "log brutto"), ("median_net_log_edge", "log po prowizjach"),
                         ("alpha_local", "α lokalne")]},
                     **{c: st.column_config.NumberColumn(label, format="percent") for c, label in [
                         ("median_gross_discount", "Dyskonto brutto"), ("median_net_discount", "Dyskonto netto")]}})
    st.download_button("CSV wariantów", comparison.to_csv(index=False), "spx_tail_scenarios.csv",
                       icon=":material/download:")


def price_figure(q):
    q = q.sort_values("STRIKE")
    prices = go.Figure()
    for col, label, color in [("P_BID", "Bid", "#858585"), ("P_ASK", "Ask", RED),
                              ("mid", "Mid", TEAL), ("model_price", "Model", GREEN)]:
        prices.add_scatter(x=q.STRIKE, y=q[col], mode="lines+markers", name=label,
                           line=dict(color=color, width=2), marker_size=4)
    prices.update_yaxes(type="log", title="Punkty indeksowe / log")
    prices.update_xaxes(title="Strike")
    return chart_style(prices, "Cena rynkowa i model")


def alpha_figure(q, alpha):
    """Implied exponent per strike, bid/ask band, near-tail (anchor) exponent and the assumed alpha."""
    q = q.sort_values("sigma")
    fig = go.Figure()
    upper = (q.alpha_implied_high - q.alpha_implied).clip(lower=0)
    lower = (q.alpha_implied - q.alpha_implied_low).clip(lower=0)
    fig.add_scatter(x=q.sigma, y=q.alpha_implied, mode="markers+lines", name="α implikowane",
                    line=dict(color=TEAL, width=2), marker_size=5, customdata=q.STRIKE,
                    error_y=dict(type="data", array=upper, arrayminus=lower, color="#9ccfd8", thickness=1),
                    hovertemplate="%{x:.2f} sigma<br>α %{y:.2f}<br>Strike %{customdata}<extra></extra>")
    local = q.alpha_local.iloc[0]
    if np.isfinite(local):
        fig.add_hline(y=local, line_dash="dash", line_color=GREEN,
                      annotation_text=f"α lokalne {local:.2f}", annotation_position="top left")
    fig.add_hline(y=alpha, line_dash="dot", line_color=GREY,
                  annotation_text=f"α założone {alpha:g}", annotation_position="bottom left")
    fig.update_xaxes(title="Sigma z ATM IV")
    fig.update_yaxes(title="α (wykładnik funkcji przeżycia)")
    return chart_style(fig, "α implikowane przez cenę vs α lokalne w kotwicy")


def smile_figure(smile, anchor=None):
    smile = smile[smile.eligible_quote & smile.sigma.between(-.5, 12)].sort_values("sigma")
    iv = go.Figure(go.Scatter(x=smile.sigma, y=smile.P_IV * 100, mode="lines+markers",
                              line=dict(color=TEAL), marker_size=4, customdata=smile.STRIKE,
                              hovertemplate="%{x:.2f} sigma<br>IV %{y:.2f}%<br>Strike %{customdata}<extra></extra>"))
    if anchor is not None:
        iv.add_vline(x=anchor, line_dash="dash", line_color=GREY)
    iv.update_xaxes(title="Sigma z ATM IV")
    iv.update_yaxes(title="IV (%)")
    return chart_style(iv, "Uśmiech IV / puty")


def show_unranked_quotes(snapshot, audit, requested, preview):
    """Keep the received market quotes visible when model screens reject the chain."""
    if audit.empty:
        st.info("Brak wycenionych kontraktów. Sprawdź serię i zakres dni do wygaśnięcia.")
        return
    if requested == "auto":
        st.info(f"Brak kontraktów w rankingu. Mid / mid — {rejection_summary(audit.reason)}. "
                f"Bid / ask — {rejection_summary(audit.bid_ask_reason)}.")
    else:
        st.info(f"Brak kontraktów w rankingu. Powody odrzucenia — {rejection_summary(audit.reason)}. "
                "Wybierz Auto w polu Ceny, aby sprawdzić obie metody.")
    if not preview.empty:
        row = audit.iloc[0]
        method = "Mid / mid" if row.basis == "mid" else "Bid / ask"
        st.warning(f"**Wycena scenariuszowa poza rankingiem** · {method} · α = {row.alpha:g} · "
                   f"{len(preview):,} kontraktów. W kotwicy cena modelowa rośnie szybciej niż wynika "
                   "z kwotowania kolejnego strike’u. Tych cen nie używamy do oceny dyskonta.")
        market = "mid" if row.basis == "mid" else "P_ASK"
        columns = ["option", "STRIKE", market, "preview_price", "sigma", "dte", "anchor_strike",
                   "model_slope", "market_slope"]
        st.dataframe(preview.sort_values(["expiry", "series", "sigma"])[columns],
                     hide_index=True, width="stretch", column_config={
                         "option": "Kontrakt", "STRIKE": "Strike", "mid": "Mid", "P_ASK": "Ask", "dte": "DTE",
                         "anchor_strike": "Kotwica K", "sigma": st.column_config.NumberColumn("Sigma", format="%.2f"),
                         "preview_price": st.column_config.NumberColumn("Scenariusz (pkt)", format="%.3f"),
                         "model_slope": st.column_config.NumberColumn("Nachylenie modelu", format="%.4f"),
                         "market_slope": st.column_config.NumberColumn("Nachylenie rynku", format="%.4f")})
        with st.expander("Wszystkie kwotowania"):
            show_market_quotes(snapshot, audit)
    else:
        show_market_quotes(snapshot, audit)


def show_market_quotes(snapshot, audit):
    quotes = snapshot.puts.merge(audit[["series", "expiry", "dte"]], on=["series", "expiry"])
    quotes = quotes.assign(distance=(quotes.STRIKE - snapshot.spot).abs()).sort_values(["distance", "expiry"])
    st.caption(f"Kwotowania rynkowe · {len(quotes):,} putów · od najbliższych poziomowi SPX")
    st.dataframe(quotes[["option", "expiry", "dte", "STRIKE", "P_BID", "P_ASK", "P_IV", "open_interest"]],
                 hide_index=True, width="stretch", column_config={
                     "option": "Kontrakt", "expiry": st.column_config.DateColumn("Wygasanie"), "dte": "DTE",
                     "STRIKE": "Strike", "P_BID": "Bid", "P_ASK": "Ask", "open_interest": "Open interest",
                     "P_IV": st.column_config.NumberColumn("IV puta", format="percent")})


def render_snapshot(snapshot, dte_range, alpha, fee, spread, basis, series, sigma_range, status, allow_stale,
                    anchor_sigma=3., metric="gross_discount", map_metric=MAP_EDGE, screens=()):
    edge_column = "gross_log_edge" if metric == "gross_discount" else "net_log_edge"
    now = pd.Timestamp.now(tz="UTC")
    fresh, message = freshness(snapshot, now)
    st.warning(f"{snapshot.source} / opóźnienie ok. 15 min / wycena orientacyjna. Brak czasu aktualizacji każdego bid/ask.")
    for warning in snapshot.warnings:
        st.warning(f"Niepełne dane. {warning}")
    st.caption(f"SPX UTC: {snapshot.underlying_at:%Y-%m-%d %H:%M:%S} | "
               f"Pobrano UTC: {snapshot.fetched_at:%Y-%m-%d %H:%M:%S}")
    if snapshot.delta_method == "black_scholes_r0_q0":
        st.caption("Yahoo Finance podaje bid, ask i IV. Do filtrów jakości szacujemy deltę ze wzoru "
                   "Blacka–Scholesa przy zerowej stopie procentowej i dywidendzie.")
    if not fresh:
        st.error(message)
        if not allow_stale or message.startswith("Niespójny"):
            return
        st.warning("ARCHIWALNY SNAPSHOT: ranking dotyczy daty danych, nie bieżącego rynku.")
    requested = basis
    basis, ranked, audit, smiles = select_evaluation(
        snapshot, dte_range, alpha, fee, spread, requested, anchor_sigma, screens, series, sigma_range)
    if requested == "auto" and basis == "bid_ask":
        st.info(f"**Auto · Bid / ask** · {len(ranked):,} wycen. "
                "Kotwicą jest bid, a ceną porównawczą ask puta. "
                f"Powody odrzucenia serii w Mid / mid — {rejection_summary(audit.mid_reason)}.")
    elif not ranked.empty:
        method = "Mid / mid" if basis == "mid" else "Bid / ask"
        st.caption(f"{'Auto · ' if requested == 'auto' else ''}{method} · {len(ranked):,} wycenionych kontraktów")
    if not fresh and not ranked.empty:
        ranked = ranked.assign(data_type="historical_snapshot")
    if not ranked.empty:
        ranked = ranked.assign(valuation=np.where(ranked[metric] > 0, BELOW, ABOVE), displayed_metric=metric,
                               requested_basis=requested)
        ranked.loc[ranked[metric].abs() < 1e-10, "valuation"] = AT
        ranked = ranked.sort_values(edge_column, ascending=False)
    displayed = ranked.drop_duplicates(["series", "expiry"]) if not ranked.empty else ranked
    local = displayed.alpha_local.median() if not displayed.empty else np.nan
    a, b, c, d, e = st.columns(5)
    a.metric("SPX", f"{snapshot.spot:,.2f}")
    b.metric("Serie w rankingu", f"{len(displayed)} / {len(audit)}")
    c.metric("α lokalne (mediana)", f"{local:.2f}" if np.isfinite(local) else "–",
             help="Wykładnik implikowany przez nachylenie cen putów w kotwicy (cena digitala). Bez ekstrapolacji.")
    d.metric("Poniżej modelu", str(int(ranked.valuation.eq(BELOW).sum())) if not ranked.empty else "0")
    e.metric("Powyżej modelu", str(int(ranked.valuation.eq(ABOVE).sum())) if not ranked.empty else "0")
    st.caption("log(model / cena): +0.10 ≈ cena 10% poniżej modelu, symetrycznie w obie strony. Luka α > 0: daleki "
               "strike wyceniony cieńszym ogonem niż wynika z kotwicy. Wycena względna, nie prognoza zysku; "
               "mid nie gwarantuje wykonania. Sygnał nie ma potwierdzonej wartości predykcyjnej.")
    ranking, curves, variants, diagnostics = st.tabs(["Wycena", "Łańcuch i α", "Warianty", "Jakość danych"])
    with ranking:
        if ranked.empty:
            limits = dict(screens)
            preview = preview_unranked(smiles, audit, sigma_range, limits.get("exclude_tick_floor", True),
                                       limits.get("min_open_interest", 0.))
            show_unranked_quotes(snapshot, audit, requested, preview)
        else:
            st.plotly_chart(discount_map(ranked, edge_column, map_metric), width="stretch",
                            config={"displayModeBar": False})
            selected = ranked if status == "Wszystkie" else ranked[ranked.valuation.eq(status)]
            market = "mid" if basis == "mid" else "P_ASK"
            columns = ["option", "STRIKE", market, "model_price", metric, "sigma", "dte", "expiry", "series",
                       "P_BID", "P_ASK" if basis == "mid" else "mid", edge_column,
                       "discount" if metric == "gross_discount" else "gross_discount", "alpha_implied",
                       "alpha_implied_low", "alpha_implied_high", "alpha_gap", "relative_spread", "tick_floor",
                       "valuation", "P_IV", "open_interest", "cost_usd"]
            table = selected[columns].copy()
            signed = [edge_column, "gross_discount", "discount", "alpha_gap"]
            styles = table.style.map(lambda v: f"color: {GREEN if v > 0 else RED if v < 0 else '#555'}", subset=signed)
            config = {col: st.column_config.NumberColumn(label, format="percent") for col, label in [
                ("gross_discount", "Dyskonto brutto"), ("discount", "Dyskonto netto"),
                ("relative_spread", "Spread / mid"), ("P_IV", "IV puta")]}
            config.update({col: st.column_config.NumberColumn(label, format="%.2f") for col, label in [
                ("alpha_implied", "α impl."), ("alpha_implied_low", "α min (ask)"),
                ("alpha_implied_high", "α max (bid)"), ("alpha_gap", "Luka α"), ("sigma", "Sigma")]})
            config.update({"expiry": st.column_config.DateColumn("Wygasanie"), "STRIKE": "Strike",
                           "P_BID": "Bid", "P_ASK": "Ask", "mid": "Mid", "option": "Kontrakt",
                           edge_column: st.column_config.NumberColumn(f"log(model/cena) {metric_title(edge_column)}",
                                                                      format="%.3f"),
                           "model_price": st.column_config.NumberColumn("Model (pkt)", format="%.3f"),
                           "tick_floor": "Podłoga ticka", "cost_usd": "Koszt + 2 prowizje (USD)"})
            st.dataframe(styles, hide_index=True, width="stretch", column_config=config, height=410)
            st.download_button("CSV", selected.to_csv(index=False), "spx_tail_valuation.csv", icon=":material/download:")
    with curves:
        if ranked.empty:
            st.info("Brak serii w rankingu. Poniżej dostępne krzywe IV." if not smiles.empty
                    else "Brak łańcuchów z poprawną zmiennością ATM.")
            if not smiles.empty:
                for (root, expiry), smile in smiles.groupby(["series", "expiry"]):
                    st.caption(f"{root} / {expiry:%Y-%m-%d} / ATM IV {smile.atm_iv.iloc[0]:.2%}")
                    st.plotly_chart(smile_figure(smile), width="stretch", config={"displayModeBar": False},
                                    key=f"iv_{root}_{expiry:%Y%m%d}")
        else:
            choices = ranked[["series", "expiry", "dte"]].drop_duplicates().sort_values(["expiry", "series"])
            keys = list(zip(choices.series, choices.expiry))
            chosen = st.selectbox("Seria / wygasanie", keys, format_func=lambda x: f"{x[0]} / {x[1]:%Y-%m-%d}")
            q = ranked[ranked.series.eq(chosen[0]) & ranked.expiry.eq(chosen[1])]
            full = smiles[smiles.series.eq(chosen[0]) & smiles.expiry.eq(chosen[1])]
            row = q.iloc[0]
            local_text = f"{row.alpha_local:.2f}" if np.isfinite(row.alpha_local) else "brak"
            st.caption(f"ATM IV {row.atm_iv:.2%} | {row.dte} DTE | kotwica K {row.anchor_strike:g} / "
                       f"{row.anchor_sigma:.3f} sigma / mid {row.anchor_mid:.3f} pkt / spread {row.anchor_spread:.1%} | "
                       f"alpha {alpha:g} | α lokalne {local_text}")
            for fig in (price_figure(q), alpha_figure(q, alpha), smile_figure(full, row.anchor_sigma)):
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            prefix = "gross" if edge_column == "gross_log_edge" else "net"
            names = [f"{prefix}_log_edge_alpha_{a:g}" for a in SENSITIVITY_ALPHAS]
            st.caption(f"Wrażliwość log(model / cena), {metric_title(edge_column)}, przy stałej kotwicy.")
            st.dataframe(q[["option", "sigma", "alpha_implied", *names]], hide_index=True, width="stretch",
                         column_config={**{n: st.column_config.NumberColumn(f"Alpha {a:g}", format="%.3f")
                                           for n, a in zip(names, SENSITIVITY_ALPHAS)},
                                        "alpha_implied": st.column_config.NumberColumn("α impl.", format="%.2f")})
    with variants:
        render_comparison(snapshot, dte_range, fee, spread, basis, sigma_range, series, edge_column, screens)
    with diagnostics:
        st.dataframe(audit, hide_index=True, width="stretch")
        if not audit.empty:
            st.caption(f"Puty głębiej niż kotwica z bid = 0 (odrzucone; zwykle najtańsze, więc ranking jest "
                       f"obciążony selekcją): {int(audit.deeper_zero_bid.sum())} | na podłodze ticka: "
                       f"{int(audit.tick_floor_quotes.sum())} (wykluczone: {int(audit.tick_floor_excluded.sum())}) | "
                       f"odrzucone przez open interest: {int(audit.open_interest_excluded.sum())}")
        st.caption(f"Kontrakty w feedzie: {snapshot.raw_contracts:,} | puty SPX/SPXW: {len(snapshot.puts):,} | "
                   f"Niepoprawne identyfikatory: {snapshot.rejected_symbols}")
        st.caption(f"SPX i SPXW osobno. Kotwica {anchor_sigma:g} sigma +/- 0.25, spread kotwicy ograniczony; "
                   "kontrola nachylenia i połączenia krzywych zgodna z wybranymi cenami. "
                   "Częściowe ograniczenia przy zerowej stopie, nie pełny test arbitrażu. Spot zamiast forwardu.")
        st.caption("Sigma = log(S/K) / (ATM IV * sqrt(DTE/365)). α lokalne: nachylenie z sąsiednich midów w kotwicy. "
                   "α implikowane: wykładnik, przy którym kernel odtwarza cenę względem kotwicy; pasmo z bid/ask. "
                   "Dni do wygaśnięcia liczone od daty obserwacji SPX w Nowym Jorku.")
        st.link_button(f"{snapshot.source} / SPX", snapshot.source_url, icon=":material/open_in_new:")
        st.link_button("Model / artykuł", "https://arxiv.org/abs/1908.02347", icon=":material/article:")
        st.caption(f"Model: {MODEL_VERSION}")


def main():
    st.set_page_config(page_title="SPX / Tail Monitor", page_icon=":material/query_stats:", layout="wide")
    st.markdown("""<style>
    .block-container {max-width:1500px;padding-top:4.5rem;}
    h1 {font-size:1.8rem !important;letter-spacing:0 !important;}
    h2,h3,p,span,label {letter-spacing:0 !important;}
    [data-testid="stMetricValue"] {font-size:1.65rem;}
    @media(max-width:600px) { .block-container {padding:4.5rem 1rem 1rem;} }
    </style>""", unsafe_allow_html=True)
    st.title("SPX / Tail Monitor")
    st.caption("PUT / POWER LAW / BENCHMARK: KOTWICA 3 SIGMA, ALPHA 3 / DIAGNOSTYKA α IMPLIKOWANEGO")
    with st.sidebar:
        st.subheader("Rynek i wycena")
        st.caption("Yahoo Finance / SPX + SPXW / opóźnione")
        dte = st.slider("Dni do wygaśnięcia", 30, 365, (165, 195), step=1)
        series = st.selectbox("Seria", ["Wszystkie", "SPX", "SPXW"])
        basis_label = st.segmented_control("Ceny", list(PRICE_BASES), default="Auto",
                                           help="Auto sprawdza Mid / mid. Jeśli nie ma wycen dla wybranej serii "
                                                "i zakresu sigma, sprawdza Bid / ask na tych samych danych.")
        metric_label = st.segmented_control("Dyskonto", ["Brutto", "Po prowizjach"], default="Brutto")
        map_metric = st.segmented_control("Mapa", [MAP_EDGE, MAP_GAP], default=MAP_EDGE) or MAP_EDGE
        anchor = st.select_slider("Kotwica / sigma ATM IV", options=list(COMPARISON_ANCHORS), value=3.)
        alpha = st.number_input("Alpha", min_value=1.1, max_value=6., value=3., step=.25)
        fee = st.number_input("Prowizja / kontrakt / strona (USD)", min_value=0., max_value=20., value=1., step=.25)
        spread = st.slider("Maks. spread / mid (%)", 5, 100, 50, step=5) / 100
        anchor_spread = st.slider("Maks. spread kotwicy (%)", 5, 50, int(DEFAULT_ANCHOR_SPREAD * 100), step=5,
                                  help="Spread kotwicy przenosi się 1:1 na wszystkie wyceny w łańcuchu.") / 100
        min_oi = st.number_input("Min. open interest", min_value=0, max_value=100000, value=0, step=10)
        exclude_floor = st.toggle("Wyklucz podłogę ticka (bid ≤ 0.05 lub ask ≤ 0.10)", value=True)
        sigma = st.slider("Sigma / ranking", 2.5, 15., (3., 12.), step=.5)
        status = st.selectbox("Wycena / tabela", ["Wszystkie", BELOW, ABOVE])
        auto = st.toggle("Automatyczne odświeżanie", value=True)
        allow_stale = st.checkbox("Podgląd nieaktualnego snapshotu", value=False)
        st.button("", icon=":material/refresh:", help="Odśwież widok. Wspólny cache API: 5 minut.")
        st.caption("Odświeżanie co 5 minut dla wybranego zakresu dni. Tylko odczyt, bez zleceń.")
    screens = (("max_anchor_spread", anchor_spread), ("exclude_tick_floor", exclude_floor),
               ("min_open_interest", float(min_oi)))

    @st.fragment(run_every=60 if auto else None)
    def panel():
        with st.spinner("Pobieranie opcji SPX z Yahoo Finance..."):
            snapshot, error = get_snapshot(tuple(dte))
        if snapshot is not None:
            st.session_state["last_spx_snapshot"] = snapshot
            st.session_state["last_spx_range"] = tuple(dte)
        else:
            st.error(error)
            if st.session_state.get("last_spx_range") == tuple(dte):
                snapshot = st.session_state.get("last_spx_snapshot")
            if snapshot is not None:
                st.warning("Ostatni poprawny snapshot; odświeżenie API nie powiodło się.")
        if snapshot is None:
            st.info("Brak danych rynkowych. Nie podstawiono danych historycznych ani syntetycznych.")
            st.link_button("Opcje SPX w Yahoo Finance", YAHOO_URL)
            return
        render_snapshot(snapshot, dte, alpha, fee, spread, PRICE_BASES[basis_label or "Auto"],
                        series, sigma, status, allow_stale, anchor,
                        "gross_discount" if metric_label == "Brutto" else "discount", map_metric, screens)
    panel()


if __name__ == "__main__":
    main()
