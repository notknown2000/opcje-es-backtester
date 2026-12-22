"""Delayed SPX/SPXW quotes and normalization for the read-only monitor."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

YAHOO_URL = "https://finance.yahoo.com/quote/%5ESPX/options/"
NEW_YORK = "America/New_York"


class FeedError(ValueError):
    pass


@dataclass
class Snapshot:
    puts: pd.DataFrame
    spot: float
    generated_at: pd.Timestamp | None
    underlying_at: pd.Timestamp
    fetched_at: pd.Timestamp
    raw_contracts: int
    rejected_symbols: int
    source: str = "Cboe"
    source_url: str = "https://www.cboe.com/delayed_quotes/spx/quote_table/"
    delta_method: str = "provider"
    warnings: tuple[str, ...] = ()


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
    """Read an existing Cboe-format snapshot (also used by offline fixtures)."""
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
    puts, rejected = _normalize_puts(q)
    puts["P_DELTA"] = pd.to_numeric(puts.delta, errors="coerce")
    # Snapshot envelope uses UTC; underlying last_trade_time uses New York local time.
    # Neither timestamp certifies freshness of the individual option bid/ask.
    return Snapshot(
        puts, spot, timestamp(payload.get("timestamp"), "UTC"),
        timestamp(data.get("last_trade_time"), "America/New_York"),
        timestamp(fetched_at if fetched_at is not None else pd.Timestamp.now(tz="UTC"), "UTC"),
        len(options), rejected,
    )


def _normalize_puts(q, expiry=None):
    # OCC identifiers keep AM SPX and PM SPXW series separate, even on the same date.
    parts = q.option.astype(str).str.extract(
        r"^(?P<series>SPXW?)(?P<date>\d{6})(?P<side>[CP])(?P<strike>\d{8})$"
    )
    parts["expiry"] = pd.to_datetime("20" + parts.date, format="%Y%m%d", errors="coerce")
    valid = parts.expiry.notna() & parts.series.notna()
    if expiry is not None:
        strike = pd.to_numeric(parts.strike, errors="coerce") / 1000
        valid &= (parts.expiry.eq(pd.Timestamp(expiry)) & parts.side.eq("P")
                  & strike.eq(pd.to_numeric(q.strike, errors="coerce")))
    puts = q.loc[valid & parts.side.eq("P")].copy()
    if puts.empty:
        raise FeedError("Brak poprawnych putów SPX/SPXW.")
    puts["series"] = parts.loc[puts.index, "series"]
    puts["expiry"] = parts.loc[puts.index, "expiry"]
    puts["STRIKE"] = pd.to_numeric(parts.loc[puts.index, "strike"]) / 1000
    for source, target in [("bid", "P_BID"), ("ask", "P_ASK"), ("iv", "P_IV")]:
        puts[target] = pd.to_numeric(puts[source], errors="coerce")
    for column in ["volume", "open_interest", "bid_size", "ask_size"]:
        puts[column] = pd.to_numeric(puts.get(column, np.nan), errors="coerce")
    return puts.reset_index(drop=True), int((~valid).sum())


def freshness(snapshot, now=None):
    now = timestamp(now if now is not None else pd.Timestamp.now(tz="UTC"), "UTC")
    # Yahoo has no generation timestamp. Age the download and the market observation
    # independently so a new download can never make a stale index look current.
    as_of = snapshot.generated_at if snapshot.generated_at is not None else snapshot.fetched_at
    generation_age = (now - as_of).total_seconds()
    spot_age = (now - snapshot.underlying_at).total_seconds()
    latest = snapshot.underlying_at
    if "underlying_at" in snapshot.puts:
        latest = max(latest, snapshot.puts.underlying_at.max())
    if generation_age < -60 or (latest - min(now, as_of)).total_seconds() > 60:
        return False, "Niespójny czas danych; ranking zablokowany."
    if generation_age > 1800 or spot_age > 3600:
        return False, ("Notowania są nieaktualne. Aby zobaczyć dane z ostatniej obserwacji, "
                       "włącz „Podgląd nieaktualnego snapshotu” w panelu bocznym.")
    return True, "Dane opóźnione ok. 15 min; wiek poszczególnych bid/ask nieznany."


def _index_quote(quote):
    if not isinstance(quote, dict) or quote.get("symbol") != "^SPX":
        raise FeedError("Yahoo Finance nie zwróciło indeksu ^SPX.")
    try:
        spot = float(quote["regularMarketPrice"])
        seconds = float(quote["regularMarketTime"])
        if not (math.isfinite(spot) and spot > 0 and math.isfinite(seconds) and seconds > 0):
            raise ValueError
        observed = pd.Timestamp(seconds, unit="s", tz="UTC")
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise FeedError("Yahoo Finance zwróciło błędny poziom lub czas SPX.") from exc
    return spot, observed


def _yahoo_puts(chain, expiry, market_date):
    spot, observed = _index_quote(getattr(chain, "underlying", None))
    if observed.tz_convert(NEW_YORK).date() != market_date:
        raise FeedError("Niespójna data notowań SPX.")
    raw = getattr(chain, "puts", None)
    required = {"contractSymbol", "strike", "bid", "ask", "impliedVolatility"}
    if not isinstance(raw, pd.DataFrame) or raw.empty or not required.issubset(raw.columns):
        raise FeedError("Brak putów, bid/ask lub IV w odpowiedzi Yahoo Finance.")
    quotes = raw.rename(columns={"contractSymbol": "option", "impliedVolatility": "iv",
                                 "openInterest": "open_interest"})
    puts, rejected = _normalize_puts(quotes, expiry)
    if not np.isfinite(puts[["P_BID", "P_ASK", "P_IV"]]).all(axis=1).any():
        raise FeedError("Yahoo Finance nie zwróciło kompletnych kwotowań bid/ask i IV.")
    puts["reference"] = spot
    puts["underlying_at"] = observed
    # Yahoo supplies IV but no delta. European put delta with r=q=0 is used
    # only by the existing eligibility screens, never to generate option prices.
    scale = puts.P_IV * math.sqrt((expiry - market_date).days / 365)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.log(spot / puts.STRIKE) / scale + scale / 2
    puts["P_DELTA"] = [-.5 * math.erfc(x / math.sqrt(2)) if math.isfinite(x) else np.nan for x in d1]
    return puts, rejected


def fetch_snapshot(dte_min=165, dte_max=195):
    """Fetch one ^SPX expiry list, then only chains in the requested NY-date window."""
    import yfinance as yf
    from yfinance.exceptions import YFRateLimitError

    if not 1 <= dte_min <= dte_max <= 1095:
        raise ValueError("Invalid DTE range")
    try:
        ticker = yf.Ticker("^SPX")
        # option_chain() populates ticker.options and includes the index time,
        # unlike ticker.options alone. Do not select expiries by the server clock.
        first = ticker.option_chain()
        _, observed = _index_quote(first.underlying)
        expiries = sorted({date.fromisoformat(day) for day in ticker.options})
    except FeedError:
        raise
    except YFRateLimitError:
        raise FeedError("Yahoo Finance HTTP 429. Wyczerpano limit zapytań.") from None
    except Exception:
        # Transport errors can include the full URL with Yahoo session parameters.
        raise FeedError("Nie udało się pobrać terminów opcji SPX z Yahoo Finance.") from None
    if not expiries:
        raise FeedError("Yahoo Finance nie zwróciło terminów opcji SPX.")
    market_date = observed.tz_convert(NEW_YORK).date()
    selected = [expiry for expiry in expiries if dte_min <= (expiry - market_date).days <= dte_max]
    if not selected:
        raise FeedError(f"Brak terminów SPX w zakresie {dte_min}–{dte_max} dni. Zmień zakres dni do wygaśnięcia.")

    frames, warnings = [], []
    rejected = 0
    for expiry in selected:
        try:
            chain = ticker.option_chain(expiry.isoformat())
        except YFRateLimitError:
            warnings.append("Yahoo Finance HTTP 429. Przerwano pobieranie kolejnych terminów.")
            break
        except Exception:
            warnings.append(f"Yahoo Finance nie zwróciło łańcucha na {expiry}. Przerwano pobieranie.")
            break
        try:
            puts, invalid = _yahoo_puts(chain, expiry, market_date)
        except FeedError as exc:
            warnings.append(f"{expiry} – {exc}")
            continue
        frames.append(puts)
        rejected += invalid
    if not frames:
        raise FeedError(warnings[0])
    puts = pd.concat(frames, ignore_index=True)
    # The oldest included observation controls freshness. Individual valuations
    # use each expiry's own spot and time, including in the scenario comparison.
    oldest = puts.loc[puts.underlying_at.idxmin()]
    return Snapshot(puts, float(oldest.reference), None, oldest.underlying_at, pd.Timestamp.now(tz="UTC"),
                    len(puts) + rejected, rejected, source="Yahoo Finance", source_url=YAHOO_URL,
                    delta_method="black_scholes_r0_q0", warnings=tuple(warnings))
