# Påkrævede datafiler i samme mappe:
#   - iv_data_30_60.parquet, iv_data_30_90.parquet, iv_data_60_90.parquet (fra Program 1)
#   - IV_data.csv         : WRDS Volatility Surface
#   - security_prices.csv : WRDS Security Prices

import warnings
import time
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("peewee").setLevel(logging.CRITICAL)

# Config -----------------------------------------------------------------------

DATA_DIR         = Path(".")
PRICES_FILE      = Path("security_prices.csv")
IV_FILE          = Path("IV_data.csv")
RISK_FREE_RATE   = 0.04
TRANSACTION_COST = 0.04   # 4% bid/ask spread (2 ben) + kommission
INITIAL_CAPITAL  = 100_000
MIN_IV           = 0.05
MAX_IV           = 2.00
MIN_PRICE        = 5.0
TRADES_PER_MONTH = 20

HOLDING_PERIODS = {
    "30_60": (30, 60, 30),
    "30_90": (30, 90, 60),
    "60_90": (60, 90, 30),
}

# Black-Scholes ----------------------------------------------------------------

def bs_call_vec(S, K, T, r, sigma):
    # Beregner call-priser for alle observationer simultant via array-operationer
    out   = np.maximum(S - K, 0.0)
    valid = (T > 1e-6) & (sigma > 1e-6) & (S > 0) & (K > 0)
    if not np.any(valid):
        return out
    sv, kv, tv, sigv = S[valid], K[valid], T[valid], sigma[valid]
    d1 = (np.log(sv/kv) + (r + 0.5*sigv**2)*tv) / (sigv*np.sqrt(tv))
    d2 = d1 - sigv*np.sqrt(tv)
    from scipy.stats import norm as _norm
    out[valid] = sv*_norm.cdf(d1) - kv*np.exp(-r*tv)*_norm.cdf(d2)
    return out


# Security Prices --------------------------------------------------------------

def load_prices() -> dict:
    print(f"  Loader Security Prices...")
    chunks = []
    for chunk in pd.read_csv(
        PRICES_FILE,
        chunksize=1_000_000,  # Reducer til 500_000 ved lav RAM
        usecols=["ticker", "date", "close"],
        dtype={"ticker": str, "close": float},
        parse_dates=["date"],
    ):
        # Filtrer aktier under minimumspris
        chunk = chunk[chunk["close"] >= MIN_PRICE]
        chunks.append(chunk)

    df = pd.concat(chunks, ignore_index=True)
    df = df.sort_values(["ticker", "date"])
    df = df.drop_duplicates(subset=["ticker", "date"], keep="last")

    # Konvertér til dictionary for hurtig opslag per ticker
    prices = {}
    for ticker, grp in tqdm(df.groupby("ticker"), desc="  Priser", ncols=70):
        prices[ticker] = grp.set_index("date")["close"]

    print(f"  → {len(prices):,} tickers")
    return prices


# IV exit lookup ---------------------------------------------------------------

def load_all_iv_lookups() -> dict:
    # Loader IV_data.csv én gang og bygger lookup for days=30 og days=60
    print(f"  Loader IV exit lookups fra {IV_FILE}...")
    exit_days = [30, 60]
    chunks = []
    for chunk in pd.read_csv(
        IV_FILE,
        chunksize=1_000_000,  # Reducer til 500_000 ved lav RAM
        usecols=["ticker", "date", "days", "impl_volatility", "index_flag"],
        dtype={"ticker": str, "days": int,
               "impl_volatility": float, "index_flag": int},
        parse_dates=["date"],
    ):
        # Filtrer: kun aktieoptioner, kun exit-løbetider, kun gyldige IV-værdier
        chunk = chunk[chunk["index_flag"] == 0]
        chunk = chunk[chunk["days"].isin(exit_days)]
        chunk = chunk[chunk["impl_volatility"].between(MIN_IV, MAX_IV)]
        chunks.append(chunk[["ticker", "date", "days", "impl_volatility"]])

    df = pd.concat(chunks, ignore_index=True)
    # Byg dictionary: {(ticker, dato): iv} for hurtig opslag
    lookups = {}
    for d in exit_days:
        sub = df[df["days"] == d]
        lookups[d] = dict(zip(
            zip(sub["ticker"], sub["date"]),
            sub["impl_volatility"]
        ))
        print(f"  → days={d}: {len(lookups[d]):,} observationer")
    return lookups


# Risikofri rente --------------------------------------------------------------

def load_risk_free_rate() -> pd.Series:
    # Loader dynamisk risikofri rente fra ^IRX — fallback til 4% ved fejl
    print("  Loader risikofri rente (^IRX)...")
    try:
        irx = yf.download("^IRX", start="2009-01-01", end="2026-01-01",
                          auto_adjust=True, progress=False)
        if isinstance(irx.columns, pd.MultiIndex):
            irx.columns = irx.columns.get_level_values(0)
        rate = irx["Close"].squeeze() / 100
        rate = rate.resample("D").ffill()
        print(f"  → {len(rate)} dage med rente data")
        return rate
    except Exception as e:
        print(f"  ADVARSEL: Kunne ikke hente ^IRX ({e}) — bruger fast 4%")
        return None


# P&L beregning ----------------------------------------------------------------

def compute_pnl(ff_df, prices, iv_exit_lookup, front_d, back_d, risk_free_rate=None):
    T_front = front_d / 365
    T_back  = back_d  / 365
    T_rem   = (back_d - front_d) / 365

    all_records = []

    for ticker, grp in tqdm(ff_df.groupby("ticker"),
                            desc="  Beregner P&L", ncols=70):
        if ticker not in prices:
            continue

        ps    = prices[ticker].sort_index()
        pidx  = ps.index
        pvals = ps.values
        grp   = grp.sort_values("date").reset_index(drop=True)

        # Filtrer observationer med manglende eller ugyldige værdier
        mask = (
            grp["FF"].notna() & grp["iv_front"].notna() &
            grp["iv_back"].notna() &
            (grp["iv_front"] > 0) & (grp["iv_back"] > 0)
        )
        grp = grp[mask].reset_index(drop=True)
        if grp.empty:
            continue

        # Find entry og exit indeks via binær søgning i prisdatasættet
        dates     = grp["date"].values
        entry_idx = pidx.searchsorted(dates)
        exit_idx  = entry_idx + front_d
        valid     = (entry_idx < len(pidx)) & (exit_idx < len(pidx))
        if not np.any(valid):
            continue

        grp       = grp[valid].reset_index(drop=True)
        entry_idx = entry_idx[valid]
        exit_idx  = exit_idx[valid]

        S_entry = pvals[entry_idx].astype(float)
        S_exit  = pvals[exit_idx].astype(float)

        # Filtrer ekstreme kursbevægelser og ugyldige priser
        price_ok = (S_entry >= MIN_PRICE) & (S_exit > 0) & (S_entry > 0)
        move_ok  = np.abs(S_exit - S_entry) / np.where(S_entry > 0, S_entry, 1) <= 1.50
        ok       = price_ok & move_ok
        if not np.any(ok):
            continue

        grp     = grp[ok].reset_index(drop=True)
        S_entry = S_entry[ok]
        S_exit  = S_exit[ok]
        K       = S_entry.copy()  # ATM: strike = aktiekurs ved entry

        # Hent IV på exit-datoen — forhindrer matematisk tautologi
        exit_dates   = pidx[exit_idx[ok]]
        iv_exit_vals = np.array([
            iv_exit_lookup.get((ticker, d), np.nan)
            for d in exit_dates
        ])

        has_iv = ~np.isnan(iv_exit_vals)
        if not np.any(has_iv):
            continue

        grp          = grp[has_iv].reset_index(drop=True)
        S_entry      = S_entry[has_iv]
        S_exit       = S_exit[has_iv]
        K            = K[has_iv]
        iv_exit_vals = iv_exit_vals[has_iv]
        n            = len(grp)

        iv_front = grp["iv_front"].values
        iv_back  = grp["iv_back"].values

        # Hent dynamisk risikofri rente for entry-datoer
        if risk_free_rate is not None:
            r_vals = np.array([
                float(risk_free_rate.get(pd.Timestamp(d), RISK_FREE_RATE))
                for d in grp["date"].values
            ])
        else:
            r_vals = np.full(n, RISK_FREE_RATE)

        # Vektoriseret BS med dynamisk rente per observation
        def bs_vec_r(S, K, T, r_arr, sigma):
            out   = np.maximum(S - K, 0.0)
            valid = (T > 1e-6) & (sigma > 1e-6) & (S > 0) & (K > 0)
            if not np.any(valid):
                return out
            sv, kv, tv, rv, sigv = S[valid], K[valid], T, r_arr[valid], sigma[valid]
            d1 = (np.log(sv/kv) + (rv + 0.5*sigv**2)*tv) / (sigv*np.sqrt(tv))
            d2 = d1 - sigv*np.sqrt(tv)
            from scipy.stats import norm as _norm
            out[valid] = sv*_norm.cdf(d1) - kv*np.exp(-rv*tv)*_norm.cdf(d2)
            return out

        # Beregn optionspriser ved entry med entry-datens IV
        front_entry = bs_vec_r(S_entry, K, T_front, r_vals, iv_front)
        back_entry  = bs_vec_r(S_entry, K, T_back,  r_vals, iv_back)
        net_debit   = back_entry - front_entry

        # Fjern trades med meget lav net debit
        nd_ok = net_debit > 0.01
        if not np.any(nd_ok):
            continue

        grp          = grp[nd_ok].reset_index(drop=True)
        S_entry      = S_entry[nd_ok]
        S_exit       = S_exit[nd_ok]
        K            = K[nd_ok]
        iv_exit_vals = iv_exit_vals[nd_ok]
        back_entry   = back_entry[nd_ok]
        net_debit    = net_debit[nd_ok]
        n            = len(grp)

        # Front-optionen udløber til intrinsic value
        front_expiry  = np.maximum(S_exit - K, 0.0)
        # Back-optionen prissættes med exit-datens IV
        r_exit        = float(np.mean(r_vals)) if risk_free_rate is not None else RISK_FREE_RATE
        back_exit_val = bs_call_vec(S_exit, K, np.full(n, T_rem), r_exit, iv_exit_vals)

        # P&L normaliseret på back-optionens entry-pris minus transaktionsomkostninger
        pnl_per_share = back_exit_val - front_expiry - net_debit
        pnl_pct       = pnl_per_share / back_entry - TRANSACTION_COST

        all_records.append(pd.DataFrame({
            "ticker":     ticker,
            "date":       grp["date"].values,
            "FF":         grp["FF"].values,
            "S_entry":    S_entry,
            "S_exit":     S_exit,
            "K":          K,
            "back_entry": back_entry,
            "net_debit":  net_debit,
            "abs_pnl":    pnl_per_share,
            "pnl_pct":    pnl_pct,
        }))

    if not all_records:
        return pd.DataFrame()
    return pd.concat(all_records, ignore_index=True)


# Månedlig filter --------------------------------------------------------------

def apply_monthly_filter(trades, n):
    if trades.empty:
        return pd.DataFrame(), np.nan
    trades = trades.copy()
    trades["ym"] = trades["date"].dt.to_period("M")

    # Behold kun én observation per ticker per måned
    step1 = (
        trades.sort_values(["ym", "ticker", "date"])
        .groupby(["ym", "ticker"], group_keys=False)
        .first()
        .reset_index()
    )

    # FF-tærskel: 0.35-0.50 (empirisk begrundet i decil-analysen)
    # Observationer over 0.50 er sandsynligvis earnings-artefakter
    FF_THRESHOLD = 0.35
    FF_CAP       = 0.50
    filtered = step1[
        (step1["FF"] >= FF_THRESHOLD) &
        (step1["FF"] <= FF_CAP)
    ]

    # Vælg top n trades per måned sorteret efter FF
    filtered = (
        filtered.sort_values(["ym", "FF"], ascending=[True, False])
        .groupby("ym", group_keys=False)
        .head(n)
        .reset_index(drop=True)
    )
    return filtered.drop(columns=["ym"]), FF_THRESHOLD


# Kelly ------------------------------------------------------------------------

def kelly_f_star(pnl_arr):
    # Numerisk optimering af Kelly-kriteriet via grid search
    p1, p99 = np.percentile(pnl_arr, 1), np.percentile(pnl_arr, 99)
    pnl_arr = np.clip(pnl_arr, p1, p99)
    fracs   = np.linspace(0, 0.6, 300)
    best_f, best_g = 0.0, -np.inf
    for f in fracs:
        g = np.mean(np.log(np.maximum(1 + f * pnl_arr, 1e-9)))
        if g > best_g:
            best_g, best_f = g, f
    return best_f


def kelly_equity(trades_df, fraction):
    # Beregner kapitaludvikling med Kelly position sizing
    # Trades grupperes per måned og kapitalen opdateres månedligt
    trades_df = trades_df.sort_values("date").reset_index(drop=True)
    trades_df["ym"] = pd.to_datetime(trades_df["date"]).dt.to_period("M")

    pnl_all  = trades_df["pnl_pct"].values
    p1, p99  = np.percentile(pnl_all, 1), np.percentile(pnl_all, 99)
    pnl_clip = np.clip(pnl_all, p1, p99)
    f_star   = kelly_f_star(pnl_clip)
    f_eff    = f_star * fraction

    capital = float(INITIAL_CAPITAL)
    equity  = []
    months  = []

    for ym, grp in trades_df.groupby("ym"):
        n_trades  = len(grp)
        pnl_month = grp["pnl_pct"].values
        # Alloker f_eff / n_trades per trade da de er samtidige positioner
        alloc_per_trade = f_eff / max(n_trades, 1)
        monthly_return  = np.sum(alloc_per_trade * np.clip(pnl_month, p1, p99))
        capital += capital * monthly_return
        capital  = max(capital, 1.0)
        equity.append(capital)
        months.append(ym)

    equity = np.array(equity)
    years  = max(len(months) / 12, 0.1)
    cagr   = (equity[-1] / INITIAL_CAPITAL) ** (1 / years) - 1
    return {"f_star": f_star, "f_eff": f_eff, "cagr": cagr, "final": equity[-1]}


# Print resultater -------------------------------------------------------------

def print_metrics(trades, label, front_d, threshold):
    if trades.empty or len(trades) < 5:
        return
    pnl    = trades["pnl_pct"]
    n      = len(trades)
    wins   = (pnl > 0).sum()
    losses = pnl[pnl < 0]
    wins_v = pnl[pnl > 0]
    pf     = wins_v.sum() / abs(losses.sum()) if len(losses) > 0 else np.inf
    std    = pnl.std()
    sharpe = pnl.mean() / std * np.sqrt(252 / front_d) if std > 0 else 0
    sorted_ = trades.sort_values("date")
    years   = max((pd.to_datetime(sorted_["date"].iloc[-1]) -
                   pd.to_datetime(sorted_["date"].iloc[0])).days / 365.25, 0.1)
    tpm     = n / (years * 12)

    print(f"\n  {'═'*62}")
    print(f"  {label.replace('_','-')}  (top {TRADES_PER_MONTH}/måned  |  FF > {threshold:.3f})")
    print(f"  {'─'*62}")
    print(f"  Trades:          {n:,}  (~{tpm:.0f}/måned)")
    print(f"  Win rate:        {wins/n:.1%}")
    print(f"  Mean P&L:        {pnl.mean():.4f}")
    print(f"  Median P&L:      {pnl.median():.4f}")
    print(f"  Profit factor:   {pf:.2f}")
    print(f"  Sharpe (ann.):   {sharpe:.2f}")
    print(f"  Avg FF:          {trades['FF'].mean():.3f}")

    # Kun Quarter Kelly rapporteres — Full og Half Kelly er udeladt
    # grundet urealistiske kapitaludviklinger under BS-approksimation
    qk = kelly_equity(trades, 0.25)
    print(f"\n  KELLY (f* = {qk['f_star']:.3f}):")
    print(f"  Quarter Kelly (f={qk['f_eff']:.3f}):  "
          f"CAGR {qk['cagr']*100:+.1f}%  "
          f"Slut ${qk['final']:>12,.0f}")


# Hovedprogram -----------------------------------------------------------------

def main():
    t0 = time.time()
    print("\nProgram 3 — Backtest\n")

    if not PRICES_FILE.exists():
        print(f"  FEJL: Mangler {PRICES_FILE}")
        return

    prices         = load_prices()
    iv_lookups     = load_all_iv_lookups()
    risk_free_rate = load_risk_free_rate()

    for label, (front_d, back_d, exit_d) in HOLDING_PERIODS.items():
        path = DATA_DIR / f"iv_data_{label}.parquet"
        if not path.exists():
            print(f"\n  [{label}] Mangler {path} — kør Program 1 først!")
            continue

        print(f"\n[{label}] Loader FF data...")
        ff_df = pd.read_parquet(path)
        ff_df["date"] = pd.to_datetime(ff_df["date"])
        print(f"  {ff_df['ticker'].nunique()} aktier, {len(ff_df):,} obs.")

        print(f"  Beregner P&L...")
        t1             = time.time()
        iv_exit_lookup = iv_lookups[exit_d]
        all_trades     = compute_pnl(ff_df, prices, iv_exit_lookup,
                                     front_d, back_d, risk_free_rate)
        print(f"  → {len(all_trades):,} trades  ({time.time()-t1:.0f}s)")

        if all_trades.empty:
            continue

        filtered, threshold = apply_monthly_filter(all_trades, TRADES_PER_MONTH)
        print_metrics(filtered, label, front_d, threshold)

        filtered.to_csv(f"backtest_trades_{label}.csv", index=False)
        print(f"\n  Gemt: backtest_trades_{label}.csv")

    print(f"\n  Total: {(time.time()-t0)/60:.1f} min\n")


if __name__ == "__main__":
    main()