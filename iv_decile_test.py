# Påkrævede datafiler i samme mappe:
#   - iv_data_30_60.parquet, iv_data_30_90.parquet, iv_data_60_90.parquet (fra Program 1)
#   - IV_data.csv       : WRDS Volatility Surface
#   - security_prices.csv : WRDS Security Prices

import warnings
import time
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

# Config -----------------------------------------------------------------------

DATA_DIR         = Path(".")
PRICES_FILE      = Path("security_prices.csv")
IV_FILE          = Path("IV_data.csv")
RISK_FREE_RATE   = 0.04
TRANSACTION_COST = 0.005
N_DECILES        = 10
MIN_PRICE        = 5.0
MIN_IV           = 0.05
MAX_IV           = 2.00

HOLDING_PERIODS = {
    "30_60": (30, 60, 30),
    "30_90": (30, 90, 60),
    "60_90": (60, 90, 30),
}

# Vektoriseret Black-Scholes ---------------------------------------------------

# Beregner call-priser for alle observationer samtidigt via array-operationer
def bs_call_vec(S, K, T, r, sigma):
    S     = np.asarray(S, dtype=float)
    K     = np.asarray(K, dtype=float)
    T     = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    # Sæt intrinsic value som default (bruges hvis T eller sigma er for lav)
    out   = np.maximum(S - K, 0.0)
    valid = (T > 1e-6) & (sigma > 1e-6) & (S > 0) & (K > 0)
    if not np.any(valid):
        return out
    sv, kv, tv, sigv = S[valid], K[valid], T[valid], sigma[valid]
    # Standard Black-Scholes d1 og d2
    d1 = (np.log(sv / kv) + (r + 0.5*sigv**2)*tv) / (sigv*np.sqrt(tv))
    d2 = d1 - sigv*np.sqrt(tv)
    out[valid] = sv*norm.cdf(d1) - kv*np.exp(-r*tv)*norm.cdf(d2)
    return out


# IV exit lookup ---------------------------------------------------------------

def load_all_iv_lookups() -> dict:
    # Loader IV_data.csv én gang og bygger et hurtigt lookup-dictionary
    # for days=30 og days=60 bruges til at hente IV på exit-datoen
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
        chunk = chunk[chunk["index_flag"] == 0]
        chunk = chunk[chunk["days"].isin(exit_days)]
        chunk = chunk[chunk["impl_volatility"].between(MIN_IV, MAX_IV)]
        chunks.append(chunk[["ticker", "date", "days", "impl_volatility"]])

    df = pd.concat(chunks, ignore_index=True)
    df = df.dropna(subset=["impl_volatility"])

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


# Security Prices --------------------------------------------------------------

def load_prices() -> dict:
    print(f"  Loader Security Prices fra {PRICES_FILE}...")
    chunks = []
    for chunk in pd.read_csv(
        PRICES_FILE,
        chunksize=1_000_000,  # Reducer til 500_000 ved lav RAM
        usecols=["ticker", "date", "close"],
        dtype={"ticker": str, "close": float},
        parse_dates=["date"],
    ):
        chunk = chunk[chunk["close"] >= MIN_PRICE]
        chunks.append(chunk)

    df = pd.concat(chunks, ignore_index=True)
    df = df.sort_values(["ticker", "date"])
    df = df.drop_duplicates(subset=["ticker", "date"], keep="last")

    # Konvertér til dictionary for hurtig opslag per ticker
    prices = {}
    for ticker, grp in tqdm(df.groupby("ticker"),
                            desc="  Bygger price dict", ncols=70):
        prices[ticker] = grp.set_index("date")["close"]

    print(f"  → {len(prices):,} tickers")
    return prices


# P&L beregning ----------------------------------------------------------------

def compute_pnl(ff_df: pd.DataFrame, prices: dict,
                iv_exit_lookup: dict,
                front_d: int, back_d: int) -> pd.DataFrame:

    # Løbetider i år, bruges i Black-Scholes formlen
    T_front = front_d / 365
    T_back  = back_d  / 365

    all_dfs = []

    for ticker, grp in tqdm(ff_df.groupby("ticker"),
                            desc="  Beregner P&L", ncols=70):
        if ticker not in prices:
            continue

        ps    = prices[ticker].sort_index()
        pidx  = ps.index
        pvals = ps.values.astype(float)

        grp = grp.sort_values("date").reset_index(drop=True)

        # Filtrer observationer med manglende eller ugyldige værdier
        mask = (
            grp["FF"].notna() & grp["iv_front"].notna() &
            grp["iv_back"].notna() &
            (grp["iv_front"] > 0) & (grp["iv_back"] > 0)
        )
        grp = grp[mask].reset_index(drop=True)
        if grp.empty:
            continue

        # Find entry og exit indeks i prisdatasættet via binær søgning
        dates     = grp["date"].values
        entry_idx = pidx.searchsorted(dates)
        exit_idx  = entry_idx + front_d

        # Behold kun observationer hvor både entry og exit findes i prisdatasættet
        valid = (entry_idx < len(pidx)) & (exit_idx < len(pidx))
        if not np.any(valid):
            continue

        grp       = grp[valid].reset_index(drop=True)
        entry_idx = entry_idx[valid]
        exit_idx  = exit_idx[valid]

        S_entry = pvals[entry_idx]
        S_exit  = pvals[exit_idx]

        # Filtrer ekstreme kursbevægelser (over 150% fra entry til exit)
        price_ok = (S_entry >= MIN_PRICE) & (S_exit > 0)
        move_ok  = np.abs(S_exit - S_entry) / np.where(S_entry > 0, S_entry, 1) <= 1.50
        ok       = price_ok & move_ok

        if not np.any(ok):
            continue

        grp     = grp[ok].reset_index(drop=True)
        S_entry = S_entry[ok]
        S_exit  = S_exit[ok]
        K       = S_entry.copy()  # ATM: strike = aktiekurs ved entry

        # Hent exit-datoer og slå IV op på exit-datoen
        # Dette forhindrer matematisk tautologi (se metodeafsnit i opgaven)
        exit_dates = pidx[exit_idx[ok]]
        iv_exit_vals = np.array([
            iv_exit_lookup.get((ticker, d), np.nan)
            for d in exit_dates
        ])

        has_iv_exit = ~np.isnan(iv_exit_vals)
        if not np.any(has_iv_exit):
            continue

        grp          = grp[has_iv_exit].reset_index(drop=True)
        S_entry      = S_entry[has_iv_exit]
        S_exit       = S_exit[has_iv_exit]
        K            = K[has_iv_exit]
        iv_exit_vals = iv_exit_vals[has_iv_exit]
        n            = len(grp)

        iv_front = grp["iv_front"].values
        iv_back  = grp["iv_back"].values

        # Beregn optionspriser ved entry med BS og entry-datens IV
        front_entry = bs_call_vec(S_entry, K, np.full(n, T_front), RISK_FREE_RATE, iv_front)
        back_entry  = bs_call_vec(S_entry, K, np.full(n, T_back),  RISK_FREE_RATE, iv_back)
        net_debit   = back_entry - front_entry

        # Fjern trades med meget lav net debit (under 1 cent)
        nd_ok = net_debit > 0.01
        if not np.any(nd_ok):
            continue

        grp         = grp[nd_ok].reset_index(drop=True)
        S_entry     = S_entry[nd_ok]
        S_exit      = S_exit[nd_ok]
        K           = K[nd_ok]
        iv_exit_vals = iv_exit_vals[nd_ok]
        front_entry = front_entry[nd_ok]
        back_entry  = back_entry[nd_ok]
        net_debit   = net_debit[nd_ok]
        n           = len(grp)

        # Front-optionen udløber — værdien er intrinsic value ved udløb
        front_expiry = np.maximum(S_exit - K, 0.0)

        T_rem       = (back_d - front_d) / 365
        back_exit   = bs_call_vec(S_exit, K, np.full(n, T_rem), RISK_FREE_RATE, iv_exit_vals)

        # P&L normaliseret på back-optionens entry-pris minus transaktionsomkostninger
        pnl = (back_exit - front_expiry - net_debit) / back_entry - TRANSACTION_COST

        result = grp[["ticker", "date", "FF"]].copy()
        result["pnl_pct"]    = pnl
        result["S_entry"]    = S_entry
        result["S_exit"]     = S_exit
        result["net_debit"]  = net_debit
        result["back_entry"] = back_entry
        result["back_exit"]  = back_exit

        all_dfs.append(result)

    if not all_dfs:
        return pd.DataFrame()

    return pd.concat(all_dfs, ignore_index=True)


# Decil-analyse ----------------------------------------------------------------

def decile_analysis(trades: pd.DataFrame) -> pd.DataFrame:
    # Opdel alle trades i 10 deciler baseret på FF ved entry
    trades = trades.copy()
    trades["decile"] = pd.qcut(trades["FF"], N_DECILES,
                                labels=False, duplicates="drop") + 1
    results = []
    for dec, grp in trades.groupby("decile"):
        pnl    = grp["pnl_pct"].dropna()
        n      = len(pnl)
        t_stat = pnl.mean() / (pnl.std() / np.sqrt(n)) if n > 1 else 0
        results.append({
            "decile":      dec,
            "ff_min":      grp["FF"].min(),
            "ff_max":      grp["FF"].max(),
            "ff_mid":      grp["FF"].median(),
            "n":           n,
            "mean_return": pnl.mean(),
            "win_rate":    (pnl > 0).mean(),
            "std":         pnl.std(),
            "t_stat":      t_stat,
            "sig":         "***" if abs(t_stat) > 3.3 else
                           "**"  if abs(t_stat) > 2.6 else
                           "*"   if abs(t_stat) > 1.96 else "",
        })
    return pd.DataFrame(results)


def print_decile_table(dec_df: pd.DataFrame, label: str):
    print(f"\n  DECIL-ANALYSE — {label}")
    print(f"  {'─'*72}")
    print(f"  {'Dec':>4} {'FF min':>8} {'FF max':>8} {'N':>6} "
          f"{'Mean ret':>10} {'Win%':>7} {'t-stat':>8} {'Sig':>5}")
    print(f"  {'─'*72}")

    for _, row in dec_df.iterrows():
        print(f"  {int(row['decile']):>4} {row['ff_min']:>8.3f} "
              f"{row['ff_max']:>8.3f} {int(row['n']):>6} "
              f"{row['mean_return']:>9.3f} {row['win_rate']:>6.1%} "
              f"{row['t_stat']:>8.2f} {row['sig']:>5}")

    means   = dec_df["mean_return"].values
    pct_pos = (np.diff(means) > 0).mean()
    sr, sp  = spearmanr(dec_df["decile"], dec_df["mean_return"])

    print(f"\n  Monotonicitets-test:")
    print(f"    Andel positive step-ups:   {pct_pos:.0%}")
    print(f"    Spearman rank korrelation: {sr:.3f}  (p={sp:.4f})")
    if sp < 0.01:
        print(f"    Stærkt signifikant monoton sammenhæng (p<0.01) ✓")
    elif sp < 0.05:
        print(f"    Signifikant monoton sammenhæng (p<0.05) ✓")
    else:
        print(f"    Ikke signifikant monoton sammenhæng")

    cross = dec_df[dec_df["mean_return"] >= 0]["ff_mid"].min()
    if not np.isnan(cross):
        print(f"    Crossover til positiv return ved FF = {cross:.3f}")


# Hovedprogram -----------------------------------------------------------------

def main():
    t0 = time.time()
    print("\nProgram 2 — Decil-analyse\n")

    for f in [PRICES_FILE, IV_FILE]:
        if not f.exists():
            print(f"  FEJL: Mangler {f}")
            return

    prices     = load_prices()
    iv_lookups = load_all_iv_lookups()

    all_trades  = {}
    all_deciles = {}

    for label, (front_d, back_d, exit_d) in HOLDING_PERIODS.items():
        path = DATA_DIR / f"iv_data_{label}.parquet"
        if not path.exists():
            print(f"\n  [{label}] Mangler {path} — kør Program 1 først!")
            continue

        print(f"\n[{label}] Loader FF data...")
        ff_df = pd.read_parquet(path)
        ff_df["date"] = pd.to_datetime(ff_df["date"])
        print(f"  {ff_df['ticker'].nunique()} aktier, {len(ff_df):,} obs.")

        iv_exit_lookup = iv_lookups[exit_d]

        t1     = time.time()
        trades = compute_pnl(ff_df, prices, iv_exit_lookup, front_d, back_d)
        print(f"  → {len(trades):,} trades  ({time.time()-t1:.0f}s)")

        if trades.empty:
            continue

        dec_df = decile_analysis(trades)
        print_decile_table(dec_df, label)

        pnl = trades["pnl_pct"]
        print(f"\n  SAMLET:")
        print(f"    N:           {len(trades):,}")
        print(f"    Mean return: {pnl.mean():.4f}")
        print(f"    Win rate:    {(pnl>0).mean():.1%}")
        print(f"    Std:         {pnl.std():.4f}")

        all_trades[label]  = trades
        all_deciles[label] = dec_df

        dec_df.to_csv(f"decile_results_{label}.csv", index=False)
        trades.to_csv(f"all_trades_{label}.csv", index=False)

    print(f"\n  Total: {(time.time()-t0)/60:.1f} min\n")


if __name__ == "__main__":
    main()