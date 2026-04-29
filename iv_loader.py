import warnings
import time
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Config -----------------------------------------------------------------------

IV_FILE     = Path("IV_data.csv")
OPTION_FILE = Path("option_data.csv")
OUTPUT_DIR  = Path(".")

MIN_IV     = 0.05
MAX_IV     = 2.00
MIN_VOLUME = 100

HOLDING_PERIODS = {
    "30_60": (30, 60, 30),
    "30_90": (30, 90, 60),
    "60_90": (60, 90, 30),
}

# Likviditetsfilter ------------------------------------------------------------

def load_liquid_tickers() -> set:
    print(f"  Loader likvide tickers fra {OPTION_FILE} (volumen >= {MIN_VOLUME})...")

    if not OPTION_FILE.exists():
        print(f"  ADVARSEL: {OPTION_FILE} ikke fundet — ingen likviditetsfilter anvendt")
        return None

    chunks = []
    for chunk in pd.read_csv(
        OPTION_FILE,
        chunksize=1_000_000,
        usecols=["ticker", "volume"],
        dtype={"ticker": str, "volume": float},
    ):
        chunk = chunk[chunk["volume"] >= MIN_VOLUME]
        chunks.append(chunk[["ticker"]])

    df      = pd.concat(chunks, ignore_index=True)
    tickers = set(df["ticker"].unique())
    print(f"  → {len(tickers):,} likvide tickers")
    return tickers


# IV data indlæsning -----------------------------------------------------------

def load_iv_data(liquid_tickers: set) -> pd.DataFrame:
    print(f"\n  Loader IV-data fra {IV_FILE}...")

    chunks = []
    for chunk in pd.read_csv(
        IV_FILE,
        chunksize=1_000_000,
        usecols=["ticker", "date", "days", "impl_volatility", "index_flag"],
        dtype={"ticker": str, "days": int,
               "impl_volatility": float, "index_flag": int},
        parse_dates=["date"],
    ):
        chunk = chunk[chunk["index_flag"] == 0]
        chunk = chunk[chunk["days"].isin([30, 60, 91])]
        chunk = chunk[chunk["impl_volatility"].between(MIN_IV, MAX_IV)]
        if liquid_tickers is not None:
            chunk = chunk[chunk["ticker"].isin(liquid_tickers)]

        chunks.append(chunk)

    df = pd.concat(chunks, ignore_index=True)
    print(f"  → {len(df):,} rækker  |  {df['ticker'].nunique():,} tickers")

    df_pivot = df.pivot_table(
        index=["ticker", "date"],
        columns="days",
        values="impl_volatility",
        aggfunc="mean"
    ).reset_index()

    rename = {30: "iv_30", 60: "iv_60", 91: "iv_91"}
    df_pivot.columns = [rename.get(c, c) for c in df_pivot.columns]
    df_pivot.columns.name = None
    df_pivot["date"] = pd.to_datetime(df_pivot["date"])

    print(f"  → {len(df_pivot):,} (ticker, dato) par efter pivot")
    return df_pivot


# FF beregning -----------------------------------------------------------------

def compute_ff(iv_df: pd.DataFrame, front_d: int, back_d: int,
               exit_d: int) -> pd.DataFrame:

    front_col = f"iv_{front_d}"
    back_col  = f"iv_{back_d if back_d <= 60 else 91}"
    exit_col  = f"iv_{exit_d}"

    for col in [front_col, back_col, exit_col]:
        if col not in iv_df.columns:
            print(f"  FEJL: Kolonne {col} mangler!")
            return pd.DataFrame()

    df = iv_df.dropna(subset=[front_col, back_col, exit_col]).copy()

    T_front = front_d / 365
    T_back  = back_d  / 365

    fwd_var = (df[back_col]**2 * T_back - df[front_col]**2 * T_front) / (T_back - T_front)
    fwd_vol = np.sqrt(fwd_var.clip(lower=0))

    valid   = fwd_vol > 0.05
    df      = df[valid.values].copy()
    fwd_vol = fwd_vol[valid]

    df["FF"]       = (df[front_col] - fwd_vol) / fwd_vol.replace(0, np.nan)
    df["iv_front"] = df[front_col]
    df["iv_back"]  = df[back_col]
    df["iv_exit"]  = df[exit_col]
    df["fwd_vol"]  = fwd_vol.values

    df = df.dropna(subset=["FF"])
    return df[["ticker", "date", "FF", "iv_front", "iv_back",
               "iv_exit", "fwd_vol"]].reset_index(drop=True)


# Statistik --------------------------------------------------------------------

def print_summary(df: pd.DataFrame, label: str):
    print(f"\n  [{label}]")
    print(f"    Aktier:        {df['ticker'].nunique()}")
    print(f"    Observationer: {len(df):,}")
    print(f"    FF > 0:        {(df['FF'] > 0).mean():.1%}")
    print(f"    FF median:     {df['FF'].median():.4f}")
    print(f"    FF 90. pct.:   {df['FF'].quantile(0.9):.4f}")
    print(f"    FF 99. pct.:   {df['FF'].quantile(0.99):.4f}")
    print(f"    IV_front mean: {df['iv_front'].mean():.4f}")


# Hovedprogram -----------------------------------------------------------------

def main():
    t0 = time.time()
    print("\nProgram 1 — Dataindlæsning og FF-beregning\n")

    if not IV_FILE.exists():
        print(f"  FEJL: Mangler {IV_FILE} — hent data fra WRDS OptionMetrics")
        return

    liquid_tickers = load_liquid_tickers()
    iv_df          = load_iv_data(liquid_tickers)

    print("\n  Beregner FF for hvert holding period...")
    for label, (front_d, back_d, exit_d) in HOLDING_PERIODS.items():
        print(f"\n  [{label}] front={front_d}d  back={back_d}d  exit_iv={exit_d}d")
        t1  = time.time()
        df  = compute_ff(iv_df, front_d, back_d, exit_d)
        if df.empty:
            continue
        print_summary(df, label)
        path = OUTPUT_DIR / f"iv_data_{label}.parquet"
        df.to_parquet(path, index=False)
        print(f"  Gemt: {path}  ({time.time()-t1:.0f}s)")

    print(f"\n  Total: {(time.time()-t0)/60:.1f} min\n")


if __name__ == "__main__":
    main()