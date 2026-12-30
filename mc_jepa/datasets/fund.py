"""Point-in-time fundamental / valuation / event features as online-only encoder prefix inputs.

Built offline by ``tools/build_fund_features.py`` into a long parquet table with columns ``symbol`` (str), ``date``
(int YYYYMMDD) and ``fund_features`` numeric feature columns (one row per stock and trading date, normalized and
already restricted to information public BEFORE market open of ``date``; missing values are already 0 and optional
missingness indicators are explicit columns). ``FundFeatures`` loads that table once into memory (shared by forked
DataLoader workers, read-only) and looks rows up by symbol id and decision date, returning zeros for (symbol, date)
pairs absent from the table.

Unlike ``daily`` bars (a time series of lookback days), ``fund`` is a single vector per stock per decision date that
``QTSMFJepaStockEncoder`` projects into ``model.fund_tokens`` prefix tokens. The target encoder never receives it,
so fundamentals inform what the online encoder expects from market behavior without entering the target embedding.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

KEY_COLUMNS = ("symbol", "date")


class FundFeatures:
    """In-memory lookup table of fundamental features [num_dates, num_symbols, num_features] float32."""

    def __init__(
        self,
        fund_path: str,
        symbols: Sequence[str],
        fund_columns: Sequence[str] | None = None,
    ):
        """``symbols``: the mmap dataset's symbol names in symbol-id order; stocks missing from the table get zeros.
        ``fund_columns``: explicit feature column order (must match ``model.fund_features`` in length); when None,
        all non-key columns in parquet file order are used (``tools/build_fund_features.py`` writes them in the exact
        order recorded in ``fund_meta.json``)."""
        import os

        fund_path = os.path.expanduser(str(fund_path))
        df = pd.read_parquet(fund_path)
        if fund_columns is None:
            cols = [c for c in df.columns if c not in KEY_COLUMNS]
        else:
            cols = list(fund_columns)
            missing_cols = [c for c in cols if c not in df.columns]
            if missing_cols:
                raise ValueError(f"{fund_path} lacks fund_columns {missing_cols}")
        if not cols:
            raise ValueError(f"{fund_path} has no feature columns besides {KEY_COLUMNS}")
        self.feature_columns = cols
        self.num_features = len(cols)

        df = df.drop_duplicates(subset=list(KEY_COLUMNS), keep="last")
        dates = np.sort(df["date"].astype(np.int64).unique())
        table_symbols = np.sort(df["symbol"].unique())
        date_idx = np.searchsorted(dates, df["date"].astype(np.int64).to_numpy())
        sym_idx = np.searchsorted(table_symbols, df["symbol"].to_numpy())
        values = df[cols].to_numpy(dtype=np.float32)

        # One extra all-zero symbol column at the end for dataset symbols absent from the table.
        dense = np.zeros((len(dates), len(table_symbols) + 1, self.num_features), dtype=np.float32)
        dense[date_idx, sym_idx] = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        self.dates = dates.astype(np.int32)
        self.table = dense
        lookup = {name: i for i, name in enumerate(table_symbols)}
        self.columns = np.array([lookup.get(name, len(table_symbols)) for name in symbols], dtype=np.int64)

    def __call__(self, symbol_ids: np.ndarray, date: int) -> np.ndarray:
        """float32 [n, F] fundamental features for stocks ``symbol_ids`` [n] at decision date ``date`` (YYYYMMDD)."""
        symbol_ids = np.asarray(symbol_ids)
        di = int(np.searchsorted(self.dates, date))
        if di >= len(self.dates) or int(self.dates[di]) != int(date):
            return np.zeros((len(symbol_ids), self.num_features), dtype=np.float32)
        out = self.table[di][self.columns[symbol_ids]].astype(np.float32, copy=True)
        return out
