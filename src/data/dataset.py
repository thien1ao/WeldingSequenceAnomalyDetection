import glob
from pathlib import Path

import pandas as pd
import polars as pl

from src.data.preprocess import get_numeric_features, segment_by_state, normalize, build_resampled_df


def cache_path(data_cfg, pp_cfg):
    return Path(data_cfg["cache_dir"]) / f"X_N{pp_cfg['n_samples']}_{pp_cfg['resampler']}.parquet"


def features_from_columns(df):
    return list(dict.fromkeys(c.rsplit("_t_", 1)[0] for c in df.columns))


def load_normalized(data_cfg):
    path = Path(data_cfg["cache_dir"]) / "sequence_normalized.parquet"

    if not path.exists():
        files = sorted(glob.glob(data_cfg["data_glob"]))

        EIN = data_cfg["ein"]
        lf = pl.scan_parquet(files)
        features = get_numeric_features(lf.collect_schema(), EIN)
        lf, features, _, _ = normalize(segment_by_state(lf, features, EIN), features)

        path.parent.mkdir(parents=True, exist_ok=True)
        lf.select("Time", "seq_id", *features).sink_parquet(path)

    return pl.scan_parquet(path)
        

def build_dataset(data_cfg, pp_cfg):
    N, method = pp_cfg["n_samples"], pp_cfg["resampler"]

    path = cache_path(data_cfg, pp_cfg)

    if path.exists():
        df = pd.read_parquet(path)
        return df, features_from_columns(df)

    files = sorted(glob.glob(data_cfg["data_glob"]))

    if not files:
        raise FileNotFoundError(f'no files in {data_cfg["data_glob"]}')

    EIN = data_cfg["ein"]
    lf = pl.scan_parquet(files)
    features = get_numeric_features(lf.collect_schema(), EIN)

    lf = segment_by_state(lf, features, EIN)
    lf, features, _, _ = normalize(lf, features)
    df = build_resampled_df(lf, features, N, method)

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df, features