import glob

import pandas as pd
import polars as pl

from src.data.prepare import (
    get_numeric_features,
    segment_by_state,
    normalize,
    build_resampled_df,
    feature_names_from_resampled_columns,
    resampled_X_cache_path,
)


def build_dataset(data_cfg, pp_cfg):
    N = pp_cfg["n_samples"]
    method = pp_cfg["resampler"]

    path = resampled_X_cache_path(data_cfg, pp_cfg)

    if path.exists():
        df = pd.read_parquet(path)
        return df, feature_names_from_resampled_columns(df)

    files = sorted(glob.glob(data_cfg["data_glob"]))

    EIN = data_cfg["ein"]
    lf = pl.scan_parquet(files)
    features = get_numeric_features(lf.collect_schema(), EIN)

    lf = segment_by_state(lf, features, EIN)
    lf, features, _, _ = normalize(lf, features)
    df = build_resampled_df(lf, features, N, method)

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df, features