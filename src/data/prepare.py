import glob
from pathlib import Path

import numpy as np
import polars as pl
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.resample import resamplers_wrapper


def get_numeric_features(schema, EIN):
    return [c for c, t in schema.items() if c not in ("Time", EIN) and t.is_numeric()]


def feature_names_from_resampled_columns(df):
    return list(dict.fromkeys(c.rsplit("_t_", 1)[0] for c in df.columns))


def resampled_X_cache_path(data_cfg, pp_cfg):
    return Path(data_cfg["cache_dir"]) / f"X_N{pp_cfg['n_samples']}_{pp_cfg['resampler']}.parquet"


def split_sequences(df, features):
    out = {}
    for seq in df.sort("seq_id", "Time").partition_by("seq_id", maintain_order=True):
        t = (seq["Time"] - seq["Time"][0]).dt.total_milliseconds().to_numpy() / 1000
        out[seq["seq_id"][0]] = (t, seq.select(features).cast(pl.Float64).to_numpy())
    return out


def load_sequences(lf, sequence_ids, features):
    df = lf.filter(pl.col("seq_id").is_in(sequence_ids)).collect(engine="streaming")
    return split_sequences(df, features)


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


def segment_by_state(lf, features, state_col):
    is_active = pl.col(state_col).fill_null(False).cast(pl.Boolean)

    return (
        lf.select("Time", state_col, *features)
        .with_columns(
            seq_id=(
                is_active & ~is_active.shift(1).fill_null(False)
            ).cast(pl.Int64).cum_sum() - 1
        )
        .filter(is_active)
        .select("Time", "seq_id", *features)
    )


def normalize(lf, feature_cols):
    feature_cols = list(feature_cols)
    X = lf.select(feature_cols).collect(engine="streaming").to_numpy()

    scaler = StandardScaler().fit(X)
    mask = np.isfinite(scaler.var_) & (scaler.var_ > 0)

    selected_features = np.array(feature_cols)[mask].tolist()
    means = scaler.mean_[mask]
    stds = scaler.scale_[mask]

    expressions = [
        ((pl.col(col) - mean) / std).alias(col)
        for col, mean, std in zip(selected_features, means, stds)
    ]

    normalized = lf.with_columns(expressions)
    return normalized, selected_features, means, stds


def drop_features(df, features, patterns):
    patterns = [p.lower() for p in patterns]
    kept = [f for f in features if not any(p in f.lower() for p in patterns)]
    columns = [c for c in df.columns if c.rsplit("_t_", 1)[0] in set(kept)]
    return df[columns], kept


def build_resampled_df(lf, features, N, method="linear"):
    features = list(features)
    sequences = split_sequences(lf.collect(engine="streaming"), features)

    X = np.stack([resamplers_wrapper.run(method, t, values, N).ravel() for t, values in sequences.values()])
    columns = [f"{feature}_t_{i}" for feature in features for i in range(N)]
    return pd.DataFrame(X, index=pd.Index(list(sequences), name="seq_id"), columns=columns)