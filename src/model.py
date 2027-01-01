"""LightGBM model and backtest."""
import lightgbm as lgb
import pandas as pd

PARAMS = dict(
    objective="l1", n_estimators=900, learning_rate=0.04, num_leaves=63,
    min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
    reg_lambda=2.0, random_state=42, n_jobs=2, verbose=-1,
)


def train(x: pd.DataFrame, y: pd.Series) -> lgb.LGBMRegressor:
    """The target is the ratio to last week's level, not MW, so trees can follow growing demand."""
    ok = y.notna() & x["level"].notna() & x["ratio_504"].notna()
    return lgb.LGBMRegressor(**PARAMS).fit(x[ok].drop(columns="level"), (y / x["level"])[ok])


def predict(model, x: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict(x.drop(columns="level")), index=x.index) * x["level"]


def backtest(x, y, start, end, train_start="2019-02-01") -> pd.Series:
    """Retrains every month, using only data from before that month."""
    parts = []
    stop = pd.Timestamp(end) + pd.Timedelta("1D")
    for month in pd.date_range(start, end, freq="MS"):
        # The 1st is forecast at noon the day before, when the last complete day is two days earlier.
        known = month - pd.Timedelta("25h")
        m = train(x.loc[train_start:known], y.loc[train_start:known])
        parts.append(predict(m, x.loc[month:min(month + pd.offsets.MonthBegin(1), stop) - pd.Timedelta("1h")]))
    return pd.concat(parts)


def mape(y, p) -> float:
    return float(((y - p).abs() / y).mean() * 100)
