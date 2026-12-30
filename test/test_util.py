from itertools import product
from unittest.mock import patch
import numpy as np
import pandas as pd
from scalecast.util import Forecaster_with_missing_vals


def _run_pandas_fill_strategies(strategy, expected, kwargs):
    f = Forecaster_with_missing_vals(
        y=[1, 2, np.nan, np.nan, 5],
        current_dates=pd.date_range("2020-01-01", periods=5),
        fill_strategy=strategy,
        **kwargs,
    )
    assert list(f.y) == expected


def main():
    kwargs_cases = [{}, {"add_noise": True, "noise_std": 0}]
    strategy_cases = [
        ("ffill", [1, 2, 2, 2, 5]),
        ("bfill", [1, 2, 5, 5, 5]),
    ]
    for kwargs, (strategy, expected) in product(kwargs_cases, strategy_cases):
        _run_pandas_fill_strategies(strategy, expected, kwargs)

    data = pd.DataFrame({
        "y": [1, 2, np.nan, 4],
        "Date": ["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01"],
    })
    f = Forecaster_with_missing_vals(
        y=data["y"],
        current_dates=data["Date"],
        fill_strategy="linear_interp",
    ).round()
    assert f.y.values[2] == 3.0

    data = pd.DataFrame({
        "y": [1, 2, 4],
        "Date": ["2020-01-01", "2020-02-01", "2020-04-01"],
    })
    f = Forecaster_with_missing_vals(
        y=data["y"],
        current_dates=data["Date"],
        fill_strategy="linear_interp",
        desired_frequency="MS",
    ).round()
    assert f.y.values[2] == 3.0

    def fill_with_seed(random_seed):
        return Forecaster_with_missing_vals(
            y=[1, 2, 4, np.nan, 5, 9, np.nan, 3],
            current_dates=pd.date_range("2020-01-01", periods=8, freq="MS"),
            fill_strategy="linear_interp",
            add_noise=True,
            random_seed=random_seed,
        ).y.values

    first = fill_with_seed(20)
    assert not np.isnan(first).any()
    assert (first == fill_with_seed(20)).all()
    assert (first != fill_with_seed(21)).any()

    stds = []

    def return_the_mean(loc, scale):
        stds.append(scale)
        return loc

    with patch("numpy.random.normal", return_the_mean):
        fill_with_seed(None)

    expected = [np.std(vals, ddof=1) for vals in ([1, 2, 4], [1, 2, 4, 4.5, 5, 9])]
    assert np.allclose(stds, expected)

if __name__ == "__main__":
    main()