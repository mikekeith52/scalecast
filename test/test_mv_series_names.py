from scalecast.Forecaster import Forecaster
from scalecast.MVForecaster import MVForecaster
import numpy as np
import pandas as pd
import pytest

def build_MVForecaster(names):
    rng = np.random.default_rng(20)
    fs = [
        Forecaster(
            y = 50 + np.cumsum(rng.normal(size=100)),
            current_dates = pd.date_range('2015-01-01',periods=100,freq='MS'),
            future_dates = 6,
        ) for _ in names
    ]
    return MVForecaster(*fs,names=names,test_length=12)

def forecast(names,lags):
    mvf = build_MVForecaster(names)
    mvf.set_estimator('mlr')
    mvf.manual_forecast(lags=lags)
    h = mvf.history['mlr']
    return [np.array([h[k][n] for n in names]) for k in ('Forecast','TestSetPredictions')]

@pytest.mark.parametrize('lags',[3,[1,3]])
def test_series_names_with_underscores(lags):
    expected = forecast(['us','eu'],lags)
    for names in (['sales_us','sales_eu'],['sales_1','sales_2']):
        for res, exp in zip(forecast(names,lags),expected):
            np.testing.assert_allclose(res,exp)

def main():
    for lags in (3,[1,3]):
        test_series_names_with_underscores(lags)

if __name__ == '__main__':
    main()
