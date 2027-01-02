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

@pytest.mark.parametrize('lags,same_as',[
    ({'s1':3,'s2':3},3),
    ({'s1':[1,3],'s2':[1,3]},[1,3]),
    ({'s1':2,'s2':[1,2]},2),
])
def test_dict_lags_match_shared_lags(lags,same_as):
    for res, expected in zip(forecast(['s1','s2'],lags),forecast(['s1','s2'],same_as)):
        np.testing.assert_allclose(res,expected)

@pytest.mark.parametrize('no_lags',[{},{'s2':0},{'s2':None}])
def test_dict_lags_only_target_passed_series(no_lags):
    mvf = build_MVForecaster(['s1','s2'])
    mvf.set_estimator('mlr')
    mvf.manual_forecast(lags={'s1':[1,3]}|no_lags)
    assert mvf.call_estimator.predict_with_Xvars == ['LAG_s1_1','LAG_s1_3']
    assert np.isfinite(mvf.history['mlr']['Forecast']['s2']).all()

def main():
    test_dict_lags_match_shared_lags({'s1':3,'s2':3},3)
    test_dict_lags_match_shared_lags({'s1':[1,3],'s2':[1,3]},[1,3])
    test_dict_lags_match_shared_lags({'s1':2,'s2':[1,2]},2)
    for no_lags in ({},{'s2':0},{'s2':None}):
        test_dict_lags_only_target_passed_series(no_lags)

if __name__ == '__main__':
    main()
