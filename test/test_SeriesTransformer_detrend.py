import numpy as np
import pandas as pd
import pytest

from scalecast.Forecaster import Forecaster
from scalecast.SeriesTransformer import SeriesTransformer


# models with lags have no fitted values for the first observations
@pytest.mark.parametrize('lags', [0, 12])
@pytest.mark.parametrize('kwargs', [{}, {'loess': True}])
def test_detrend_revert_fitted_vals(kwargs, lags):
	t = np.arange(120)
	noise = np.random.default_rng(0).normal(size=120)
	f = Forecaster(
		y = 5 * t + 10 * np.sin(2 * np.pi * t / 12) + noise,
		current_dates = pd.date_range('2015-01-01', periods=120, freq='MS'),
		future_dates = 12,
		test_length = 12,
	)
	transformer = SeriesTransformer(f)
	f = transformer.DetrendTransform(**kwargs)
	if lags:
		f.add_ar_terms(lags)
	else:
		f.add_seasonal_regressors('month', dummy=True)
	f.set_estimator('mlr')
	f.manual_forecast()

	def residuals():
		fitted = f.history['mlr']['FittedVals']
		assert len(fitted) == 120 - lags
		return f.y.values[-len(fitted):] - np.array(fitted)

	before = residuals()
	f = transformer.DetrendRevert()
	np.testing.assert_allclose(residuals(), before, atol=1e-6)
