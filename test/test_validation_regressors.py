import numpy as np
import pandas as pd
import pytest
from scalecast.Forecaster import Forecaster
from scalecast.MVForecaster import MVForecaster

def build(y=None, n=60, **kwargs):
	"""y is an exact line by default, so a model that gets the right trend values has no error."""
	t = np.arange(1, n + 1)
	kwargs = {'future_dates': 6, 'test_length': 6, 'validation_length': 6, **kwargs}
	f = Forecaster(
		y = 3.0 * t if y is None else y,
		current_dates = pd.date_range('2018-01-01', periods = n, freq = 'MS'),
		**kwargs,
	)
	f.add_time_trend()
	return f

@pytest.mark.parametrize('n,fcst_length,first,last', [
	(18, 6, 43, 48), # more observations cut than forecast steps
	(6, 6, 55, 60),
	(4, 6, 57, 62), # part of the horizon is still in the future
	(18, None, 43, 48),
])
@pytest.mark.parametrize('multivariate', [False, True])
def test_chopped_regressors_follow_the_dates(n, fcst_length, first, last, multivariate):
	f = build()
	if multivariate:
		f = MVForecaster(f, build())
	f.chop_from_front(n, fcst_length = fcst_length)
	assert list(f.future_xreg['t']) == list(range(first, last + 1))
	assert f.current_xreg['t'].to_list() == list(range(1, 60 - n + 1))
	assert f.future_dates.iloc[0] == pd.Timestamp('2018-01-01') + pd.DateOffset(months = first - 1)

def test_chopped_ar_terms_are_the_known_lags():
	f = build()
	f.add_ar_terms(2)
	f.chop_from_front(18, fcst_length = 6)
	lags = {k.lag_order: v for k, v in f.future_xreg.items() if k != 't'}
	# the last observation kept is the 42nd, which is 126
	assert lags[1][:1] == [126]
	assert lags[2][:2] == [123, 126]
	assert np.isnan(lags[1][1:]).all() and np.isnan(lags[2][2:]).all()

@pytest.mark.parametrize('test_length', [0, 6, 12])
def test_tune_scores_a_line_without_error(test_length):
	f = build(test_length = test_length)
	f.set_estimator('mlr')
	f.ingest_grid({'Xvars': [['t']]})
	f.tune()
	assert f.validation_metric_value.score == pytest.approx(0, abs = 1e-6)

@pytest.mark.parametrize('kwargs', [{}, {'rolling': True}, {'test_length': 4, 'space_between_sets': 2}])
def test_every_fold_scores_a_line_without_error(kwargs):
	f = build()
	f.set_estimator('mlr')
	f.ingest_grid({'Xvars': [['t']]})
	f.cross_validate(k = 3, **kwargs)
	assert f.grid_evaluated == pytest.approx(np.zeros((1, 3)), abs = 1e-6)

def test_multivariate_folds_score_lines_without_error():
	t = np.arange(1, 61)
	mvf = MVForecaster(build(), build(y = 5.0 * t), test_length = 6, validation_length = 6)
	mvf.set_estimator('mlr')
	mvf.ingest_grid({'lags': [1]})
	mvf.cross_validate(k = 3)
	assert mvf.grid_evaluated == pytest.approx(np.zeros((1, 3)), abs = 1e-6)

def test_tune_keeps_the_regressor_that_matters():
	"""Sales are 100 and a promotion adds 50. Promotions do not repeat after a year."""
	promo = np.random.default_rng(3).integers(0, 2, 60)
	f = build(y = 100.0 + 50 * promo)
	f.current_xreg['promo'] = pd.Series(promo)
	f.future_xreg['promo'] = [0] * 6
	f.set_estimator('mlr')
	f.ingest_grid({'Xvars': [['t'], ['t', 'promo']]})
	f.tune()
	assert f.best_params == {'Xvars': ['t', 'promo']}
	assert f.validation_metric_value.score == pytest.approx(0, abs = 1e-6)

def main():
	assert pytest.main([__file__]) == 0

if __name__ == '__main__':
	main()
