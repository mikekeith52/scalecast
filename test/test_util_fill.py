import numpy as np
import pandas as pd
import pytest

from scalecast.util import Forecaster_with_missing_vals


# add_noise takes the value by value path
@pytest.mark.parametrize('kwargs', [{}, {'add_noise': True, 'noise_std': 0}])
@pytest.mark.parametrize('strategy,expected', [
	('ffill', [1, 2, 2, 2, 5]),
	('bfill', [1, 2, 5, 5, 5]),
])
def test_pandas_fill_strategies(strategy, expected, kwargs):
	f = Forecaster_with_missing_vals(
		y = [1, 2, np.nan, np.nan, 5],
		current_dates = pd.date_range('2020-01-01', periods=5),
		fill_strategy = strategy,
		**kwargs,
	)
	assert list(f.y) == expected
