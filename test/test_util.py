from scalecast.util import Forecaster_with_missing_vals
import pandas as pd
import numpy as np
from unittest.mock import patch

def main():
	data = pd.DataFrame({
		'y':[1,2,np.nan,4],
		'Date':['2020-01-01','2020-02-01','2020-03-01','2020-04-01'],
	})
	f = Forecaster_with_missing_vals(
		y = data['y'],
		current_dates = data['Date'],
		fill_strategy = 'linear_interp',
	).round()

	assert f.y.values[2] == 3.0

	data = pd.DataFrame({
		'y':[1,2,4],
		'Date':['2020-01-01','2020-02-01','2020-04-01'],
	})

	f = Forecaster_with_missing_vals(
		y = data['y'],
		current_dates = data['Date'],
		fill_strategy = 'linear_interp',
		desired_frequency = 'MS',
	).round()

	assert f.y.values[2] == 3.0

	# random_seed makes the noise reproducible
	def fill_with_seed(random_seed):
		return Forecaster_with_missing_vals(
			y = [1,2,4,np.nan,5,9,np.nan,3],
			current_dates = pd.date_range('2020-01-01',periods=8,freq='MS'),
			fill_strategy = 'linear_interp',
			add_noise = True,
			random_seed = random_seed,
		).y.values

	first = fill_with_seed(20)
	assert not np.isnan(first).any()
	assert (first == fill_with_seed(20)).all()
	assert (first != fill_with_seed(21)).any()

	# without noise_std, each gap uses the standard deviation of the values before it
	stds = []
	def return_the_mean(loc, scale):
		stds.append(scale)
		return loc

	with patch('numpy.random.normal', return_the_mean):
		fill_with_seed(None)

	expected = [np.std(vals, ddof=1) for vals in ([1,2,4], [1,2,4,4.5,5,9])]
	assert np.allclose(stds, expected)

if __name__ == '__main__':
    main()