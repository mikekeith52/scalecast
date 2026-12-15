__version__ = '0.22.0'


from .cfg import ESTIMATORS
from .classes import Estimator
from .models import (
    SKLearnUni, 
    NeuralForecast,
)

import importlib.util
if importlib.util.find_spec('lightgbm') is not None:
    from lightgbm import LGBMRegressor
    ESTIMATORS.append(Estimator(name='lightgbm',imported_model=LGBMRegressor,interpreted_model=SKLearnUni))
if importlib.util.find_spec('neuralforecast') is not None:
    from neuralforecast.models import NHITS, NBEATSx
    ESTIMATORS.append(Estimator(name='nbeats',imported_model=NBEATSx,interpreted_model=NeuralForecast))
    ESTIMATORS.append(Estimator(name='nhits',imported_model=NHITS,interpreted_model=NeuralForecast))

from . import Forecaster
from . import MVForecaster
from . import Metrics
from . import Pipeline
from . import SeriesTransformer
from . import GridGenerator