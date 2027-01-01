import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import tempfile
from pathlib import Path
import pandas_datareader as pdr
from scalecast.Forecaster import Forecaster
from scalecast.auxmodels import mlp_stack, auto_arima
from scalecast.util import metrics, infer_apply_Xvar_selection, temper_intervals
from scalecast.classes import AR, MetricStore
import matplotlib.pyplot as plt
import pickle
from sklearn.preprocessing import RobustScaler

df = pdr.get_data_fred(
    'HOUSTNSA',
    start = '1959-01-01',
    end = '2022-12-31',
)

def eval_rmse_mae(a, f):
    return (metrics.rmse(a,f) + metrics.mae(a,f)) / 2

rmse_mae = MetricStore(name='rmse_mae',eval_func = eval_rmse_mae)

def build_Forecaster(
    cis = False, 
    test_length = 48,
):
    global df
    f = Forecaster(
        y = df['HOUSTNSA'],
        current_dates = df.index,
        future_dates = 24,
        test_length = test_length,
        cis = cis,
    )
    return f.set_metrics(['abias','rmse','smape','mse'])

def test_add_terms():
    f = build_Forecaster()
    f.add_AR_terms((2,12))
    assert AR(24) in f.get_regressor_names(), 'regressor AR24 not added'

    f.add_ar_terms(12)
    assert AR(12) in f.get_regressor_names(), 'regressor AR12 not added'

    f.drop_all_Xvars()
    f.add_ar_terms([12,24])
    assert AR(12) in f.get_regressor_names(), 'regressor AR12 not added'
    assert AR(24) in f.get_regressor_names(), 'regressor AR24 not added'
    assert AR(1) not in f.get_regressor_names(), 'regressor AR1 found when should not be'

    f.add_time_trend()
    assert 't' in f.get_regressor_names(), 'regressor t not added'

    f.add_covid19_regressor()
    assert 'COVID19' in f.get_regressor_names(), 'regressor COVID19 not added'

    f.add_other_regressor(called='other',start='2021-01-01',end='2021-06-30')
    assert 'other' in f.get_regressor_names(), 'regressor other not added'

    f.add_combo_regressors('t','COVID19')
    assert 't_COVID19' in f.get_regressor_names(), 'regressor t_COVID19 not added'

    f.add_lagged_terms('t')
    assert 'tlag_1' in f.get_regressor_names(), 'regressor t_lag1 not added'

    f.add_logged_terms('t')
    assert 'lnt' in f.get_regressor_names(), 'regressor lnt not added'

    f.add_logged_terms('t',base=10)
    assert 'log10t' in f.get_regressor_names(), 'regressor log10t not added'

    f.add_pt_terms('t')
    assert 'box-cox_t' in f.get_regressor_names(), 'regressor cox_t not added'

    f.add_seasonal_regressors('month',sincos=True,dummy=True,cycle_lens={'month':12})
    assert 'month' in f.get_regressor_names(), 'regressor month not added'
    assert 'monthsin' in f.get_regressor_names(), 'regressor monthsin not added'
    assert 'month_12' in f.get_regressor_names(), 'regressor month_12 not added'

    f.add_poly_terms('t',pwr=3)
    assert 't^3' in f.get_regressor_names(), 'regressor t^3 not added'

    f.add_exp_terms('t',pwr=.509)
    assert 't^0.51' in f.get_regressor_names(), 'regressor t^0.51 not added'

def test_pickle():
    f = build_Forecaster()
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        with open(tmp_path/'f.pckl','wb') as pckl:
            pickle.dump(f,pckl)

def test_statistical_tests():
    f = build_Forecaster()
    f.adf_test()
    f.normality_test()
    f.adf_test(diffy=True)
    f.normality_test(diffy=True)

def test_modeling():
    for tl in (48,0): # make sure 0 and non-0 length test sets work
        print(f'testing test length {tl}')
        f = build_Forecaster(test_length=tl)
        f.add_normalizer('robust',RobustScaler)
        f.set_metrics(['rmse','smape',rmse_mae])
        f.set_grids_file('ExampleGrids')
        f.set_validation_metric('rmse_mae')
        f.set_validation_length(12)
        if tl != 0: 
            f.eval_cis(cilevel=.9)
        f.auto_Xvar_select(
            estimator = 'ridge',
            alpha = 0.2,
            decomp_trend = False,
            monitor = 'ValidationMetricValue' if tl == 0 else 'TestSetRMSE'
        )

        f.set_estimator('lstm')
        f.ingest_grid('lstm')
        f.limit_grid_size(1)
        f.cross_validate() # 0.18.7

        models = (
            'nbeats',
            'elasticnet',
            'gbt',
            'catboost',
            'arima',
            'hwes',
            'rnn',
            'lstm',
        )

        f.tune_test_forecast(
            models,
            cross_validate = True,
            rolling = True,
            k = 2,
            test_length = 36,
            train_length = 500,
            space_between_sets = 12,
            dynamic_tuning = 24,
            dynamic_testing = 24,
            suffix = '_cv',
            limit_grid_size = 5,
            verbose = True,
            error = 'raise',
        )

        if tl != 0:
            f.order_fcsts(error_if_partial = True)
            f.order_fcsts(error_if_empty=True)

        f.set_estimator('mlr')
        f.add_signals(['lstm_cv'],fill_strategy = 'bfill')
        f.manual_forecast(normalizer='robust',dynamic_testing=False)
        f.save_feature_importance()
        f.add_signals(['lstm_cv'],fill_strategy = None)
        f.add_signals(['lstm_cv'],train_only=tl > 0)

        f.set_estimator('combo')
        f.manual_forecast()
        f.manual_forecast(
            how='weighted',
            models='top_3',
            determine_best_by='ValidationMetricValue' if tl == 0 else 'TestSetRMSE',
            call_me = 'weighted',
        )

        f.set_estimator('naive')
        f.manual_forecast()
        f.manual_forecast(seasonal=True,call_me='snaive')

        mlp_stack(f,model_nicknames=['gbt_cv','elasticnet_cv'])
        auto_arima(f,m=12)

        best_model = f.order_fcsts(determine_best_by='ValidationMetricValue' if tl == 0 else 'TestSetSMAPE')[0]

        f.add_ar_terms([25])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            f.plot(ci=True,exclude = ['mlr'])
            plt.savefig(tmp_path/f'plot_{tl}.png')
            plt.close()

            if tl != 0:
                f.plot_test_set(ci=True,exclude = ['mlr'],include_train=96)
                plt.savefig(tmp_path/f'plot_ts_{tl}.png')
                plt.close()

            f.plot_fitted()
            plt.savefig(tmp_path/f'flot_fvs_{tl}')
            plt.close()

            if tl != 0:
                f.export(to_excel=True,out_path=tmp_path,excel_name=f'results_{tl}.xlsx',cis=True)
                f.export_fitted_vals(model=best_model).to_excel(tmp_path/'fvs.xlsx',index=False)
                f.all_feature_info_to_excel(out_path=tmp_path)
                f.export_Xvars_df().to_excel(tmp_path/'Xvars.xlsx',index=False)
                f.export_validation_grid(models[0] + '_cv').to_excel(tmp_path/'validation_grid.xlsx',index=False)
                with open(tmp_path/'f.pckl','wb') as pckl:
                    pickle.dump(f,pckl)

        if tl != 0:
            f_dict = {'test':f}
            f_dict = temper_intervals(f_dict)

def test_transfer_modeling():
    df_new = pdr.get_data_fred(
        'HOUSTNSA',
        start = '1959-01-01',
        end = '2023-06-30',
    )
    f = Forecaster(    
        y = df.iloc[:,0],
        current_dates = df.index,
        future_dates = 24,
    )
    f_new = Forecaster(
        y = df_new.iloc[:,0],
        current_dates = df_new.index,
        future_dates = 24,
    )
    f.auto_Xvar_select()
    f.manual_forecast()
    f_new = infer_apply_Xvar_selection(infer_from=f,apply_to=f_new)
    f_new.transfer_predict(transfer_from=f,model='mlr')
    print(
        f_new.transfer_predict(
            transfer_from=f,
            model='mlr',
            save_to_history=False,
            return_series=True,
        )
    )

def main():
    test_add_terms()
    test_pickle()
    test_modeling()
    test_transfer_modeling()

if __name__ == '__main__':
    main()