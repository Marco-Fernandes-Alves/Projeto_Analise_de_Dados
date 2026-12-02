'''LusoEnergia — previsão do consumo diário (Parte III).

Funções usadas pelo notebook (Parte III) e pelo dashboard: tabela diária, variáveis candidatas,
modelos com seleção de variáveis e avaliação com validação temporal.
'''
from __future__ import annotations

from functools import partial

import holidays
import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, mutual_info_regression
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tratamento import COLUNAS, SEED, janela_do_grupo

inicio, fim = janela_do_grupo()
FERIADOS = holidays.France(years = range(inicio.year, fim.year + 1))
DIAS_SEMANA = ['Seg', 'Ter', 'Qua', 'Qui', 'Sex', 'Sáb', 'Dom']


def agregar_diario(t: pd.DataFrame) -> pd.DataFrame:
    '''Tabela diária (kWh e indicadores) a partir dos dados tratados ao minuto. Dias inválidos ficam NaN.'''
    d = t[COLUNAS].astype('float64')
    p_kwh = d['Global_active_power'] / 60                              # kWh consumidos em cada minuto
    dias = pd.date_range(t.index[0].normalize(), t.index[-1].normalize(), freq = 'D')
    dia = pd.DataFrame({
        'kWh': p_kwh.resample('D').sum(min_count = 1),
        'SM1_kWh': d['Sub_metering_1'].resample('D').sum(min_count = 1) / 1000,
        'SM2_kWh': d['Sub_metering_2'].resample('D').sum(min_count = 1) / 1000,
        'SM3_kWh': d['Sub_metering_3'].resample('D').sum(min_count = 1) / 1000,
        'SM2_max': d['Sub_metering_2'].resample('D').max(),            # Wh no minuto mais alto da lavandaria
        'noite_kWh': p_kwh[p_kwh.index.hour < 6].resample('D').sum(min_count = 1),
        'pico_kW': d['Global_active_power'].resample('h').mean().resample('D').max(),
        'tensao_V': d['Voltage'].resample('D').mean(),
    }).reindex(dias)
    dia['resto_kWh'] = dia['kWh'] - dia[['SM1_kWh', 'SM2_kWh', 'SM3_kWh']].sum(axis = 1, min_count = 3)
    valido = t['dia_valido'].resample('D').min().astype(bool).reindex(dias, fill_value = False)
    dia.loc[~valido] = np.nan
    dia.index.name = 'dia'
    return dia


def construir_variaveis(dia: pd.DataFrame) -> pd.DataFrame:
    '''Variáveis candidatas para prever dia['kWh'] em t, usando só dados até t-1 ou o calendário.'''
    ontem = dia.shift(1)                                    # tudo o que se sabe no fim do dia t-1
    k = ontem['kWh']
    X = pd.DataFrame(index = dia.index)
    X['lag_1'] = k
    X['lag_2'] = dia['kWh'].shift(2)
    X['lag_7'] = dia['kWh'].shift(7)
    X['mm_3'] = k.rolling(3, min_periods = 3).mean()
    X['mm_7'] = k.rolling(7, min_periods = 6).mean()
    X['mm_28'] = k.rolling(28, min_periods = 21).mean()
    X['dp_7'] = k.rolling(7, min_periods = 6).std()
    for c in ['SM1', 'SM2', 'SM3', 'resto']:
        X[f'{c}_lag1'] = ontem[f'{c}_kWh']
    X['noite_lag1'] = ontem['noite_kWh']
    X['pico_lag1'] = ontem['pico_kW']
    X['tensao_lag1'] = ontem['tensao_V']
    base_ontem = dia['kWh'].shift(2).rolling(28, min_periods = 14).median()   # 28 dias antes de t-1
    X['ausente_lag1'] = (k / base_ontem < 0.5).astype(float).where(k.notna() & base_ontem.notna())
    # calendário (conhecido de antemão)
    idx = dia.index
    for i, nome in enumerate(DIAS_SEMANA[1:], start = 1):            # segunda-feira = referência
        X[f'ds_{nome}'] = (idx.day_of_week == i).astype(float)
    fase = 2 * np.pi * (idx.day_of_year - 1) / 365.25
    X['ano_sin'], X['ano_cos'] = np.sin(fase), np.cos(fase)
    e_feriado = lambda dias: np.array([d in FERIADOS for d in dias.date], dtype = float)
    X['feriado'] = e_feriado(idx)
    X['vespera_feriado'] = e_feriado(idx + pd.Timedelta('1D'))
    X['pos_feriado'] = e_feriado(idx - pd.Timedelta('1D'))
    return X


tscv = TimeSeriesSplit(n_splits = 5, test_size = 60)     # 5 blocos de ~2 meses; o 1.º treino tem ~7 meses

K = 8
mi = partial(mutual_info_regression, random_state = SEED)
MODELOS = {
    'todas (26)': Pipeline([('esc', StandardScaler()), ('mod', LinearRegression())]),
    'filter (MI)': Pipeline([('esc', StandardScaler()), ('sel', SelectKBest(mi, k = K)), ('mod', LinearRegression())]),
    'wrapper (RFE)': Pipeline([('esc', StandardScaler()), ('sel', RFE(LinearRegression(), n_features_to_select = K)),
                               ('mod', LinearRegression())]),
    'embedded (Lasso)': Pipeline([('esc', StandardScaler()),
                                  ('sel', SelectFromModel(LassoCV(cv = TimeSeriesSplit(n_splits = 4), max_iter = 50_000,
                                                                  random_state = SEED))),
                                  ('mod', LinearRegression())]),
}


def avaliar(modelo, X: pd.DataFrame, y: pd.Series, cv) -> tuple[pd.DataFrame, pd.Series, list]:
    '''Validação temporal: métricas por fold, previsões fora da amostra e variáveis escolhidas em cada fold.'''
    linhas, prev, escolhidas = [], pd.Series(np.nan, index = y.index), []
    for i, (tr, te) in enumerate(cv.split(X), start = 1):
        m = modelo.fit(X.iloc[tr], y.iloc[tr])
        p = m.predict(X.iloc[te])
        prev.iloc[te] = p
        sel = m.named_steps.get('sel')
        escolhidas.append(set(X.columns[sel.get_support()]) if sel is not None else set(X.columns))
        erro = y.iloc[te] - p
        linhas.append({'fold': i, 'MAE': erro.abs().mean(), 'RMSE': np.sqrt((erro ** 2).mean()), 'n_var': len(escolhidas[-1])})
    return pd.DataFrame(linhas).set_index('fold'), prev, escolhidas


def avaliar_baseline(coluna: str, X: pd.DataFrame, y: pd.Series, cv) -> tuple[pd.DataFrame, pd.Series]:
    '''Baseline ingénuo: a previsão é a própria variável (ex.: lag_1). Mesmos folds de teste.'''
    linhas, prev = [], pd.Series(np.nan, index = y.index)
    for i, (_, te) in enumerate(cv.split(X), start = 1):
        p = X[coluna].iloc[te]
        prev.iloc[te] = p
        erro = y.iloc[te] - p
        linhas.append({'fold': i, 'MAE': erro.abs().mean(), 'RMSE': np.sqrt((erro ** 2).mean()), 'n_var': 1})
    return pd.DataFrame(linhas).set_index('fold'), prev
