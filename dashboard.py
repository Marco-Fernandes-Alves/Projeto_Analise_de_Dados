import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / 'src'))
from monitorizacao import EWMA, AlarmeZ, JanelaTemporal, Welford, agregar_fluxo, correr_alarme, eventos_de_alarme, fluxo, so_blocos_completos
from previsao import DIAS_SEMANA, MODELOS, agregar_diario, avaliar, avaliar_baseline, construir_variaveis, tscv
from tratamento import COLUNAS, carregar_dados, janela_do_grupo, ler_tratado, tratar

ROSA, LARANJA, VERDE, CINZA, VERMELHO = '#d63aa8', '#f47230', '#00b894', '#8a8f98', '#c0392b'
VARIAVEIS = {
    'Global_active_power': 'Potência ativa (kW)',
    'Global_reactive_power': 'Potência reativa (kVAr)',
    'Voltage': 'Tensão (V)',
    'Global_intensity': 'Intensidade (A)',
    'Sub_metering_1': 'SM1 cozinha (Wh/min)',
    'Sub_metering_2': 'SM2 lavandaria (Wh/min)',
    'Sub_metering_3': 'SM3 água quente e clima (Wh/min)',
}
NOMES_MODELOS = {'todas (26)': 'Todas as Variáveis', 'embedded (Lasso)': 'Lasso', 'wrapper (RFE)': 'RFE', 'filter (MI)': 'MI'}
BASELINES = {'lag_1': 'Amanhã = Hoje', 'lag_7': 'Igual há 7 dias', 'mm_7': 'Média dos últimos 7 dias'}
NOMES_VARIAVEIS = {
    'lag_1': 'Consumo da véspera', 'lag_2': 'Consumo de há 2 dias', 'lag_7': 'Consumo de há 7 dias',
    'mm_3': 'Média dos últimos 3 dias', 'mm_7': 'Média dos últimos 7 dias', 'mm_28': 'Média dos últimos 28 dias', 'dp_7': 'Variação nos últimos 7 dias',
    'SM1_lag1': 'Cozinha na véspera', 'SM2_lag1': 'Lavandaria na véspera', 'SM3_lag1': 'Água quente e clima na véspera', 'resto_lag1': 'Não submedido na véspera',
    'noite_lag1': 'Madrugada da véspera', 'pico_lag1': 'Pico horário da véspera', 'tensao_lag1': 'Tensão da véspera', 'ausente_lag1': 'Casa vazia na véspera',
    'ds_Ter': 'Terça-feira', 'ds_Qua': 'Quarta-feira', 'ds_Qui': 'Quinta-feira', 'ds_Sex': 'Sexta-feira', 'ds_Sáb': 'Sábado', 'ds_Dom': 'Domingo',
    'ano_sin': 'Época do ano (seno)', 'ano_cos': 'Época do ano (cosseno)', 'feriado': 'Feriado', 'vespera_feriado': 'Véspera de feriado', 'pos_feriado': 'Dia a seguir a feriado',
}
ESTACOES = {12: 'Inverno', 1: 'Inverno', 2: 'Inverno', 3: 'Primavera', 4: 'Primavera', 5: 'Primavera',
            6: 'Verão', 7: 'Verão', 8: 'Verão', 9: 'Outono', 10: 'Outono', 11: 'Outono'}
HORAS = [f'{m // 60:02d}:{m % 60:02d}' for m in range(15, 1441, 15)]          # fim de cada bloco de 15 min ('24:00' = dia completo)
MESES = ['Jan', 'Fev', 'Mar', 'Abr', 'Mai', 'Jun', 'Jul', 'Ago', 'Set', 'Out', 'Nov', 'Dez']


# --------------------------------------------------------------------------------------------
# Dados e cálculos (guardados em cache: só correm uma vez)
# --------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner = 'A ler os dados…')
def dados_tratados() -> pd.DataFrame:
    ficheiro = RAIZ / 'data/processed/household_tratado.parquet'
    if ficheiro.exists():
        return ler_tratado(ficheiro)
    return tratar(carregar_dados(RAIZ / 'data/raw/household_power_consumption.txt', *janela_do_grupo()))[0]


@st.cache_resource
def dados_observados() -> pd.DataFrame:
    '''Só as leituras reais (minutos imputados ficam NaN), como nas Partes I e II.'''
    t = dados_tratados()
    return t[COLUNAS].astype('float64').where(t['estado'] == 'observado')


@st.cache_data
def tabela_diaria() -> pd.DataFrame:
    return agregar_diario(dados_tratados())


@st.cache_data
def serie_agregada(variavel: str, granularidade: str) -> pd.Series:
    '''Médias por hora (≥ 45 min lidos), por dia (≥ 90 % do dia) ou por mês.'''
    regra, minimo = {'Horária': ('h', 45), 'Diária': ('D', 1296), 'Mensal': ('MS', 1)}[granularidade]
    a = dados_observados()[variavel].resample(regra).agg(['mean', 'count'])
    return a['mean'].where(a['count'] >= minimo)


@st.cache_data
def projecao_pca() -> tuple[pd.DataFrame, np.ndarray]:
    '''PCA dos perfis diários (24 médias horárias padronizadas), com os mesmos passos da Parte II.'''
    h = serie_agregada('Global_active_power', 'Horária').dropna().to_frame('kW')
    m = h.assign(dia = h.index.normalize(), hora = h.index.hour).pivot(index = 'dia', columns = 'hora', values = 'kW').reindex(columns = range(24))
    m = m.loc[m.notna().sum(axis = 1) >= 20]
    m = m.fillna(m.median(axis = 0))
    pca = PCA()
    p = pd.DataFrame(pca.fit_transform(StandardScaler().fit_transform(m))[:, :2], index = m.index, columns = ['PC1', 'PC2'])
    p['Tipo de dia'] = np.where(p.index.day_of_week < 5, 'Dia útil', 'Fim de semana')
    p['Estação'] = p.index.month.map(ESTACOES)
    p['Dia da semana'] = [DIAS_SEMANA[d] for d in p.index.day_of_week]
    p['kWh'] = tabela_diaria()['kWh'].reindex(p.index)
    return p, pca.explained_variance_ratio_


@st.cache_data(show_spinner = 'A treinar os modelos da Parte III…')
def previsoes():
    dia = tabela_diaria()
    dados = construir_variaveis(dia).join(dia['kWh'].rename('y')).dropna()
    X, y = dados.drop(columns = 'y'), dados['y']
    mae, prev, escolhidas = {}, {}, {}
    for nome, modelo in MODELOS.items():
        r, prev[nome], escolhidas[nome] = avaliar(modelo, X, y, tscv)
        mae[nome] = r['MAE']
    for col in BASELINES:
        r, prev[col] = avaliar_baseline(col, X, y, tscv)
        mae[col] = r['MAE']
    fold = pd.Series(np.nan, index = y.index)
    for i, (_, te) in enumerate(tscv.split(X), start = 1):
        fold.iloc[te] = i
    return y, pd.DataFrame(prev), fold, pd.DataFrame(mae).T, escolhidas, list(X.columns)


@st.cache_data
def blocos_15min() -> pd.Series:
    serie = dados_tratados()['Global_active_power']
    return pd.Series({t: m for t, m in so_blocos_completos(agregar_fluxo(fluxo(serie), 15), 8)}, name = 'kW')


@st.cache_data(show_spinner = 'A repetir o fluxo com Welford, janela de 60 min e EWMA…')
def replay_estimadores() -> pd.DataFrame:
    '''Passa todas as leituras, uma a uma, pelos estimadores incrementais da Parte IV.'''
    serie = dados_tratados()['Global_active_power']
    glob, jan, ew, linhas = Welford(), JanelaTemporal(60), EWMA(alpha = 2 / (60 + 1)), []
    for t, x in fluxo(serie):
        if not np.isnan(x):
            glob.atualizar(x)
        jan.atualizar(t, x)
        ew.atualizar(x)
        linhas.append((x, jan.media if jan.n else np.nan, ew.media, glob.media))
    return pd.DataFrame(linhas, index = serie.index, columns = ['kW', 'janela', 'ewma', 'welford'])


@st.cache_data(show_spinner = 'A recalcular os alarmes…')
def alarmes(janela: int, limiar: float, contexto: bool, persistencia: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    res = correr_alarme(fluxo(blocos_15min()), AlarmeZ(janela = janela, limiar = limiar, contexto = contexto, persistencia = persistencia))
    return res, eventos_de_alarme(res)


@st.cache_data
def curva_limiares(janela: int, contexto: bool, persistencia: int) -> pd.Series:
    '''Eventos por semana para cada limiar. O z não depende do limiar: calcula-se uma vez e repete-se só a decisão.'''
    res = alarmes(janela, 3.5, contexto, persistencia)[0]
    n = {}
    for k in np.arange(2, 8.01, 0.5):
        seguidos = (res['z'].abs() > k).astype(int).rolling(persistencia).sum()
        n[float(k)] = len(eventos_de_alarme(res.assign(alarme = seguidos == persistencia)))
    return pd.Series(n) / semanas()


def semanas() -> float:
    b = blocos_15min()
    return (b.index[-1] - b.index[0]) / pd.Timedelta('7D')


# --------------------------------------------------------------------------------------------
# Apresentação
# --------------------------------------------------------------------------------------------
def num(x: float, casas: int = 1) -> str:
    '''Número com vírgula decimal e espaço nos milhares.'''
    return '—' if pd.isna(x) else f'{x:,.{casas}f}'.replace(',', ' ').replace('.', ',')


def mostrar(fig: go.Figure, altura: int = 380, y: str = '', x: str = '', zero: bool = False, horas: bool = False) -> None:
    fig.update_layout(height = altura, margin = dict(l = 10, r = 10, t = 10, b = 10), template = 'plotly_white', separators = ', ',
                      hovermode = fig.layout.hovermode or 'x unified', legend = dict(orientation = 'h', y = 1.02, yanchor = 'bottom', x = 0),
                      font = dict(color = '#333333', size = 13))
    fig.update_yaxes(title = y, gridcolor = '#ececec', rangemode = 'tozero' if zero else 'normal')
    fig.update_xaxes(title = x, gridcolor = '#f4f4f4', automargin = True, ticklabelstandoff = 10)
    if isinstance(fig.data[0].x[0], (pd.Timestamp, datetime, np.datetime64)):
        fig.update_xaxes(hoverformat = '%d/%m/%Y %H:%M' if horas else '%d/%m/%Y', tickformatstops = [
            dict(dtickrange = [None, 86_399_999], value = '%H:%M\n%d/%m/%y'), dict(dtickrange = [86_400_000, 'M1'], value = '%d/%m/%y'), dict(dtickrange = ['M1', None], value = '%m/%Y')])
    st.plotly_chart(fig, width = 'stretch', theme = None)


def pagina_geral() -> None:
    st.title('Visão geral e qualidade dos dados')
    t, obs, dia = dados_tratados(), dados_observados(), tabela_diaria()
    falta = obs['Global_active_power'].isna()
    por_dia = falta.groupby(falta.index.normalize()).mean()
    st.caption(f'Janela do grupo: {t.index[0]:%d/%m/%Y} a {t.index[-1]:%d/%m/%Y} ({len(por_dia)} dias, {num(len(t), 0)} minutos)')

    c = st.columns(4)
    c[0].metric('Consumo médio diário', f'{num(dia.kWh.mean())} kWh', help = 'Média dos dias válidos.', border = True)
    c[1].metric('Minutos em falta', f'{num(100 * falta.mean(), 2)} %', help = f'{num(falta.sum(), 0)} minutos sem leitura.', border = True)
    c[2].metric('Dias sem leituras', f'{(por_dia == 1).sum()}', help = 'Dias em que faltam todos os minutos.', border = True)
    c[3].metric('Dias inválidos', f'{dia.kWh.isna().sum()}', help = 'Dias com minutos por imputar (lacuna acima de 24 h); ficam fora das médias.', border = True)

    st.subheader('Consumo por dia')
    fig = go.Figure(go.Scatter(x = dia.index, y = dia['kWh'], line = dict(color = ROSA, width = 1.5), name = 'kWh por dia',
                               hovertemplate = '%{y:.1f} kWh<extra></extra>'))
    for d in dia.index[dia['kWh'].isna()]:
        fig.add_vrect(x0 = d, x1 = d + pd.Timedelta('1D'), fillcolor = VERMELHO, opacity = .25, line_width = 0)
    mostrar(fig, 320, 'kWh por dia', zero = True)
    st.caption('A faixa vermelha (abril de 2007) marca os dias inválidos da lacuna de 2,6 dias, que não foi imputada.')

    a, b = st.columns(2)
    with a:
        st.subheader('Dias com leituras em falta')
        tab = por_dia[por_dia > 0].sort_values(ascending = False)
        st.dataframe(pd.DataFrame({'dia': tab.index.strftime('%d/%m/%Y'), '% em falta': (100 * tab.values).round(2)}), hide_index = True, width = 'stretch', height = 280)
    with b:
        st.subheader('O que foi feito a cada minuto')
        nomes = {'observado': 'Leitura real', 'linear': 'Interpolação linear (até 3 h)', 'sazonal': 'Perfil sazonal (3 h a 24 h)', 'nao_imputado': 'Não imputado (mais de 24 h)'}
        n = t['estado'].value_counts().reindex(list(nomes), fill_value = 0)
        st.dataframe(pd.DataFrame({'tratamento': list(nomes.values()), 'minutos': n.values, '% do total': (100 * n.values / len(t)).round(3)}), hide_index = True, width = 'stretch')


def pagina_padroes() -> None:
    st.title('Padrões de consumo')
    c = st.columns([1, 1, 1.4])
    gran = c[0].segmented_control('Granularidade', ['Horária', 'Diária', 'Mensal'], default = 'Diária', required = True)
    var = c[1].selectbox('Variável', list(VARIAVEIS), format_func = VARIAVEIS.get)
    ini, fim = dados_tratados().index[0].date(), dados_tratados().index[-1].date()
    datas = c[2].date_input('Intervalo de datas', (ini, fim), min_value = ini, max_value = fim, format = 'DD/MM/YYYY')
    if len(datas) < 2:
        st.info('Escolhe também a data final do intervalo.')
        return
    s = serie_agregada(var, gran).loc[str(datas[0]): str(datas[1])]
    if gran == 'Mensal':
        s = serie_agregada(var, gran).loc[str(pd.Timestamp(datas[0]).replace(day = 1)): str(datas[1])]
        st.caption('Os meses nas pontas do intervalo entram completos.')
    if s.dropna().empty:
        st.warning('Não há leituras suficientes neste intervalo.')
        return

    st.subheader('Evolução no tempo')
    modo = 'lines+markers' if len(s) < 60 else 'lines'
    mostrar(go.Figure(go.Scatter(x = s.index, y = s, mode = modo, line = dict(color = ROSA, width = 1.5), hovertemplate = '%{y:.3g}<extra></extra>')),
            320, VARIAVEIS[var], zero = var != 'Voltage', horas = gran == 'Horária')

    chave, rotulos, eixo = {'Horária': (s.index.hour, {h: f'{h} h' for h in range(24)}, 'hora do dia'),
                            'Diária': (s.index.day_of_week, dict(enumerate(DIAS_SEMANA)), 'dia da semana'),
                            'Mensal': (s.index.month, dict(enumerate(MESES, start = 1)), 'mês')}[gran]
    st.subheader(f'Sazonalidade por {eixo}')
    fig = go.Figure()
    if gran == 'Mensal':                                               # 1 ou 2 valores por mês: mostram-se os anos em separado
        for ano, cor, simb in [(2007, ROSA, 'circle'), (2008, LARANJA, 'diamond')]:
            a = s[s.index.year == ano]
            a = a.set_axis(a.index.month).reindex(list(rotulos))
            if a.notna().any():
                fig.add_scatter(x = list(rotulos.values()), y = a, mode = 'lines+markers', name = str(ano), line = dict(color = cor, width = 2), marker = dict(symbol = simb, size = 8),
                                hovertemplate = '%{y:.3g}')
    else:
        q = s.groupby(chave).quantile([.25, .5, .75]).unstack().reindex(list(rotulos))
        q.index = [rotulos[k] for k in q.index]
        fig.add_scatter(x = q.index, y = q[.75], mode = 'lines', line = dict(width = 0), showlegend = False, hoverinfo = 'skip')
        fig.add_scatter(x = q.index, y = q[.25], mode = 'lines', line = dict(width = 0), fill = 'tonexty', fillcolor = 'rgba(214,58,168,.15)', name = 'metade central dos valores (P25–P75)', hoverinfo = 'skip')
        fig.add_scatter(x = q.index, y = q[.5], mode = 'lines+markers', line = dict(color = ROSA, width = 2), name = 'mediana', hovertemplate = 'mediana %{y:.3g}<extra></extra>')
    fig.update_xaxes(categoryorder = 'array', categoryarray = list(rotulos.values()))
    mostrar(fig, 340, VARIAVEIS[var], eixo, zero = var != 'Voltage')

    st.subheader('Perfis diários (PCA)')
    p, v = projecao_pca()
    cor = st.segmented_control('Cor', ['Tipo de dia', 'Estação'], default = 'Tipo de dia', required = True)
    nomes = {'Tipo de dia': ['Dia útil', 'Fim de semana'], 'Estação': ['Inverno', 'Verão', 'Primavera', 'Outono']}[cor]
    fig = go.Figure()
    for nome, c_, simb in zip(nomes, [ROSA, LARANJA, VERDE, CINZA], ['circle', 'diamond', 'square', 'x']):
        d = p[p[cor] == nome]
        fig.add_scatter(x = d['PC1'], y = d['PC2'], mode = 'markers', name = nome, marker = dict(color = c_, size = 8, symbol = simb, opacity = .75, line = dict(color = 'white', width = 1)),
                        customdata = np.column_stack([d.index.strftime('%d/%m/%Y'), d['Dia da semana'], d['Tipo de dia'], d['Estação'], d['kWh'].round(1)]),
                        hovertemplate = '<b>%{customdata[0]}</b> (%{customdata[1]})<br>%{customdata[2]}, %{customdata[3]}<br>%{customdata[4]} kWh<extra></extra>')
    fig.update_layout(hovermode = 'closest')
    mostrar(fig, 480, f'PC2: madrugada vs. resto do dia ({num(100 * v[1])} %)', f'PC1: nível global de consumo ({num(100 * v[0])} %)')
    st.caption(f'Cada ponto é um dia ({len(p)} dias). Estes dois eixos guardam {num(100 * v[:2].sum())} % da variação dos perfis. '
               'A projeção usa sempre a janela toda: não depende dos filtros acima.')


def pagina_previsao() -> None:
    st.title('Previsão do dia seguinte')
    y, prev, fold, mae, escolhidas, colunas = previsoes()
    ordem = mae.loc[list(MODELOS)].mean(axis = 1).sort_values().index.tolist()
    c = st.columns(3)
    modelo = c[0].selectbox('Modelo', ordem, format_func = NOMES_MODELOS.get, help = 'Ordenados pelo erro médio nos 5 períodos de teste.')
    base = c[1].selectbox('Baseline', list(BASELINES), format_func = BASELINES.get, help = 'Previsão simples, sem modelo, que serve de comparação.')
    nome_mod, nome_base = NOMES_MODELOS[modelo], BASELINES[base]
    fora = prev.index[fold.notna()]
    dia = c[2].date_input('Dia a prever', fora[-1].date(), min_value = fora[0].date(), max_value = fora[-1].date(), format = 'DD/MM/YYYY')

    d, k = pd.Timestamp(dia), st.columns(4)
    if d in fora:
        k[0].metric(f'Previsto para {d:%d/%m/%Y}', f'{num(prev.loc[d, modelo])} kWh', border = True)
        k[1].metric('Real', f'{num(y[d])} kWh', border = True)
        k[2].metric('Baseline', f'{num(prev.loc[d, base])} kWh', border = True)
        k[3].metric('Erro do modelo', f'{num(abs(y[d] - prev.loc[d, modelo]))} kWh', border = True, help = f'Erro do baseline neste dia: {num(abs(y[d] - prev.loc[d, base]))} kWh')
    else:
        st.info('Este dia não tem previsão: está junto de um dia inválido.')

    m_mod, m_base = mae.loc[modelo].mean(), mae.loc[base].mean()
    dif, sentido = round(100 * (1 - m_mod / m_base)), 'menos' if m_mod < m_base else 'mais'
    conclusao = 'o erro é **praticamente o mesmo**' if dif == 0 else f'o modelo erra **{num(abs(dif), 0)} % {sentido}**'
    st.markdown(f'Em média, nos 5 períodos de teste, o modelo erra **{num(m_mod, 2)} kWh/dia** e o baseline **{num(m_base, 2)} kWh/dia**: '
                f'{conclusao}.')
    st.subheader('Previsto vs. real')
    fig = go.Figure()
    for s, nome, cor, traco in [(y[fora], 'real', CINZA, 'solid'), (prev.loc[fora, base], f'baseline: {nome_base}', LARANJA, 'dot'), (prev.loc[fora, modelo], f'previsto: {nome_mod}', ROSA, 'solid')]:
        fig.add_scatter(x = fora, y = s, name = nome, line = dict(color = cor, width = 2 if cor == ROSA else 1.5, dash = traco), hovertemplate = '%{y:.1f} kWh')
    fig.add_vline(x = d, line = dict(color = '#333333', width = 1, dash = 'dash'))
    mostrar(fig, 380, 'kWh por dia', zero = True)
    st.caption('Cada previsão usa só dados de dias anteriores; a linha tracejada é o dia escolhido.')

    a, b = st.columns([1, 1.25])
    with a:
        st.subheader('Erro por período')
        modo = st.segmented_control('Agrupar por', ['Mês', 'Período de teste'], default = 'Mês', required = True)
        grupo = fora.strftime('%Y-%m') if modo == 'Mês' else fold[fora].astype(int).map(lambda f: f'Período {f}').to_numpy()
        erro = pd.DataFrame({f'modelo: {nome_mod}': (y[fora] - prev.loc[fora, modelo]).abs(), f'baseline: {nome_base}': (y[fora] - prev.loc[fora, base]).abs()}).groupby(grupo).mean()
        rot = [f'{MESES[int(g[5:]) - 1]}-{g[2:4]}' for g in erro.index] if modo == 'Mês' else list(erro.index)
        fig = go.Figure([go.Bar(x = rot, y = erro[col], name = col, marker = dict(color = cor, cornerradius = 4), hovertemplate = '%{y:.2f} kWh') for col, cor in zip(erro, [ROSA, LARANJA])])
        fig.update_layout(bargap = .25, bargroupgap = .08)
        mostrar(fig, 400, 'Erro médio (kWh/dia)', zero = True)
        st.caption('Erro médio: diferença entre previsto e real, sem sinal (MAE). Cada período de teste tem 60 dias.')
    with b:
        st.subheader('Variáveis selecionadas')
        st.caption('Em que percentagem dos 5 treinos cada método escolheu a variável. «Todas as Variáveis» usa as 26. «Véspera» é o dia anterior ao previsto.')
        metodos = [m for m in MODELOS if not m.startswith('todas')]
        freq = pd.DataFrame({NOMES_MODELOS[m]: {v: 100 * np.mean([v in s for s in escolhidas[m]]) for v in colunas} for m in metodos})
        freq = freq.loc[freq.mean(axis = 1).sort_values(ascending = False, kind = 'stable').index].rename(index = NOMES_VARIAVEIS).rename_axis('variável').reset_index()
        barra = st.column_config.ProgressColumn(width = 95, format = '%.0f %%', min_value = 0, max_value = 100)
        st.dataframe(freq, hide_index = True, width = 'stretch', height = 440, column_config = {'variável': st.column_config.Column(width = 215)} | {NOMES_MODELOS[m]: barra for m in metodos})
    with st.expander('Tabela: erro médio (kWh/dia) de todos os modelos e baselines, por período de teste'):
        tab = mae.rename(index = NOMES_MODELOS | {b_: f'Baseline: {nome}' for b_, nome in BASELINES.items()}, columns = lambda f: f'Período {f}')
        st.dataframe(tab.assign(média = tab.mean(axis = 1)).sort_values('média').round(2), width = 'stretch')


def recomecar() -> None:
    '''Ao carregar em Reproduzir no fim do dia, volta ao início.'''
    if st.session_state['tocar'] and st.session_state['hora'] == '24:00':
        st.session_state['hora'] = HORAS[0]


def painel_replay(dia: pd.Timestamp, res: pd.DataFrame) -> None:
    '''Replay de um dia: as leituras vão aparecendo até à hora escolhida.'''
    if st.session_state.get('tocar'):
        st.session_state['hora'] = HORAS[min(HORAS.index(st.session_state['hora']) + 2, len(HORAS) - 1)]      # avança 30 min
        if st.session_state['hora'] == '24:00':
            st.rerun()                                                 # dia terminado: a página desliga o Reproduzir
    hora = st.select_slider('Hora do replay', HORAS, key = 'hora')
    agora = dia + pd.Timedelta(minutes = 15 * (HORAS.index(hora) + 1))
    r = replay_estimadores().loc[dia: agora - pd.Timedelta('1min')]
    blocos = res.loc[dia: agora - pd.Timedelta('15min')]               # um bloco só se conhece quando fecha
    al = blocos[blocos['alarme']]
    k = st.columns(4)
    k[0].metric('Hora', hora, border = True)
    k[1].metric('Média 60 min', f'{num(r.janela.iloc[-1], 2)} kW', border = True)
    k[2].metric('EWMA', f'{num(r.ewma.iloc[-1], 2)} kW', border = True, help = 'Média que dá mais peso às leituras recentes.')
    k[3].metric('Blocos em alarme até agora', len(al), border = True)
    fig = go.Figure()
    for col, nome, cor, larg, traco in [('kW', 'leitura ao minuto', '#c4c8ce', 1, 'solid'), ('janela', 'média móvel 60 min', ROSA, 2, 'solid'),
                                        ('ewma', 'EWMA (α = 2/61)', LARANJA, 2, 'solid'), ('welford', 'média global (Welford)', '#333333', 1.5, 'dash')]:
        fig.add_scatter(x = r.index, y = r[col], name = nome, line = dict(color = cor, width = larg, dash = traco), hovertemplate = '%{y:.2f} kW')
    fig.add_scatter(x = al.index, y = al['kW'], mode = 'markers', name = 'alarme', marker = dict(color = VERMELHO, size = 11, symbol = 'triangle-up', line = dict(color = 'white', width = 1)),
                    customdata = al['z'], hovertemplate = 'ALARME: %{y:.2f} kW, z = %{customdata:.1f}')
    fig.update_xaxes(range = [dia, dia + pd.Timedelta('1D')])
    mostrar(fig, 400, 'Potência ativa (kW)', zero = True, horas = True)


def pagina_monitorizacao() -> None:
    st.title('Monitorização')
    c = st.columns([1.3, 1, 1, 1])
    tipo = c[0].segmented_control('Referência do z-score', ['Contextual', 'Simples'], default = 'Contextual', required = True,
                                  help = 'Contextual: mesmo quarto de hora em dias do mesmo tipo. Simples: últimas horas.')
    contexto = tipo == 'Contextual'
    if contexto:
        janela = c[1].slider('Janela (dias)', 7, 56, 28, 7)
    else:
        janela = c[1].slider('Janela (horas)', 6, 72, 24, 6) * 4       # 4 blocos de 15 min por hora
    limiar = c[2].slider('Limiar do z-score', 2.0, 8.0, 4.0 if contexto else 3.5, 0.5, key = f'limiar_{tipo}', help = 'Quantos desvios-padrão acima ou abaixo do habitual fazem disparar o alarme.')
    persist = c[3].slider('Blocos seguidos para alarmar', 1, 4, 2 if contexto else 1, key = f'persist_{tipo}', help = 'Cada bloco são 15 minutos.')
    res, ev = alarmes(janela, limiar, contexto, persist)

    k = st.columns(3)
    k[0].metric('Alarmes na janela toda', num(len(ev), 0), border = True, help = 'Alarmes a menos de 1 h uns dos outros contam como um só.')
    k[1].metric('Alarmes por semana', num(len(ev) / semanas()), border = True)
    k[2].metric('Dias com alarme', num(ev['inicio'].dt.normalize().nunique() if len(ev) else 0, 0), border = True)

    a, b = st.columns(2)
    with a:
        st.subheader('Efeito do limiar')
        curva = curva_limiares(janela, contexto, persist)
        fig = go.Figure(go.Scatter(x = curva.index, y = curva, mode = 'lines+markers', line = dict(color = ROSA, width = 2), hovertemplate = '%{y:.1f} por semana<extra></extra>'))
        fig.add_vline(x = limiar, line = dict(color = '#333333', width = 1, dash = 'dash'))
        mostrar(fig, 300, 'alarmes por semana', 'limiar do z-score', zero = True)
    with b:
        st.subheader('Alarmes por mês')
        meses = pd.date_range(*janela_do_grupo(), freq = 'MS', inclusive = 'left')
        n = pd.Series(1, index = pd.DatetimeIndex(ev['inicio'])).resample('MS').sum().reindex(meses, fill_value = 0) if len(ev) else pd.Series(0, index = meses)
        fig = go.Figure(go.Bar(x = [f'{MESES[m.month - 1]}-{m:%y}' for m in meses], y = n.values, marker = dict(color = ROSA, cornerradius = 4), hovertemplate = '%{y} alarmes<extra></extra>'))
        mostrar(fig, 300, 'alarmes', zero = True)

    st.subheader('Replay do fluxo')
    st.session_state.setdefault('hora', '24:00')
    if st.session_state.get('tocar') and st.session_state['hora'] == '24:00':
        st.session_state['tocar'] = False                              # chegou ao fim do dia
    c = st.columns([1, 2, 1])
    dia = pd.Timestamp(c[0].date_input('Dia', datetime(2008, 3, 6).date(), min_value = res.index[0].date(), max_value = res.index[-1].date(), format = 'DD/MM/YYYY'))
    with c[2]:
        st.space('small')
        st.toggle('Reproduzir', key = 'tocar', on_change = recomecar, help = 'Avança meia hora de cada vez.')
    st.fragment(painel_replay, run_every = 0.8 if st.session_state['tocar'] else None)(dia, res)

    with st.expander('Tabela de alarmes'):
        ev[['z_max', 'kW_max']] = ev[['z_max', 'kW_max']].astype(float).round(2)
        st.dataframe(ev.rename(columns = {'inicio': 'início', 'z_max': 'z máximo', 'kW_max': 'kW máximo'}).sort_values('início', ascending = False), hide_index = True, width = 'stretch')


st.set_page_config(page_title = 'LusoEnergia', layout = 'wide')
st.navigation([
    st.Page(pagina_geral, title = 'Visão geral', icon = ':material/dashboard:', default = True),
    st.Page(pagina_padroes, title = 'Padrões de consumo', icon = ':material/insights:'),
    st.Page(pagina_previsao, title = 'Previsão', icon = ':material/online_prediction:'),
    st.Page(pagina_monitorizacao, title = 'Monitorização', icon = ':material/monitor_heart:'),
]).run()
