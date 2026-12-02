#!/usr/bin/env python3
'''LusoEnergia — tratamento de dados em falta (Parte I).

Implementa a estratégia proposta na secção 3.5 do notebook, com decisão por duração da lacuna:

    até 3 h      -> interpolação linear no tempo
    3 h a 24 h   -> perfil sazonal (mediana mês x tipo de dia x hora)
    > 24 h       -> NÃO imputar: fica NaN e o dia é marcado como inválido

As classes curta/média/longa (1 e 3 min, ver classe_lacuna) só descrevem as lacunas: não decidem o método.

O ficheiro bruto nunca é alterado. A saída inclui duas colunas extra:

    estado     : observado | linear | sazonal | nao_imputado   (rastreabilidade de cada minuto)
    dia_valido : False nos dias com minutos 'nao_imputado'     (para excluir das agregações diárias)

Uso (por omissão: lê data/raw/household_power_consumption.txt e grava data/processed/household_tratado.parquet):
    python src/tratamento.py
    python src/tratamento.py --validar

Ficheiros gerados: data/processed/household_tratado.parquet (dados tratados) e
data/processed/household_tratado_lacunas.csv (tabela de lacunas e método aplicado).

Opções úteis: --linear/--sazonal (limites em minutos), --inicio/--fim (substituem a janela do grupo),
--validar (simula lacunas artificiais para validar os limiares).
'''
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------------
# Configuração
# --------------------------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parents[1]  # pasta do projeto
SEED = 53589 + 54086  # soma dos números de aluno
COLUNAS = [
    'Global_active_power',
    'Global_reactive_power',
    'Voltage',
    'Global_intensity',
    'Sub_metering_1',
    'Sub_metering_2',
    'Sub_metering_3',
]
SUBMEDICOES = ['Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
CONTINUAS = [c for c in COLUNAS if c not in SUBMEDICOES]
ESTADOS = ['observado', 'linear', 'sazonal', 'nao_imputado']


def janela_do_grupo() -> tuple[pd.Timestamp, pd.Timestamp]:
    '''Janela de 18 meses sorteada com a seed do grupo (código do enunciado).'''
    rng = np.random.default_rng(SEED)
    inicio = pd.Timestamp(rng.choice(pd.date_range('2007-01-01', '2009-05-01', freq = 'MS')))
    return inicio, inicio + pd.DateOffset(months = 18)


# --------------------------------------------------------------------------------------------
# 1.1 Carregamento e validação (Parte I do notebook)
# --------------------------------------------------------------------------------------------
def validar_dados(df: pd.DataFrame) -> None:
    '''Asserts de validação (falham ruidosamente se o contrato dos dados for violado).'''
    # 1. índice temporal, único e ordenado
    assert isinstance(df.index, pd.DatetimeIndex), 'índice não é DatetimeIndex'
    assert df.index.is_unique, 'índice temporal com duplicados'
    assert df.index.is_monotonic_increasing, 'índice temporal não ordenado'
    # 2. resolução de 1 minuto exata (sem segundos)
    assert (df.index == df.index.floor('min')).all(), 'há timestamps com segundos'
    # 3. todas as colunas esperadas e numéricas (nenhum '?' ficou como texto)
    assert list(df.columns) == COLUNAS, 'colunas inesperadas'
    assert all(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns), 'coluna não numérica'
    # 4. potências, intensidade e submedições não negativas
    for c in ['Global_active_power', 'Global_reactive_power', 'Global_intensity', *SUBMEDICOES]:
        assert (df[c].dropna() >= 0).all(), f'valores negativos em {c}'
    # 5. tensão fisicamente plausível (rede 230 V ± ~15 %)
    v = df['Voltage'].dropna()
    assert v.between(190, 270).all(), 'tensão fora de [190, 270] V'
    # 6. submedições são contagens inteiras de Wh
    for c in SUBMEDICOES:
        s = df[c].dropna().astype('float64')
        assert (s == s.round()).all(), f'{c} não é inteiro'
    # 7. os NaN surgem em bloco: se falha uma variável, falham todas (falha do registo, não do sensor)
    n_na = df[COLUNAS].isna().sum(axis = 1)
    assert n_na.isin([0, len(COLUNAS)]).all(), 'NaN parciais: a falha não é por linha inteira'
    # 8. consistência física: potência ativa ≤ potência aparente (V·I). A intensidade vem
    #    quantizada a 0,2 A (≈ 0,05 kVA a 240 V), por isso admite-se folga de 5 % + 0,1 kW.
    ok = df.dropna()
    aparente_kva = ok['Voltage'].astype('float64') * ok['Global_intensity'].astype('float64') / 1000
    assert (ok['Global_active_power'] <= aparente_kva * 1.05 + 0.1).all(), \
        'potência ativa excede a potência aparente além da tolerância de quantização'


def carregar_dados(caminho: str | Path, inicio = None, fim = None, validar: bool = True) -> pd.DataFrame:
    '''Lê o ficheiro bruto da UCI e devolve um DataFrame tipado com DatetimeIndex.

    - separador ';' ; sentinela '?' → NaN (via ``na_values``)
    - colunas Date (dd/mm/aaaa) e Time (hh:mm:ss) em texto são fundidas num único índice
    - ``inicio``/``fim`` opcionais restringem à janela [inicio, fim)
    O ficheiro bruto nunca é modificado.
    '''
    caminho = Path(caminho)
    leitura_dtypes = {c: 'float32' for c in COLUNAS[:4]} | {c: 'float32' for c in SUBMEDICOES}
    bruto = pd.read_csv(
        caminho, sep = ';', na_values = '?', dtype = {'Date': 'string', 'Time': 'string', **leitura_dtypes},
    )
    idx = pd.to_datetime(bruto.pop('Date') + ' ' + bruto.pop('Time'), format = '%d/%m/%Y %H:%M:%S')
    bruto.index = pd.DatetimeIndex(idx, name = 'datahora')
    # sub-medições: float32 → Int16 nullable (são contagens inteiras de Wh)
    for c in SUBMEDICOES:
        bruto[c] = bruto[c].round().astype('Int16')
    df = bruto[COLUNAS].sort_index()
    if inicio is not None or fim is not None:
        df = df.loc[(df.index >= (inicio or df.index.min())) & (df.index < (fim or df.index.max() + pd.Timedelta('1min')))]
    if validar:
        validar_dados(df)
    return df


# --------------------------------------------------------------------------------------------
# 1.2 Lacunas (Parte I do notebook)
# --------------------------------------------------------------------------------------------
def lacunas(df: pd.DataFrame, coluna: str = 'Global_active_power') -> pd.DataFrame:
    '''Tabela de lacunas consecutivas (início, fim, duração em minutos).'''
    na = df[coluna].isna()
    bloco = (na != na.shift()).cumsum()
    g = df.index.to_series().groupby(bloco[na])
    out = pd.DataFrame({'inicio': g.min(), 'fim': g.max(), 'minutos': g.size()}).reset_index(drop = True)
    return out.sort_values('inicio').reset_index(drop = True)


def classe_lacuna(minutos: pd.Series, curto: int = 1, medio: int = 3) -> pd.Series:
    '''Classifica lacunas: curta (≤ curto min), média (≤ medio min) ou longa (> medio min).

    Limiares por omissão: 1 min e 3 min.'''
    return pd.cut(minutos, [0, curto, medio, np.inf], labels = ['curta', 'média', 'longa'])


# --------------------------------------------------------------------------------------------
# Tratamento
# --------------------------------------------------------------------------------------------
def perfil_sazonal(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    '''Perfis sazonais (mediana) calculados só com dados observados.

    Devolve (perfil completo mês x tipo de dia x hora, perfil de recurso tipo de dia x hora).
    O de recurso cobre combinações mês/tipo/hora sem observações.
    '''
    obs = df.astype('float64')
    tipo = (obs.index.day_of_week >= 5).astype(int)  # 0 = dia útil, 1 = fim de semana
    completo = obs.groupby([obs.index.month, tipo, obs.index.hour]).median()
    recurso = obs.groupby([tipo, obs.index.hour]).median()
    return completo, recurso


def _valores_sazonais(idx: pd.DatetimeIndex, completo: pd.DataFrame, recurso: pd.DataFrame) -> pd.DataFrame:
    '''Valor do perfil sazonal para cada instante de `idx` (com recurso quando falta a combinação).'''
    tipo = (idx.day_of_week >= 5).astype(int)
    v = completo.reindex(pd.MultiIndex.from_arrays([idx.month, tipo, idx.hour]))
    v.index = idx
    r = recurso.reindex(pd.MultiIndex.from_arrays([tipo, idx.hour]))
    r.index = idx
    return v.fillna(r)


def tratar(df: pd.DataFrame, limite_linear: int = 180, limite_sazonal: int = 1440) -> tuple[pd.DataFrame, pd.DataFrame]:
    '''Aplica a estratégia por duração. Devolve (df tratado + estado + dia_valido, tabela de lacunas).'''
    lac = lacunas(df)
    lac['classe'] = classe_lacuna(lac.minutos).astype(str)

    # Lacunas que tocam as extremidades da janela não têm vizinho de um dos lados: a interpolação
    # não as resolve, por isso passam para o perfil sazonal (se não passarem de limite_sazonal).
    na_borda = (lac.inicio == df.index[0]) | (lac.fim == df.index[-1])
    lac['metodo'] = np.select(
        [lac.minutos > limite_sazonal, (lac.minutos <= limite_linear) & ~na_borda],
        ['nao_imputado', 'linear'],
        default = 'sazonal',
    )

    n = len(df)
    codigo = np.zeros(n, dtype = 'int8')  # 0 = observado
    for _, g in lac.iterrows():
        codigo[df.index.slice_indexer(g.inicio, g.fim)] = ESTADOS.index(g.metodo)
    estado = pd.Series(pd.Categorical.from_codes(codigo, categories = ESTADOS), index = df.index, name = 'estado')

    # Cálculos em float64; o dtype original é reposto no fim
    trab = df.astype('float64')
    linear = trab.interpolate(method = 'time', limit_area = 'inside')
    completo, recurso = perfil_sazonal(df)
    sazonal = _valores_sazonais(df.index, completo, recurso)

    m_lin = (estado == 'linear').to_numpy()
    m_saz = (estado == 'sazonal').to_numpy()
    trab.loc[m_lin] = linear.loc[m_lin]
    trab.loc[m_saz] = sazonal.loc[m_saz]

    out = pd.DataFrame(index = df.index)
    for c in CONTINUAS:
        out[c] = trab[c].astype('float32')
    for c in SUBMEDICOES:
        out[c] = trab[c].round().astype('Int16')  # contagens inteiras de Wh; NaN -> <NA>
    out = out[COLUNAS]
    out['estado'] = estado

    # Dia inválido = tem pelo menos um minuto que ficou por imputar (lacunas acima de limite_sazonal)
    por_imputar = (estado == 'nao_imputado')
    out['dia_valido'] = ~por_imputar.groupby(df.index.normalize()).transform('any')
    return out, lac


# --------------------------------------------------------------------------------------------
# Validação dos limiares por simulação (lacunas artificiais)
# --------------------------------------------------------------------------------------------
def validar_limiares(
    df: pd.DataFrame,
    duracoes = (5, 30, 60, 120, 180, 360, 720, 1440),
    n_ensaios: int = 200,
    coluna: str = 'Global_active_power',
) -> pd.DataFrame:
    '''Mascara lacunas artificiais de várias durações em zonas totalmente observadas e compara
    interpolação linear vs perfil sazonal (MAE e RMSE em `coluna`).

    Onde o erro sazonal passa a ser menor que o linear está o limite do método linear. Nota: o perfil usa
    todos os dados observados (incluindo o troço mascarado), o que favorece ligeiramente o sazonal;
    com a mediana sobre muitos dias o efeito é pequeno.
    '''
    rng = np.random.default_rng(SEED)
    y = df[coluna].astype('float64')
    obs = y.notna().to_numpy()
    valores = y.to_numpy()
    completo, recurso = perfil_sazonal(df)
    saz_total = _valores_sazonais(df.index, completo, recurso)[coluna].to_numpy()

    # soma acumulada de observados para testar "janela totalmente observada" em O(1)
    cs = np.concatenate([[0], np.cumsum(obs)])
    linhas = []
    for L in duracoes:
        # janela [i-1, i+L] (com vizinhos) totalmente observada
        validos = [i for i in range(1, len(y) - L - 1) if cs[i + L + 1] - cs[i - 1] == L + 2]
        if not validos:
            continue
        inicios = rng.choice(validos, size = min(n_ensaios, len(validos)), replace = False)
        e_lin, e_saz = [], []
        for i in inicios:
            real = valores[i : i + L]
            y0, y1 = valores[i - 1], valores[i + L]
            lin = y0 + (y1 - y0) * np.arange(1, L + 1) / (L + 1)  # grelha uniforme => interp. linear no tempo
            e_lin.append(lin - real)
            e_saz.append(saz_total[i : i + L] - real)
        e_lin, e_saz = np.concatenate(e_lin), np.concatenate(e_saz)
        linhas.append(
            {
                'duracao_min': L,
                'MAE_linear': np.abs(e_lin).mean(),
                'MAE_sazonal': np.abs(e_saz).mean(),
                'RMSE_linear': np.sqrt((e_lin**2).mean()),
                'RMSE_sazonal': np.sqrt((e_saz**2).mean()),
            }
        )
    res = pd.DataFrame(linhas).set_index('duracao_min')
    res['melhor_MAE'] = np.where(res.MAE_linear <= res.MAE_sazonal, 'linear', 'sazonal')
    return res


# --------------------------------------------------------------------------------------------
# Execução
# --------------------------------------------------------------------------------------------
def guardar(df: pd.DataFrame, caminho: Path) -> Path:
    '''Grava em .parquet ou .csv. Sem motor parquet (pyarrow/fastparquet), grava CSV em vez de falhar.

    Devolve o caminho realmente escrito.
    '''
    caminho.parent.mkdir(parents = True, exist_ok = True)
    if caminho.suffix == '.parquet':
        try:
            df.to_parquet(caminho)
            return caminho
        except ImportError:
            caminho = caminho.with_suffix('.csv')
            print(f'\n[aviso] Sem pyarrow/fastparquet: a gravar em CSV ({caminho.name}). '
                  'Para parquet: pip install pyarrow')
    if caminho.suffix == '.csv':
        df.to_csv(caminho, float_format = '%.3f')
        return caminho
    raise SystemExit(f'Extensão não suportada: {caminho.suffix} (usa .parquet ou .csv)')


def ler_tratado(caminho: str | Path) -> pd.DataFrame:
    '''Lê o ficheiro tratado (.csv ou .parquet) e repõe os dtypes (float32, Int16, categoria, bool).'''
    caminho = Path(caminho)
    if caminho.suffix == '.parquet':
        return pd.read_parquet(caminho)
    t = pd.read_csv(caminho, index_col = 'datahora', parse_dates = True, dtype = {c: 'float32' for c in COLUNAS})
    for c in SUBMEDICOES:
        t[c] = t[c].round().astype('Int16')
    t['estado'] = pd.Categorical(t['estado'], categories = ESTADOS)
    t['dia_valido'] = t['dia_valido'].astype(bool)
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', default = RAIZ / 'data/raw/household_power_consumption.txt', help = 'ficheiro bruto da UCI')
    ap.add_argument('--output', default = RAIZ / 'data/processed/household_tratado.parquet', help = 'saída tratada (.csv ou .parquet)')
    ap.add_argument('--linear', type = int, default = 180, help = 'limite da interpolação linear em minutos (3 h)')
    ap.add_argument('--sazonal', type = int, default = 1440, help = 'limite do perfil sazonal em minutos (24 h)')
    ap.add_argument('--inicio', help = 'início da janela (AAAA-MM-DD); por omissão, a janela do grupo')
    ap.add_argument('--fim', help = 'fim exclusivo da janela (AAAA-MM-DD)')
    ap.add_argument('--validar', action = 'store_true', help = 'simula lacunas para validar os limiares')
    a = ap.parse_args()

    ini, fim = janela_do_grupo()
    ini = pd.Timestamp(a.inicio) if a.inicio else ini
    fim = pd.Timestamp(a.fim) if a.fim else fim
    print(f'Janela: {ini:%Y-%m-%d} → {fim:%Y-%m-%d} (exclusivo)')

    df = carregar_dados(a.input, ini, fim)
    print(f"Carregado: {len(df):,} minutos | em falta: {df['Global_active_power'].isna().sum():,}")

    tratado, lac = tratar(df, a.linear, a.sazonal)

    print('\nLacunas por método:')
    print(lac.groupby('metodo').minutos.agg(n_lacunas = 'count', minutos = 'sum').to_string())
    print('\nEstado dos minutos:')
    print(tratado['estado'].value_counts().reindex(ESTADOS).to_string())
    n_dias_inv = tratado.loc[~tratado.dia_valido].index.normalize().nunique()
    print(f'\nDias inválidos (a excluir das agregações diárias): {n_dias_inv}')
    print(f"NaN restantes em Global_active_power: {tratado['Global_active_power'].isna().sum():,} "
          '(só as lacunas não imputadas, de propósito)')

    # Verificações pós-tratamento
    assert tratado.index.equals(df.index), 'o índice não pode mudar'
    assert tratado.loc[tratado.estado != 'nao_imputado', COLUNAS].notna().all().all(), 'ficou NaN por imputar'
    assert (tratado.loc[tratado.estado == 'observado', COLUNAS].fillna(-1).to_numpy()
            == df.loc[tratado.estado == 'observado'].astype('float64').fillna(-1).to_numpy()).all(), \
        'valores observados foram alterados'
    validar_dados(tratado[COLUNAS])  # o contrato dos dados mantém-se após a imputação

    out = Path(a.output)
    assert out.resolve() != Path(a.input).resolve(), 'a saída não pode ser o próprio ficheiro de entrada'
    out = guardar(tratado, out)
    lac_path = out.with_name(out.stem + '_lacunas.csv')
    lac.to_csv(lac_path, index = False)
    print(f'\nGuardado: {out} | {lac_path}')

    if a.validar:
        print('\nValidação dos limiares por simulação (erro em Global_active_power, kW):')
        print(validar_limiares(df).round(3).to_string())


if __name__ == '__main__':
    main()