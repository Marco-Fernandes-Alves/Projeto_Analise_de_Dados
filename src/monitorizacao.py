'''LusoEnergia — monitorização do fluxo (Parte IV).

Funções usadas pelo notebook (Parte IV) e pelo dashboard: estimadores incrementais (Welford, janela
temporal, EWMA), agregação em fluxo e alarmes por z-score e por piso.
'''
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd


def fluxo(serie: pd.Series):
    '''Entrega as leituras uma a uma, por ordem temporal: (instante, valor). Simula a chegada em tempo real.'''
    for t, x in zip(serie.index, serie.to_numpy(dtype = 'float64')):
        yield t, x


class Welford:
    '''Média e variância incrementais (Welford, 1962).'''
    def __init__(self):
        self.n, self.media, self.m2 = 0, 0.0, 0.0

    def atualizar(self, x: float) -> None:
        self.n += 1
        delta = x - self.media
        self.media += delta / self.n
        self.m2 += delta * (x - self.media)

    @property
    def variancia(self) -> float:
        return self.m2 / (self.n - 1) if self.n > 1 else np.nan


class JanelaTemporal:
    '''Média e variância das leituras em (t - duração, t], com Welford de entrada e de saída.'''
    def __init__(self, minutos: int = 60):
        self.duracao = pd.Timedelta(minutes = minutos)
        self.buf = deque()
        self.n, self.media, self.m2 = 0, 0.0, 0.0

    def atualizar(self, t: pd.Timestamp, x: float) -> None:
        while self.buf and t - self.buf[0][0] >= self.duracao:      # remove o que saiu da janela
            _, velho = self.buf.popleft()
            self.n -= 1
            if self.n == 0:
                self.media, self.m2 = 0.0, 0.0
            else:
                delta = velho - self.media
                self.media -= delta / self.n
                self.m2 = max(self.m2 - delta * (velho - self.media), 0.0)
        if np.isnan(x):
            return
        self.buf.append((t, x))
        self.n += 1
        delta = x - self.media
        self.media += delta / self.n
        self.m2 += delta * (x - self.media)

    @property
    def variancia(self) -> float:
        return self.m2 / (self.n - 1) if self.n > 1 else np.nan


class EWMA:
    '''Média e variância com ponderação exponencial: m ← m + α(x − m).'''
    def __init__(self, alpha: float):
        self.alpha, self.media, self.var = alpha, np.nan, 0.0

    def atualizar(self, x: float) -> None:
        if np.isnan(x):
            return
        if np.isnan(self.media):
            self.media = x
            return
        delta = x - self.media
        self.media += self.alpha * delta
        self.var = (1 - self.alpha) * (self.var + self.alpha * delta ** 2)


def agregar_fluxo(leituras, minutos: int = 15):
    '''Recebe (t, x) um a um e emite (início do bloco, média do bloco, nº de leituras válidas) quando o bloco fecha.'''
    passo = minutos * 60 * 10 ** 9
    bloco, soma, n = None, 0.0, 0
    for t, x in leituras:
        b = t.value // passo
        if bloco is not None and b != bloco:
            yield pd.Timestamp(bloco * passo), (soma / n if n else np.nan), n
            soma, n = 0.0, 0
        bloco = b
        if not np.isnan(x):
            soma += x; n += 1
    if bloco is not None:
        yield pd.Timestamp(bloco * passo), (soma / n if n else np.nan), n


def so_blocos_completos(blocos, minimo: int):
    '''Passa (t, média) adiante; blocos com menos de `minimo` leituras viram NaN (ex.: dias da lacuna longa).'''
    for t, m, n in blocos:
        yield t, (m if n >= minimo else np.nan)


class AlarmeZ:
    '''z-score em janela, em fluxo. contexto = False: últimas W leituras; True: mesmo quarto de hora nos últimos W dias do mesmo tipo.
    Alarme quando |z| > limiar em `persistencia` blocos seguidos.'''
    def __init__(self, janela: int = 96, limiar: float = 3.5, contexto: bool = False, persistencia: int = 1, piso_dp: float = 0.1):
        self.W, self.k, self.contexto, self.p, self.piso = janela, limiar, contexto, persistencia, piso_dp
        self.buffers, self.seguidos = {}, 0

    def _buffer(self, t):
        chave = (t.hour * 4 + t.minute // 15, t.day_of_week >= 5) if self.contexto else 'todas'
        return self.buffers.setdefault(chave, deque(maxlen = self.W))

    def atualizar(self, t, x):
        '''Devolve (z, alarme) para a leitura x; só depois a junta à referência.'''
        if np.isnan(x):
            self.seguidos = 0
            return np.nan, False
        buf = self._buffer(t)
        z = np.nan
        if len(buf) >= max(4, self.W // 2):
            a = np.fromiter(buf, float)
            z = (x - a.mean()) / max(a.std(ddof = 1), self.piso)
        buf.append(x)
        self.seguidos = self.seguidos + 1 if (not np.isnan(z) and abs(z) > self.k) else 0
        return z, self.seguidos >= self.p


class AlarmePiso:
    '''Quebra súbita: alarme se a leitura cai abaixo de `fator` × o mínimo dos últimos W blocos (o consumo de espera da casa).
    Leituras em alarme NÃO entram na referência: senão uma quebra baixaria o próprio piso e esconderia a seguinte.'''
    def __init__(self, janela: int = 672, fator: float = 0.7):
        self.buf, self.fator = deque(maxlen = janela), fator

    def atualizar(self, t, x):
        if np.isnan(x):
            return np.nan, False
        alarme = len(self.buf) == self.buf.maxlen and x < self.fator * min(self.buf)
        if not alarme:
            self.buf.append(x)
        return np.nan, alarme


def correr_alarme(leituras, detetor) -> pd.DataFrame:
    linhas = [(t, x, *detetor.atualizar(t, x)) for t, x in leituras]
    return pd.DataFrame(linhas, columns = ['t', 'kW', 'z', 'alarme']).set_index('t')


def eventos_de_alarme(res: pd.DataFrame, juntar: str = '1h') -> pd.DataFrame:
    '''Agrupa alarmes próximos num só evento (o que o operador vê).'''
    a = res[res['alarme']]
    if a.empty:
        return pd.DataFrame(columns = ['inicio', 'fim', 'blocos', 'z_max', 'kW_max'])
    grupo = (a.index.to_series().diff() > pd.Timedelta(juntar)).cumsum()
    return pd.DataFrame({'inicio': a.index.to_series().groupby(grupo).min(), 'fim': a.index.to_series().groupby(grupo).max(),
                         'blocos': a.groupby(grupo).size(), 'z_max': a['z'].groupby(grupo).apply(lambda s: s.loc[s.abs().idxmax()] if s.notna().any() else np.nan),
                         'kW_max': a['kW'].groupby(grupo).max()}).reset_index(drop = True)
