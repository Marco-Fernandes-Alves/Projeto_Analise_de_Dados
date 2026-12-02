# LusoEnergia

Projeto final de Análise de Dados (UBI).

## Instalação

Testado com Python 3.14. Na pasta do projeto:

```
pip install -r requirements.txt
```

**Dados:** o ficheiro `household_power_consumption.txt` (133 MB) não está no repositório, porque passa o limite do GitHub.
Antes de correr o notebook, extrair o `.zip` que está em `data/raw/` para essa mesma pasta:

```
python -c "import glob, zipfile; zipfile.ZipFile(glob.glob('data/raw/*.zip')[0]).extractall('data/raw')"
```

## Notebook

Abrir `LusoEnergia.ipynb` e fazer *Restart & Run All*.

## Dashboard

```
streamlit run dashboard.py
```

Abre no browser, em `http://localhost:8501`. Para fechar: Ctrl+C no terminal.
Não funciona com `python dashboard.py` nem com o botão ▶ do VS Code.

## Dados tratados (opcional)

`data/processed/` já tem os dados tratados. Para os gerar de novo:

```
python src/tratamento.py
```

## Pastas

| Caminho | Conteúdo |
|---|---|
| `LusoEnergia.ipynb` | Análise completa (Partes I a IV, pergunta livre e síntese) |
| `dashboard.py` | Dashboard interativo |
| `src/` | Funções usadas pelo notebook e pelo dashboard |
| `data/raw/` | Dados brutos, comprimidos (não alterar) |
| `data/processed/` | Dados tratados e tabela de lacunas |
| `relatorio/` | Relatório executivo (PDF) |
