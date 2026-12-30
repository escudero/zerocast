# Previsão de vendas: quando as redes neurais superam o LightGBM?

**zerocast** · Estudo de [Claudio Escudero](https://claudioescudero.com) · [English](README.md)

O LightGBM com preços, calendário e identificação dos produtos ganhou no Walmart. Quando dei a quatro modelos apenas os últimos 112 dias de vendas, o LightGBM dessa rodada ficou em último. O N-BEATS reduziu o erro em **10,2%** em relação a ele.

![WRMSSE no teste. LightGBM original vence com 0,6180. Entre os modelos com 112 dias de vendas, N-BEATS vence com 0,7935.](docs/media/comparison-pt.png)

[Resultados por nível e período](docs/media/challengers.csv) · [Treino das redes](scripts/07_challengers.py) · [Chronos-2 com calendário](scripts/07b_calendar.py)

## O que cada algoritmo faz com 16 semanas de vendas?

Treinei três versões compactas em PyTorch, do zero, para prever os próximos 28 dias de cada produto em cada loja. São 30.490 séries. Mantive a mesma janela de entrada para o LightGBM desta rodada.

| Algoritmo | Como usa as 16 semanas | Validação | Teste | Teste: produto × loja |
|---|---|---:|---:|---:|
| N-BEATS | Cada bloco explica parte do histórico. O próximo recebe o que sobrou. Somo as previsões dos três blocos. | 0,8253 | **0,7935** | 0,8377 |
| N-HiTS | Agrupa dias em blocos de 7, 2 e 1. Interpola as previsões mais espaçadas para voltar à escala diária. | 0,8361 | 0,7947 | **0,8362** |
| PatchTST | Divide a série em 15 trechos de duas semanas, com uma semana de sobreposição. A atenção relaciona esses trechos. | 0,8631 | 0,8364 | 0,8399 |
| LightGBM só com vendas | Usa vendas do mesmo dia da semana, médias móveis e a distância até o dia previsto. | 0,8918 | 0,8834 | 0,8429 |

A validação apontou o N-BEATS. No teste, a diferença para o N-HiTS foi de apenas 0,0012. A média das três redes ficou em 0,8050. Usei uma única janela de teste e uma seed, então não trataria essa diferença pequena como uma vantagem garantida.

As redes usaram 1.200 passos de AdamW com lotes de 256 janelas normalizadas. O LightGBM usou 50 mil janelas, uma linha por horizonte e 156 rodadas com perda Tweedie. Cada treino amostrou entre as últimas 365 datas possíveis. Mudei também os atributos e o orçamento de treino em relação ao LightGBM original. Não dá para atribuir toda a diferença à ausência do calendário.

## E se o Chronos-2 souber que dia é?

Mantive as proporções dos produtos e mudei só a previsão dos 70 totais de loja e departamento. Passei ao Chronos-2 o dia da semana, o dia do mês, a presença de evento e o calendário estadual do benefício alimentar SNAP. Sem ajustar os pesos, o erro caiu de **0,6900 para 0,6583**. Passou o TimesFM ajustado (0,6680), mas ficou 6,5% acima do LightGBM original (0,6180).

Reaproveitei as datas da primeira rodada depois de conhecer seus resultados. É uma comparação exploratória. A imagem abaixo mostra o experimento original, antes de acrescentar o calendário ao Chronos-2.

![WRMSSE no teste M5: LightGBM direto 0,618; após reconciliação top-down, TimesFM 0,668, Chronos-2 0,690 e Chronos-Bolt 0,725.](docs/media/scales-pt.png)

[Reconciliação em Python](scripts/03b_reconcile.py) · [Treino do LightGBM](scripts/04_lightgbm.py) · [Todos os resultados](docs/media/scores.csv)

## 1. Por que a soma das medianas perde vendas?

Imagine cem produtos que vendem uma unidade em dois de cada dez dias. A mediana de cada produto é zero. Somando as medianas, eu esperaria vender zero. Pela média histórica, esperaria vinte unidades.

Nas 30.490 séries do Walmart, a soma das medianas do TimesFM cobriu só 69% das unidades vendidas no teste. Troquei a mediana pela média de nove quantis, de 10% a 90%. É uma aproximação da média que deixa de fora as caudas. Cheguei a 84% das unidades. Ainda faltava venda.

## 2. Como reconciliar 30.490 previsões com 70 totais?

Rodei o mesmo modelo em duas escalas. Primeiro, um produto por loja. Depois, o total de cada departamento em cada loja. Para cada dia, mantive a participação prevista de cada produto e troquei a soma pelo total previsto para o departamento.

```python
# Um departamento, uma loja, um dia. Se a soma for zero, mantenho os zeros.
if produtos.sum() > 0:
    produtos = produtos * (total_departamento / produtos.sum())
```

Em **8 de maio de 2016**, na loja `TX_3`, os produtos de `HOBBIES_1` somavam 310,53 unidades. O TimesFM previa 410,42 para o departamento. Multipliquei as previsões por **1,322**. A do produto `HOBBIES_1_158` passou de 23,64 para 31,24. A loja vendeu **19**.

Nesse produto, a correção foi na direção errada. No conjunto, ela também piorou um pouco o erro de produto por loja, de 0,831 para 0,839. O ganho veio dos [níveis agregados do M5](docs/media/levels.png).

## 3. Como o LightGBM prevê quatro semanas sem usar a venda de amanhã?

Treinei um único modelo de árvores para todas as lojas. A cada rodada, o LightGBM acrescenta uma árvore para reduzir o erro das anteriores. Usei a função de perda Tweedie porque há muitos zeros e alguns dias com vendas altas. A validação escolheu 156 rodadas.

Para prever **22 de maio**, o último dia do teste, usei as vendas de 24, 17, 10 e 3 de abril e 27 de março. São os lags de 28, 35, 42, 49 e 56 dias. As médias móveis de 7 a 112 dias também terminam em 24 de abril. Assim consigo prever os 28 dias de uma vez, sem alimentar o modelo com as próprias previsões.

O TimesFM recebeu 512 dias de vendas, sem ajuste dos pesos. O LightGBM recebeu 365 dias de exemplos em cada treino, histórico para as médias móveis, preços, calendário e eventos. Comparei as receitas completas. Não dá para atribuir a diferença só ao treino.

| Erro no teste · menor é melhor | Placar M5 | Só produto × loja |
|---|---:|---:|
| Repetir a última semana | 0,870 | 1,100 |
| Suavização exponencial (ETS) | 0,768 | 0,851 |
| TimesFM 2.5 com ajuste por departamento | 0,668 | **0,839** |
| LightGBM | **0,618** | 0,843 |

O erro do TimesFM ficou 8,1% acima do LightGBM no placar do M5. Mas se eu olhasse só para o produto em cada loja, escolheria o TimesFM por uma margem mínima. Como o placar dá o mesmo peso a cada um dos 12 níveis, acertar os totais muda o resultado.

[Compare os 12 níveis](docs/media/levels.png) · [Veja dois produtos de perto](docs/media/examples.png) · [E quando o produto quase nunca vende?](docs/media/zeros.png)

## Dois domingos em que os modelos discordaram

No Dia das Mães de 2016, as dez lojas venderam **45.609 unidades**. No domingo seguinte, venderam **59.921**. Se eu tivesse usado o TimesFM para planejar esses dois dias, teria esperado o pico no domingo errado.

![Vendas nas dez lojas. O TimesFM prevê mais para 8 de maio que para 15 de maio. O LightGBM acerta a direção da mudança, mas subestima o pico.](docs/media/hero-pt.png)

| Domingo | Venda real | TimesFM 2.5 ajustado | LightGBM |
|---|---:|---:|---:|
| 8 de maio | 45.609 | 52.257 | 44.292 |
| 15 de maio | 59.921 | 50.968 | 52.532 |

[Confira as previsões dia a dia](docs/media/daily.csv) · [Abra o placar dos 14 testes](docs/media/scores.csv)

Usei 24 de abril como data de corte para as vendas. O LightGBM acertou que a venda subiria, mas ficou **7.389 unidades abaixo** no segundo domingo. O calendário do dataset nem marcava um evento naquele dia.

<details>
<summary>Como medi o erro e o que eu já sabia ao escolher os modelos</summary>

Usei o WRMSSE do M5. Para cada série, dividi o erro quadrático médio da previsão pela média dos quadrados das diferenças diárias desde a primeira venda e tirei a raiz. Dentro de cada nível, dei mais peso às séries com maior faturamento nos 28 dias anteriores. Depois tirei a média dos 12 níveis. O resultado não é uma porcentagem.

Validação: 28/03 a 24/04/2016. Teste: 25/04 a 22/05/2016. A validação escolheu 156 rodadas do LightGBM e o TimesFM entre os modelos pré-treinados. A média 50/50 dos dois ganhou na validação (0,526), mas fez 0,620 no teste.

Eu já tinha visto o erro do Chronos no teste quando resolvi investigar os totais. Por isso trato a reconciliação como análise exploratória. Para confirmar o ganho, eu precisaria de outra janela. O dataset disponível termina antes do período privado da competição. Também não tenho como verificar se os autores usaram o M5 no pré-treino das redes.

</details>

<details>
<summary>Reproduzir o estudo: dados, comandos e scripts</summary>

## Os dados

| Dataset | Conteúdo | Usado |
|---|---|---|
| **M5 Forecasting** (Walmart, Universidade de Nicósia / Kaggle), cópia livre [`kashif/M5`](https://huggingface.co/datasets/kashif/M5), revisão `849da4b` | Venda diária em unidades de 3.049 produtos em 10 lojas de 3 estados dos EUA (CA, TX, WI), de 29/01/2011 a 22/05/2016 (1.941 dias); preços por semana; calendário com eventos e dias de SNAP | `sales_train_evaluation.csv` (122 MB), `calendar.csv`, `sell_prices.csv` (203 MB) |

## Os modelos

| Modelo | Tipo | Repositório e revisão | Tamanho |
|---|---|---|---|
| **Chronos-2** (Amazon) | pré-treinado, zero-shot | [`amazon/chronos-2`](https://huggingface.co/amazon/chronos-2) `29ec376` | 478 MB |
| **Chronos-Bolt small** (Amazon) | pré-treinado, zero-shot | [`amazon/chronos-bolt-small`](https://huggingface.co/amazon/chronos-bolt-small) `772f3d2` | 191 MB |
| **TimesFM 2.5 200M** (Google) | pré-treinado, zero-shot | [`google/timesfm-2.5-200m-pytorch`](https://huggingface.co/google/timesfm-2.5-200m-pytorch) `1d95242` | 925 MB |
| **LightGBM** 4.7.0 | treinado aqui | `pip install lightgbm` | — |
| **AutoETS** (statsforecast 2.1.1) | ajustado aqui, por série | `pip install statsforecast` | — |

## Como reproduzir

Linux, Python 3.12 e [uv](https://docs.astral.sh/uv/). Sem GPU. Usei um notebook com 12 GB de RAM.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt

python scripts/01_fetch.py          # M5 e os três modelos, ~1,9 GB (~2 min)
python scripts/02_baselines.py      # semana passada, média, ETS (~12 min)
python scripts/03_foundation.py     # três modelos pré-treinados, os dois períodos (~10 h registradas na CPU)
python scripts/03b_reconcile.py     # top-down com os mesmos modelos (~5 min)
python scripts/04_lightgbm.py       # LightGBM, validação e teste (~5 min)
python scripts/05_evaluate.py       # WRMSSE, níveis, grupos (~2 min)
python scripts/06_figures.py        # imagens do README e dados do vídeo (~1 min)
python scripts/07_challengers.py    # N-BEATS, N-HiTS, PatchTST, LightGBM (~5 min)
python scripts/07b_calendar.py      # Chronos-2 + SNAP (~1 min)
python scripts/08_compare.py        # WRMSSE
python scripts/09_scoreboard.py     # comparison.png
```

Tempos num notebook com 16 threads. Por período: Chronos-2 de 21 a 28 min, Chronos-Bolt de 6 a 7 min, TimesFM 2.5 486 min na validação e 66 min no teste. Cada script tem os parâmetros no topo.

## Organização do repositório

Cada script é uma etapa e só lê o que as etapas anteriores gravaram.

| Script | O que faz | Algoritmos e técnicas | Grava |
|---|---|---|---|
| [`01_fetch.py`](scripts/01_fetch.py) | Baixa o M5 e os três modelos em revisões fixas. | Hugging Face Hub | `data/raw/`, o cache da Hugging Face |
| [`02_baselines.py`](scripts/02_baselines.py) | Os três baselines nos dois períodos. | Seasonal naive, média móvel, **AutoETS** (statsforecast) | `data/output/forecasts/` |
| [`03_foundation.py`](scripts/03_foundation.py) | Prevê cada série com cada modelo pré-treinado, a partir dos últimos 512 dias. Guarda nove quantis, a mediana e a média dos quantis. | **Chronos-2**, **Chronos-Bolt**, **TimesFM 2.5**, zero-shot, previsão por quantis | `data/output/forecasts/` |
| [`03b_reconcile.py`](scripts/03b_reconcile.py) | Prevê os 70 totais de loja × departamento com o mesmo modelo e ajusta a previsão dos produtos para bater com eles. | **Reconciliação top-down proporcional** (previsão hierárquica) | `data/output/forecasts/*_rec_*` |
| [`04_lightgbm.py`](scripts/04_lightgbm.py) | Monta as features e treina um modelo para a validação e outro para o teste. | **LightGBM**, loss Tweedie, modelo direto para vários horizontes (lags ≥ 28 dias), médias móveis, early stopping | `data/output/forecasts/`, `lightgbm_log.json` |
| [`05_evaluate.py`](scripts/05_evaluate.py) | Mede tudo, escolhe na validação e separa o erro por nível, pela parte de dias sem venda e por dia. | **WRMSSE** (12 níveis), RMSSE, confronto série a série | `data/output/results.json` |
| [`06_figures.py`](scripts/06_figures.py) | Desenha as imagens do README e grava as séries do vídeo. | matplotlib | `docs/media/*.png`, `docs/media/*.csv`, `data/output/video/` |
| [`07_challengers.py`](scripts/07_challengers.py) | 112 → 28 | N-BEATS, N-HiTS, PatchTST, LightGBM | `data/output/forecasts/`, `challenger_seconds.json` |
| [`07b_calendar.py`](scripts/07b_calendar.py) | 70 × 28 | Chronos-2 + SNAP, top-down | `data/output/forecasts/chronos2_calendar_*` |
| [`08_compare.py`](scripts/08_compare.py) | 9 × 2 | WRMSSE | `docs/media/challengers.csv` |
| [`09_scoreboard.py`](scripts/09_scoreboard.py) | CSV → PNG | matplotlib | `docs/media/comparison*.png` |
| [`common.py`](scripts/common.py) | Código comum: caminhos, períodos, revisões dos modelos, leitura e o WRMSSE. | Matriz esparsa de agregação (SciPy) | — |

`data/` não está no git. Rodar os scripts recria a pasta.

</details>

## Créditos e licenças

- **Código:** © 2026 Claudio Escudero, [CC BY-NC 4.0](LICENSE), só para uso não comercial.
- **Dados:** M5 Forecasting – Accuracy, Walmart e o Makridakis Open Forecasting Center (Universidade de Nicósia), pelo Kaggle; cópia livre na Hugging Face de `kashif`. Makridakis, Spiliotis e Assimakopoulos, *M5 accuracy competition: Results, findings, and conclusions*, International Journal of Forecasting, 2022. Os dados são baixados da fonte, não redistribuídos.
- **Chronos-2 e Chronos-Bolt:** Amazon, Apache 2.0. Ansari et al., *Chronos: Learning the Language of Time Series*, TMLR 2024; *Chronos-2: From Univariate to Universal Forecasting*, 2025.
- **TimesFM 2.5:** Google Research, Apache 2.0. Das et al., *A decoder-only foundation model for time-series forecasting*, ICML 2024.
- **LightGBM:** Ke et al., NeurIPS 2017. **statsforecast:** Nixtla.
- **[N-BEATS](https://arxiv.org/abs/1905.10437)** (Oreshkin et al., ICLR 2020), **[N-HiTS](https://arxiv.org/abs/2201.12886)** (Challu et al., AAAI 2023), **[PatchTST](https://arxiv.org/abs/2211.14730)** (Nie et al., ICLR 2023).
