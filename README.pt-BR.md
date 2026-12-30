# Previsão de vendas: quando as redes neurais superam o LightGBM?

**zerocast** · Estudo de [Claudio Escudero](https://claudioescudero.com) · [English](README.md)

Quantas unidades de cada produto uma loja vai vender por dia nas próximas quatro semanas? Para conferir as previsões, separei 28 dias de vendas de 3.049 produtos em dez lojas do Walmart.

O LightGBM aparece duas vezes no gráfico porque testei duas versões:

- **Com vendas, preços e calendário**, o LightGBM teve o menor erro de todo o estudo. Ele também sabia de qual produto e de qual loja vinha cada venda.
- **Só com as vendas das últimas 16 semanas**, o LightGBM ficou atrás das três redes que treinei. O erro do N-BEATS foi **10,2% menor** que o dessa versão do LightGBM.

Usei a regra da competição de previsão de vendas M5. Ela mede o erro em 12 níveis, desde um produto em uma loja até o total das dez lojas. **Quanto menor a pontuação, melhor a previsão.**

![WRMSSE no teste. LightGBM original vence com 0,6180. Entre os modelos com 112 dias de vendas, N-BEATS vence com 0,7935.](docs/media/comparison-pt.png)

[Ver os resultados das duas comparações](docs/media/challengers.csv)

## O que cada algoritmo faz com 16 semanas de vendas?

Para prever as vendas de um domingo, eu começaria olhando os domingos anteriores. Foi uma das pistas que dei ao LightGBM. Já as redes receberam os 112 dias em sequência e tiveram de encontrar os padrões por conta própria.

| Algoritmo | Como faz a previsão |
|---|---|
| **N-BEATS** | Trabalha em três etapas. A primeira identifica padrões nas vendas. As outras procuram o que passou despercebido. No fim, somo as três previsões. |
| **N-HiTS** | Começa pelos picos de venda de cada semana. Depois procura padrões em períodos de dois dias e, por fim, dia a dia. |
| **PatchTST** | Compara trechos de duas semanas para reconhecer padrões que se repetem. O primeiro trecho cobre as semanas 1 e 2, o segundo cobre as semanas 2 e 3, e assim por diante. |
| **LightGBM** | Combina árvores de decisão. Para prever um domingo, usa as vendas dos quatro últimos domingos do histórico, médias de vendas e o número de dias até a data. |

## Dá para acertar a venda da loja e errar a reposição?

Se eu estimar dez pacotes de café a mais e dez de arroz a menos, acerto o total de unidades. Mas, se usar a previsão para repor a prateleira, pode sobrar café e faltar arroz.

Por isso, além do resultado geral, conferi o erro de cada produto em cada loja. Veja como muda a ordem entre os quatro modelos que receberam só o histórico de vendas:

| Algoritmo | Erro geral no teste | Erro por produto e loja |
|---|---:|---:|
| N-BEATS | **0,7935** | 0,8377 |
| N-HiTS | 0,7947 | **0,8362** |
| PatchTST | 0,8364 | 0,8399 |
| LightGBM só com vendas | 0,8834 | 0,8429 |

O **N-BEATS** ganhou no geral por apenas 0,0012. Para planejar a reposição, eu olharia a última coluna. Nela, o **N-HiTS** ficou um pouco à frente. Com só quatro semanas de teste, eu repetiria a comparação em outros meses antes de escolher entre os dois.

Também mudei a forma de treinar o LightGBM entre as duas rodadas. Por isso, não dá para dizer quanto da vantagem da primeira versão veio só dos preços ou do calendário.

[Ver o treino dos quatro algoritmos](scripts/07_challengers.py) · [Ver o LightGBM com preços e calendário](scripts/04_lightgbm.py)

## Por que a primeira previsão do TimesFM ficou tão abaixo da venda real?

Também testei três modelos prontos: TimesFM 2.5, Chronos-2 e Chronos-Bolt. Dei a cada um 512 dias de vendas por produto e loja, sem treino adicional no Walmart. O primeiro problema apareceu quando somei as previsões.

Imagine que, em dez dias, uma loja venda um pacote de biscoitos na terça, outro na sexta e nenhum nos outros oito dias. A mediana é zero. Agora imagine cem produtos com esse ritmo de venda. A soma das medianas continua em zero, mas a loja vende, em média, **20 unidades por dia**.

Somei as vendas das dez lojas nos 28 dias do teste. Para cada 100 unidades vendidas, o TimesFM previa aproximadamente:

- **69 unidades** quando usei a mediana de cada produto.
- **84 unidades** quando tirei a média das nove estimativas diárias de cada produto, da mais baixa à mais alta.
- **95 unidades** quando pedi ao modelo que previsse também o total de cada departamento e ajustei as previsões dos produtos a esse total.

Esses números mostram o volume total previsto. Na pontuação do M5, o erro do TimesFM caiu de **1,8827 para 0,6680**. Repeti os três passos com os dois modelos da Amazon.

![O erro do TimesFM caiu de 1,8827 para 1,1480 e depois para 0,6680. Com o ajuste por departamento, o Chronos-2 sem calendário fez 0,6900 e o Chronos-Bolt, 0,7253. O LightGBM original fez 0,6180.](docs/media/scales-pt.png)

### Quando o ajuste piorou a previsão de um produto

Em 8 de maio, numa loja do Texas, as previsões dos produtos de um departamento somavam 311 unidades. Para o departamento inteiro, o mesmo TimesFM previa 410. Aumentei a previsão de cada produto na mesma proporção, cerca de 32%. Esse é o ajuste *top-down*.

Para um dos produtos, a previsão passou de 24 para 31 unidades. **A loja vendeu 19.** Mesmo considerando todos os produtos e lojas, o erro médio ponderado subiu um pouco, de 0,8313 para 0,8392. O ganho no placar geral veio dos [totais por loja, estado e departamento](docs/media/levels.png).

[Ver dois produtos de perto](docs/media/examples.png) · [E quando o produto quase nunca vende?](docs/media/zeros.png) · [Ver o ajuste em Python](scripts/03b_reconcile.py)

## Quanto o calendário ajudou o Chronos-2?

No teste anterior, o Chronos-2 só via as vendas. Desta vez, acrescentei o calendário na hora de prever o total de cada departamento. Mantive a participação de cada produto nesse total. O modelo passou a saber o dia da semana, o dia do mês, se havia algum evento e as datas do benefício alimentar SNAP em cada estado.

O erro caiu de **0,6900 para 0,6583**. O Chronos-2 passou o TimesFM (0,6680) e foi o modelo pré-treinado que mais se aproximou do LightGBM original (0,6180). Ainda assim, o erro ficou 6,5% acima do líder.

[Ver como acrescentei o calendário](scripts/07b_calendar.py)

## Em qual domingo eu precisaria de mais estoque?

O TimesFM previa que as dez lojas venderiam mais no Dia das Mães. O LightGBM apostava no domingo seguinte. Para as duas previsões, usei o histórico de vendas até 24 de abril de 2016.

![Vendas nas dez lojas. O TimesFM prevê mais para 8 de maio que para 15 de maio. O LightGBM acerta a direção da mudança, mas subestima o pico.](docs/media/hero-pt.png)

| Domingo | Unidades vendidas | TimesFM 2.5 ajustado | LightGBM original |
|---|---:|---:|---:|
| 8 de maio · Dia das Mães | 45.609 | 52.257 | 44.292 |
| 15 de maio | 59.921 | 50.968 | 52.532 |

De um domingo para o outro, as lojas venderam **14.312 unidades a mais**. O LightGBM acertou que as vendas subiriam, mas a previsão para 15 de maio ainda ficou **7.389 unidades abaixo** da venda real.

[Conferir as previsões dia a dia](docs/media/daily.csv) · [Ver os 14 resultados da primeira rodada](docs/media/scores.csv)

<details>
<summary>Como treinei os modelos e conferi os resultados</summary>

**Datas.** Usei as vendas de 28/03 a 24/04/2016 para escolher as configurações (validação) e as de 25/04 a 22/05 para medir o resultado (teste). Eu já conhecia alguns resultados do teste quando decidi investigar os totais e fazer as comparações adicionais. São análises exploratórias sobre o mesmo período. O dataset termina antes da etapa privada da competição.

**Pontuação.** Usei o WRMSSE do M5. Para cada série, dividi o erro quadrático médio da previsão pela média dos quadrados das diferenças diárias desde a primeira venda e tirei a raiz. Dentro de cada nível, dei mais peso às séries de maior faturamento nos 28 dias anteriores. Depois tirei a média dos 12 níveis. A pontuação não é uma porcentagem.

**LightGBM original.** Treinei um único modelo para as dez lojas com 365 dias de exemplos, além do histórico para as médias móveis. A cada rodada, uma nova árvore tenta corrigir os erros das anteriores. Escolhi 156 rodadas na validação, com perda Tweedie. Usei os preços semanais do dataset, inclusive os do período previsto.

Para prever domingo, 22 de maio, usei as vendas de cinco domingos: 24, 17, 10 e 3 de abril e 27 de março. São os lags de 28, 35, 42, 49 e 56 dias. Assim pude prever quatro semanas de uma vez, sem usar as previsões de uma semana para calcular as da seguinte.

**Modelos com 112 dias de histórico por previsão.** Treinei versões compactas das três redes do zero em PyTorch, com seed 7 e 1.200 passos de AdamW em lotes de 256 janelas normalizadas. O LightGBM usou 50 mil janelas, uma linha por dia previsto e 156 rodadas com perda Tweedie. Em cada treino, sorteei exemplos entre as últimas 365 datas de início possíveis.

| Algoritmo | Validação | Teste |
|---|---:|---:|
| N-BEATS | 0,8253 | 0,7935 |
| N-HiTS | 0,8361 | 0,7947 |
| PatchTST | 0,8631 | 0,8364 |
| Média das três redes | 0,8387 | 0,8050 |
| LightGBM só com vendas | 0,8918 | 0,8834 |

**Modelos pré-treinados.** Usei nove quantis, de 10% a 90%, para cada uma das 30.490 combinações de produto e loja. Para o ajuste *top-down*, fiz uma segunda previsão para cada um dos sete departamentos de cada loja, 70 totais por dia. Não tenho como verificar se os autores usaram o M5 no pré-treino.

No exemplo de 8 de maio, na loja `TX_3`, dividi a previsão de `HOBBIES_1` (410,42) pela soma das previsões dos produtos (310,53). Multipliquei cada previsão por esse fator, aproximadamente 1,322. A do produto `HOBBIES_1_158` passou de 23,64 para 31,24.

```python
# Um departamento, uma loja, um dia. Se a soma for zero, mantenho os zeros.
if produtos.sum() > 0:
    produtos = produtos * (total_departamento / produtos.sum())
```

**Primeira rodada.** O TimesFM teve o menor erro de validação entre os modelos pré-treinados sem calendário. A média 50/50 dele com o LightGBM ganhou na validação (0,5261), mas ficou atrás do LightGBM sozinho no teste (0,6199 contra 0,6180).

| Método | Erro geral no teste | Erro por produto e loja |
|---|---:|---:|
| Repetir a última semana | 0,8697 | 1,1004 |
| Suavização exponencial (ETS) | 0,7684 | 0,8506 |
| TimesFM 2.5 com ajuste por departamento | 0,6680 | 0,8392 |
| LightGBM original | 0,6180 | 0,8427 |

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
| **N-BEATS, N-HiTS e PatchTST** | versões compactas que treinei em PyTorch | [`07_challengers.py`](scripts/07_challengers.py) | — |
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

No meu notebook, o Chronos-2 levou de 21 a 28 minutos por período e o Chronos-Bolt, de 6 a 7 minutos. O TimesFM 2.5 levou 8h06 na validação e 1h06 no teste. Os parâmetros ficam no início de cada script.

## Organização do repositório

Os scripts de 01 a 06 reproduzem a primeira comparação. Os de 07 a 09 acrescentam os testes com 16 semanas de vendas e o Chronos-2 com calendário.

| Script | O que faz | Algoritmos e técnicas | Grava |
|---|---|---|---|
| [`01_fetch.py`](scripts/01_fetch.py) | Baixa o M5 e os três modelos em revisões fixas. | Hugging Face Hub | `data/raw/`, o cache da Hugging Face |
| [`02_baselines.py`](scripts/02_baselines.py) | Gera três previsões simples para usar como referência. | Seasonal naive, média móvel, **AutoETS** (statsforecast) | `data/output/forecasts/` |
| [`03_foundation.py`](scripts/03_foundation.py) | Prevê cada série com cada modelo pré-treinado, a partir dos últimos 512 dias. Guarda nove quantis, a mediana e a média dos quantis. | **Chronos-2**, **Chronos-Bolt**, **TimesFM 2.5**, zero-shot, previsão por quantis | `data/output/forecasts/` |
| [`03b_reconcile.py`](scripts/03b_reconcile.py) | Prevê os 70 totais de loja × departamento com o mesmo modelo e ajusta a previsão dos produtos para bater com eles. | **Reconciliação top-down proporcional** (previsão hierárquica) | `data/output/forecasts/*_rec_*` |
| [`04_lightgbm.py`](scripts/04_lightgbm.py) | Monta as features e treina um modelo para a validação e outro para o teste. | **LightGBM**, loss Tweedie, modelo direto para vários horizontes (lags ≥ 28 dias), médias móveis, early stopping | `data/output/forecasts/`, `lightgbm_log.json` |
| [`05_evaluate.py`](scripts/05_evaluate.py) | Compara os modelos por dia, por nível do M5 e pela frequência com que cada produto fica sem vender. | **WRMSSE** (12 níveis), RMSSE, comparação por série | `data/output/results.json` |
| [`06_figures.py`](scripts/06_figures.py) | Desenha as imagens do README e grava as séries do vídeo. | matplotlib | `docs/media/*.png`, `docs/media/*.csv`, `data/output/video/` |
| [`07_challengers.py`](scripts/07_challengers.py) | Treina quatro modelos para prever 28 dias a partir de 112 dias de vendas. | N-BEATS, N-HiTS, PatchTST, LightGBM | `data/output/forecasts/`, `challenger_seconds.json` |
| [`07b_calendar.py`](scripts/07b_calendar.py) | Usa o calendário para prever as vendas dos sete departamentos em cada uma das dez lojas. | Chronos-2 + SNAP, top-down | `data/output/forecasts/chronos2_calendar_*` |
| [`08_compare.py`](scripts/08_compare.py) | Compara nove configurações na validação e no teste. | WRMSSE | `docs/media/challengers.csv` |
| [`09_scoreboard.py`](scripts/09_scoreboard.py) | Gera o gráfico de abertura em português e inglês. | matplotlib | `docs/media/comparison*.png` |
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
