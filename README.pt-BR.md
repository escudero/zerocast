# zerocast: uma IA que nunca viu o Walmart consegue prever as vendas dele?

🌐 [English](README.md) · **Português (Brasil)**

Treinei um LightGBM com cinco anos de vendas do Walmart. Contra ele, coloquei três modelos de previsão pré-treinados que nunca viram uma venda do Walmart: **Chronos-2**, **Chronos-Bolt** e **TimesFM 2.5**. Cada um previu os próximos 28 dias de 30.490 produtos × lojas, e medi o resultado com a medida oficial da competição M5.

> Um estudo pessoal de **Claudio Escudero** ([claudioescudero.com](https://claudioescudero.com) · [linkedin.com/in/claudioescudero](https://www.linkedin.com/in/claudioescudero/)). Não é um produto nem uma biblioteca.

<p align="center"><img src="docs/media/hero.png" width="820" alt="Barras horizontais de WRMSSE nos últimos 28 dias, menor é melhor. LightGBM 0,618, blend 0,620, TimesFM 2.5 com top-down 0,668, Chronos-2 com top-down 0,690, Chronos-Bolt com top-down 0,725, ETS 0,768, repetir a semana passada 0,870, Chronos-2 sozinho 1,046, média de 28 dias 1,082, TimesFM sozinho 1,148, Chronos-Bolt sozinho 1,220, as três medianas entre 1,88 e 2,10"></p>
<sub>M5 (Walmart), de 25/04/2016 a 22/05/2016, os últimos 28 dias dos dados. Nenhum modelo viu esses dias.</sub>

## Em resumo

- ✅ **O modelo treinado ganha, mas por pouco.** O LightGBM fez 0,618. O melhor modelo que nunca viu o Walmart, o TimesFM 2.5, fez 0,668: 8% pior.
- ✅ **Produto a produto, dá empate.** No nível produto × loja, o TimesFM fez 0,839 e o LightGBM, 0,843. O TimesFM errou menos em 14.131 das 30.490 séries (46%).
- ❌ **Do jeito que vêm, os modelos pré-treinados perderam para "repetir a semana passada".** Sem ajuste, fizeram de 1,05 a 1,22, contra 0,870 de repetir a semana passada. A mediana deles fez de 1,9 a 2,1.
- ✅ **O que resolveu: prever os totais também.** Pedi ao mesmo modelo, ainda sem treino, os 70 totais de loja × departamento, e ajustei a previsão dos produtos para bater com eles. O TimesFM foi de 1,148 para 0,668.
- ❌ **Onde o LightGBM ainda é melhor: nos totais.** Na venda total, o LightGBM fez 0,461 e o TimesFM, 0,551. O LightGBM vê preço, eventos e todas as séries ao mesmo tempo.
- ❌ **O blend não ajudou.** A média 50/50 de TimesFM e LightGBM ganhou na validação (0,526 contra 0,539), mas no teste fez 0,620 contra 0,618.

### Termos

| Termo | O que é |
|---|---|
| série | A venda diária de um produto numa loja. O M5 tem 30.490 |
| zero-shot | O modelo prevê dados que nunca viu no treino, sem fine-tuning |
| modelo pré-treinado (foundation model) | Uma rede neural treinada pelos autores em milhões de outras séries temporais. Ela lê o histórico de uma série e devolve os próximos dias |
| quantis | Os modelos pré-treinados devolvem a previsão em quantis: 0,5 é a mediana, 0,9 é um valor que a venda fica abaixo em 90% das vezes |
| WRMSSE | A medida oficial do M5. Para cada uma das 42.840 séries dos 12 níveis (total, estado, loja, ..., produto × loja), o RMSE da previsão dividido pelo RMSE de "igual a ontem" no histórico dela, com peso pela venda em dólares. Menor é melhor |
| reconciliação top-down | Prever um total e ajustar a previsão das partes para que somem esse total |
| LightGBM | Gradient boosting com árvores de decisão, a base da maior parte das melhores soluções do M5 |
| ETS | Suavização exponencial com sazonalidade semanal, um modelo por série |
| validação / teste | A validação (28/03 a 24/04/2016) escolhe as variantes e o número de rodadas do LightGBM. O teste (25/04 a 22/05/2016) é usado uma vez só, para os números daqui |

## Como funciona

```mermaid
flowchart LR
    D["M5: 30.490 séries<br/>5 anos de venda diária"] --> B["Baselines<br/>semana passada, média, ETS"]
    D --> Z["Pré-treinados, zero-shot<br/>Chronos-2, Chronos-Bolt, TimesFM 2.5"]
    Z --> R["Top-down<br/>70 totais loja × depto."]
    D --> L["LightGBM<br/>preço, calendário, eventos"]
    B --> E["WRMSSE<br/>validação, depois teste"]
    R --> E
    L --> E
```

1. **Download** do M5 e dos três modelos pré-treinados, em revisões fixas.
2. **Baselines.** Repetir a semana passada (seasonal naive), a média dos últimos 28 dias e o ETS ajustado nos últimos 365 dias de cada série.
3. **Modelos pré-treinados, zero-shot.** Cada série recebe os últimos 512 dias e mais nada. Cada modelo devolve nove quantis (0,1 a 0,9) por dia. Guardei duas previsões: a mediana e a média dos nove quantis.
4. **Top-down.** O mesmo modelo prevê os 70 totais de loja × departamento. A previsão de cada produto é ajustada, dia a dia, para que a loja × departamento dele some esse total.
5. **LightGBM.** Um modelo para todas as séries, treinado nos últimos 365 dias antes de cada período, com a receita dos vencedores do M5: loss Tweedie, lags de venda de 28 dias ou mais (para prever os 28 dias de uma vez), médias móveis, preço, eventos e dias de SNAP.
6. **Medir** cada previsão com o WRMSSE. A validação escolhe; o teste é usado uma vez só.

## Resultados

| Modelo | Tipo | Validação | Teste |
|---|---|---|---|
| Repetir a semana passada | baseline | 0,923 | 0,870 |
| Média de 28 dias | baseline | 1,098 | 1,082 |
| ETS | baseline | 0,786 | 0,768 |
| Chronos-Bolt small, mediana | zero-shot | 1,973 | 2,101 |
| Chronos-2, mediana | zero-shot | 1,747 | 1,912 |
| TimesFM 2.5, mediana | zero-shot | 1,752 | 1,883 |
| Chronos-Bolt small, média dos quantis | zero-shot | 1,123 | 1,221 |
| Chronos-2, média dos quantis | zero-shot | 0,926 | 1,047 |
| TimesFM 2.5, média dos quantis | zero-shot | 1,039 | 1,148 |
| Chronos-Bolt small + top-down | zero-shot | 0,660 | 0,725 |
| Chronos-2 + top-down | zero-shot | 0,597 | 0,690 |
| **TimesFM 2.5 + top-down** | zero-shot | **0,555** | **0,668** |
| **LightGBM** | treinado | 0,539 | **0,618** |
| TimesFM + top-down e LightGBM, 50/50 | blend | 0,526 | 0,620 |

O número de validação do LightGBM é um pouco otimista: o early stopping escolheu o número de rodadas nesse mesmo período.

### Nível a nível

<p align="center"><img src="docs/media/levels.png" width="760" alt="Barras de WRMSSE em cada um dos 12 níveis no teste. Do total até loja × departamento, o LightGBM é o menor (0,46 a 0,66), o TimesFM com top-down vem depois (0,55 a 0,70) e o ETS é o maior (0,69 a 0,80). Em produto, produto × estado e produto × loja, os três empatam perto de 0,84 a 0,85"></p>

Embaixo (produto, produto × estado, produto × loja), os três modelos empatam perto de 0,84. O LightGBM se descola de loja × departamento até o total. É ali que preço, eventos e a ligação entre as séries fazem diferença.

<p align="center"><img src="docs/media/zeros.png" width="640" alt="Barras do erro produto × loja pela parte de dias sem venda. Abaixo de 50%: ETS 0,84, TimesFM 0,83, LightGBM 0,83. 95% ou mais: ETS 1,28, TimesFM 1,11, LightGBM 1,14"></p>

O TimesFM é um pouco melhor que o LightGBM nos produtos que quase nunca vendem (95% ou mais dos dias sem venda). O ETS é o pior ali.

### O total, dia a dia

<p align="center"><img src="docs/media/daily_total.png" width="820" alt="Gráfico de linha do total de unidades vendidas por dia no teste, com picos nos fins de semana. O LightGBM e o TimesFM com top-down seguem de perto a linha real; o ETS achata os picos. Os três erram o pico de 14 e 15 de maio em até 9 mil unidades"></p>

Os três erram o fim de semana de 14 e 15 de maio, de 5% a 15%. Nenhum evento do calendário explica.

<p align="center"><img src="docs/media/examples.png" width="820" alt="Duas séries de exemplo. Um produto de hobbies estável no Texas: o TimesFM com top-down prevê acima do real, o LightGBM e o ETS ficam mais perto. Um produto de casa intermitente em Wisconsin, que vende uma unidade em poucos dias: os três preveem uma linha plana entre 0,05 e 0,13"></p>

## Por que os modelos pré-treinados perderam no começo

O problema não era cada previsão. Era a soma delas.

1. **A mediana some com a venda.** Um produto que vende em 2 de 10 dias tem mediana 0. Somada nas 30.490 séries, a previsão pela mediana deixou de fora um terço das unidades.
2. **A média dos quantis ainda fica baixa, mais nos fins de semana.** A soma dela ficou de 13% a 16% abaixo das unidades reais, e até 30% abaixo nos fins de semana, mesmo com a previsão de cada produto parecendo razoável.
3. **A correção usa o mesmo modelo.** Um total de loja × departamento é uma série suave, que os modelos pré-treinados preveem bem. Ajustar os produtos para bater com ele subiu as previsões de 16% a 23% em média e baixou o erro do TimesFM de 1,148 para 0,668.

## O que deu errado no caminho

| Problema | O que fiz |
|---|---|
| A primeira rodada guardou só a mediana. O Chronos-2 fez 1,75, duas vezes pior que repetir a semana passada | Guardei nove quantis por dia e comparei a mediana com a média dos quantis na validação |
| Mesmo com a média, a soma das previsões ficou de 13% a 16% abaixo, e até 30% abaixo nos fins de semana; os modelos pré-treinados ainda perdiam para repetir a semana passada | Reconciliação top-down com o mesmo modelo, nos 70 totais de loja × departamento |
| O LightGBM morreu por falta de memória (4,8 GB, numa máquina de 12 GB dividida com outros trabalhos) com 540 dias de treino | Montei as features direto numa matriz float32 e treinei com 365 dias: 3,4 GB |
| O TimesFM 2.5 leva cerca de 66 minutos por período na CPU, 10× o Chronos-Bolt | Rodei uma vez por período, em segundo plano, e guardei todos os quantis |
| A cópia livre do M5 não tem os 28 dias finais da competição, então meus números não se comparam com o leaderboard | Usei os últimos 28 dias dos dados como teste e os 28 dias antes deles como validação |
| O blend 50/50 ganhou na validação, mas não no teste | Reportei o LightGBM sozinho como resultado treinado. O blend fica na tabela |
| Os pacotes `timesfm` (3.0.2) e `chronos-forecasting` (3.0.0) já trazem modelos mais novos (TimesFM 3, Chronos-3) | Usei só as três versões que conferi e baixei |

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

Linux ou macOS, Python 3.12 e [uv](https://docs.astral.sh/uv/). Sem GPU. Cerca de 4 GB de RAM e 2,3 GB de disco.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt

python scripts/01_fetch.py          # M5 e os três modelos, ~1,9 GB (~2 min)
python scripts/02_baselines.py      # semana passada, média, ETS (~12 min)
python scripts/03_foundation.py     # três modelos pré-treinados, os dois períodos (~3,5 h na CPU)
python scripts/03b_reconcile.py     # top-down com os mesmos modelos (~5 min)
python scripts/04_lightgbm.py       # LightGBM, validação e teste (~5 min)
python scripts/05_evaluate.py       # WRMSSE, níveis, grupos (~2 min)
python scripts/06_figures.py        # imagens do README e dados do vídeo (~1 min)
```

Tempos num notebook com 16 threads. Por período: Chronos-2 de 21 a 28 min, Chronos-Bolt de 6 a 7 min, TimesFM 2.5 66 min. `03_foundation.py chronos_bolt` roda um modelo só. Cada script tem os parâmetros no topo.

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
| [`06_figures.py`](scripts/06_figures.py) | Desenha as imagens do README e grava as séries do vídeo. | matplotlib | `docs/media/*.png`, `data/output/video/` |
| [`common.py`](scripts/common.py) | Código comum: caminhos, períodos, revisões dos modelos, leitura e o WRMSSE. | Matriz esparsa de agregação (SciPy) | — |

`data/` não está no git. Rodar os scripts recria a pasta.

## Limitações

- **Uma janela de teste de 28 dias.** Outro mês pode mudar a ordem entre modelos próximos (por exemplo, TimesFM e Chronos-2). Não há IC 95%.
- **Sem comparação com o leaderboard.** A cópia livre termina em 22/05/2016, antes dos 28 dias finais da competição.
- **Os modelos pré-treinados só viram a venda.** O Chronos-2 aceita preço e eventos como covariáveis. Não usei, para manter a pergunta "só com o histórico".
- **512 dias de contexto** para todos os modelos pré-treinados. Contextos maiores poderiam pegar melhor a sazonalidade anual.
- **Um LightGBM simplificado.** Um modelo, 365 dias de treino, sem modelos por loja e sem tuning além do número de rodadas. Os vencedores do M5 usaram ensembles de muitos modelos.
- **As versões mais novas não foram testadas:** o TimesFM 3 e o Chronos-3 vieram nos pacotes instalados.

## Créditos e licenças

- **Código:** © 2026 Claudio Escudero, [CC BY-NC 4.0](LICENSE), só para uso não comercial.
- **Dados:** M5 Forecasting – Accuracy, Walmart e o Makridakis Open Forecasting Center (Universidade de Nicósia), pelo Kaggle; cópia livre na Hugging Face de `kashif`. Makridakis, Spiliotis e Assimakopoulos, *M5 accuracy competition: Results, findings, and conclusions*, International Journal of Forecasting, 2022. Os dados são baixados da fonte, não redistribuídos.
- **Chronos-2 e Chronos-Bolt:** Amazon, Apache 2.0. Ansari et al., *Chronos: Learning the Language of Time Series*, TMLR 2024; *Chronos-2: From Univariate to Universal Forecasting*, 2025.
- **TimesFM 2.5:** Google Research, Apache 2.0. Das et al., *A decoder-only foundation model for time-series forecasting*, ICML 2024.
- **LightGBM:** Ke et al., NeurIPS 2017. **statsforecast:** Nixtla.
- **Estudos relacionados:** [shelfscope](https://github.com/escudero/shelfscope), a outra metade da mesma votação no LinkedIn: quais 200 produtos uma loja pequena deve ter.
