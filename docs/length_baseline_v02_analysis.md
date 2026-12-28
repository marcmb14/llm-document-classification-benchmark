# Diagnòstic de longitud sobre el dataset v0.2

## 1. Objectiu

Després de construir el dataset `v0.2`, s’ha repetit el baseline diagnòstic basat només en la longitud del text.

L’objectiu era comprovar si el control de longitud aplicat a `v0.2` eliminava el biaix observat a `v0.1.1`.

## 2. Dataset utilitzat

| Camp | Valor |
|---|---:|
| Dataset | `composite_business_docs_v0_2.csv` |
| Documents totals | 1250 |
| Classes | 5 |
| Mostres per classe | 250 |
| Train size | 1000 |
| Test size | 250 |
| Paraules per mostra | 30 |
| Estratificació | Sí |
| Random state | 42 |

## 3. Model utilitzat

S’ha utilitzat una regressió logística amb una única variable d’entrada:

```text
text_length_words