# Diagnòstic de biaix per longitud

## 1. Objectiu

Després d’obtenir un resultat gairebé perfecte amb el baseline `TF-IDF + Logistic Regression`, s’ha realitzat una prova diagnòstica per comprovar si la longitud dels textos podia explicar parcialment la classificació.

L’objectiu era respondre la pregunta següent:

> Un model pot predir la classe documental utilitzant només el nombre de paraules del text?

## 2. Model utilitzat

S’ha entrenat un model molt simple:

```text
Logistic Regression