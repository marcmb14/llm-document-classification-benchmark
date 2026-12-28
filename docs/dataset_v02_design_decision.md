# Decisió de disseny del dataset v0.2

## 1. Motiu

Després d’avaluar el dataset `v0.1.1`, es va observar que el baseline `TF-IDF + Logistic Regression` obtenia un rendiment gairebé perfecte.

Per comprovar si aquest resultat podia estar influït per diferències estructurals entre classes, es va entrenar un baseline diagnòstic utilitzant només la longitud dels textos (`text_length_words`).

Aquest baseline va obtenir:

| Mètrica | Valor |
|---|---:|
| Accuracy | 0.5900 |
| Macro-F1 | 0.5549 |
| Weighted-F1 | 0.5549 |

Aquest resultat és clarament superior a l’atzar en una tasca balancejada de 5 classes, on l’atzar estaria al voltant de 0.20. Per tant, es va concloure que la longitud del text és una variable predictiva rellevant en el dataset `v0.1.1`.

## 2. Objectiu de la v0.2

L’objectiu de la versió `v0.2` és construir una variant més controlada del dataset, reduint el biaix de longitud.

Aquesta versió permetrà comprovar si els models continuen classificant correctament quan no poden aprofitar diferències fortes de longitud entre classes.

## 3. Anàlisi de viabilitat

Es va analitzar quantes mostres úniques hi havia disponibles per classe segons diferents llindars mínims de paraules.

| Classe | >=8 | >=20 | >=30 | >=40 | >=50 | >=60 | >=80 | >=100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `complaint` | 290731 | 283104 | 273854 | 262859 | 251047 | 238387 | 212847 | 188241 |
| `news` | 4377 | 4369 | 4365 | 4352 | 4335 | 4314 | 4265 | 4193 |
| `policy_or_terms` | 516 | 396 | 267 | 165 | 94 | 68 | 27 | 15 |
| `product_description` | 29971 | 29971 | 29970 | 29968 | 29940 | 29700 | 29267 | 27173 |
| `job_posting` | 850 | 843 | 841 | 836 | 834 | 827 | 814 | 799 |

La classe limitant és `policy_or_terms`.

A partir d’aquesta anàlisi, es descarten les opcions següents:

- 400 mostres per classe amb mínim 30 paraules, perquè `policy_or_terms` només té 267 mostres.
- 300 mostres per classe amb mínim 30 paraules, pel mateix motiu.
- mínims de 40 o més paraules amb moltes mostres, perquè `policy_or_terms` cau a 165 mostres o menys.

## 4. Decisió adoptada

Es decideix construir el dataset `v0.2` amb els paràmetres següents:

| Paràmetre | Valor |
|---|---:|
| Classes | 5 |
| Mostres per classe | 250 |
| Total documents | 1250 |
| Mínim de paraules original | 30 |
| Longitud final del text | 30 paraules |
| Estratègia | Truncar cada text a les primeres 30 paraules |
| Random state | 42 |

## 5. Justificació

Aquesta configuració permet:

- mantenir les cinc classes documentals;
- conservar una mida suficient per fer experiments inicials;
- reduir fortament el biaix de longitud;
- fer una comparació més justa entre classes;
- obtenir una versió controlada complementària a `v0.1.1`.

La versió `v0.1.1` es manté com a dataset natural, mentre que `v0.2` es considera un dataset controlat per longitud.

## 6. Limitacions de la v0.2

La principal limitació és que els textos deixen de representar documents complets i passen a ser fragments curts de 30 paraules.

Això pot reduir el context disponible per als models, especialment en classes com `news`, `job_posting` o `complaint`.

Tot i així, aquesta versió és útil com a prova metodològica per comprovar si els models poden classificar els documents a partir del contingut semàntic inicial i no només per la longitud o estructura global.

## 7. Ús previst

Es proposa utilitzar dues versions del dataset en el projecte:

| Versió | Ús |
|---|---|
| `v0.1.1` | Dataset natural, més proper als documents originals |
| `v0.2` | Dataset controlat per longitud, per reduir biaixos estructurals |

Això permetrà comparar els resultats dels models sota dues condicions experimentals diferents.