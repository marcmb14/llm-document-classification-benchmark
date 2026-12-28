# Definició inicial del problema

## 1. Objectiu general

L’objectiu d’aquest TFG és dissenyar i executar un benchmark experimental per avaluar diferents models de llenguatge en una tasca de classificació de documents empresarials.

El benchmark haurà de permetre comparar models sota un mateix protocol experimental, utilitzant mètriques comunes i tenint en compte no només el rendiment predictiu, sinó també el cost computacional i la viabilitat d’execució en un portàtil personal sense GPU dedicada.

## 2. Problema a resoldre

Moltes organitzacions gestionen grans volums de documents textuals: comunicacions internes, notícies corporatives, documents financers, textos legals, incidències, factures, informes o descripcions de serveis.

Classificar automàticament aquests documents pot ajudar a:

- organitzar informació,
- reduir treball manual,
- prioritzar processos,
- facilitar cerques internes,
- comparar tecnologies de NLP aplicables en entorns empresarials.

Aquest TFG no pretén desenvolupar un producte empresarial complet, sinó construir un procés experimental reproduïble per comparar models de llenguatge en una tasca concreta de classificació documental.

## 3. Definició de document empresarial

En aquest projecte, s’entén per document empresarial qualsevol text generat, processat o utilitzat en un context organitzatiu, comercial, financer, legal, administratiu o operatiu.

Aquesta definició pot incloure, entre altres:

- notícies empresarials o econòmiques,
- informes financers,
- documents legals o contractuals,
- correus o comunicacions corporatives,
- consultes o incidències de clients,
- factures, rebuts o documents administratius,
- descripcions de productes o serveis,
- textos relacionats amb processos interns d’una organització.

## 4. Tasca de classificació

La tasca principal serà formular un problema de classificació de textos on cada document tingui associada una etiqueta o categoria.

La classificació podrà ser:

- multiclasse, si cada document pertany a una única categoria;
- binària, si el dataset candidat només permet distingir entre dues classes;
- potencialment multilabel, només si el dataset ho justifica i no complica excessivament el benchmark.

Com a criteri inicial, es prioritzaran datasets multiclasse o binaris amb etiquetes clares, ja que permeten una comparació més directa entre models.

## 5. Possibles famílies de categories

Encara no es fixen les categories definitives. Dependran del dataset finalment seleccionat.

Tot i així, es consideren plausibles les següents famílies de classificació:

### 5.1 Categories per tipus documental

Exemples:

- factura,
- contracte,
- informe,
- correu,
- notícia,
- rebut,
- formulari,
- document legal.

### 5.2 Categories per domini empresarial

Exemples:

- finances,
- vendes,
- recursos humans,
- operacions,
- legal,
- tecnologia,
- atenció al client.

### 5.3 Categories per tema o sector

Exemples:

- mercats financers,
- empresa,
- indústria,
- comerç,
- tecnologia,
- regulació,
- logística.

### 5.4 Categories per intenció o funció

Exemples:

- consulta,
- reclamació,
- sol·licitud,
- notificació,
- aprovació,
- incidència,
- resposta comercial.

## 6. Restriccions tècniques

El benchmark haurà de ser viable en un entorn local amb les següents restriccions:

- portàtil personal,
- sense GPU dedicada,
- ús prioritari de models lleugers o configuracions eficients,
- experiments amb subconjunts controlats si el dataset és molt gran,
- resultats guardats en fitxers CSV,
- codi modular i reproduïble,
- ús de `random_state=42` quan sigui aplicable.

## 7. Criteris inicials de qualitat experimental

El benchmark haurà de garantir:

- mateixa partició train/test per als models comparables,
- mateixes mètriques d’avaluació,
- registre de prediccions,
- registre de temps d’execució,
- comparació entre baseline clàssic i models avançats,
- anàlisi d’errors per classe quan sigui possible.

## 8. Decisions pendents

Encara queden pendents les decisions següents:

- dataset o datasets definitius,
- idioma principal del benchmark,
- categories finals,
- mida exacta del subconjunt experimental,
- models avançats a comparar,
- si s’inclouran models zero-shot,
- si s’inclouran models fine-tuned o només inferència.

Aquestes decisions es prendran després d’explorar i comparar alternatives.