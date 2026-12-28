# Disseny del dataset compost v0.3

## 1. Motivació

Les primeres versions del dataset compost van permetre validar la viabilitat del problema de classificació documental i detectar diverses limitacions metodològiques.

La versió `v0.1.1` estava formada per cinc classes balancejades, amb una única font de dades per classe. El baseline TF-IDF + Logistic Regression va obtenir un rendiment gairebé perfecte, amb un Macro-F1 de `0.9925`.

Aquest resultat va motivar l'estudi de possibles biaixos estructurals. En primer lloc, es va comprovar que la longitud dels textos aportava informació significativa sobre la classe, ja que un classificador que utilitzava exclusivament aquesta variable va obtenir un Macro-F1 de `0.5549`.

Per estudiar aquest efecte es va construir la versió `v0.2`, en què tots els textos tenien exactament 30 paraules. En aquesta versió, el baseline basat únicament en longitud va caure a una accuracy de `0.20` i un Macro-F1 de `0.0667`, confirmant que el biaix directe de longitud havia estat eliminat.

Tanmateix, el baseline TF-IDF + Logistic Regression sobre `v0.2` va continuar obtenint un rendiment molt elevat, amb un Macro-F1 aproximat de `0.9719`.

L'anàlisi de les característiques més importants del model va mostrar que, a més de vocabulari legítimament relacionat amb cada tipus documental, el classificador podia aprofitar artefactes específics de les fonts de dades, com marques d'anonimització, noms de plataformes, estructures repetitives o expressions pròpies de cada dataset.

El problema principal detectat és que a les versions inicials existia una correspondència directa entre classe i font:

```text
classe → dataset
```

Aquesta relació podia permetre que el model aprengués a identificar l'origen del document en lloc de generalitzar exclusivament a partir del tipus documental.

Per aquest motiu es planteja una nova versió `v0.3`, orientada a reduir aquests biaixos i construir un benchmark més robust.

---

## 2. Objectiu de la versió v0.3

L'objectiu principal de `v0.3` és construir un dataset més exigent i metodològicament robust en què:

* cada classe estigui representada per més d'una font independent;
* la longitud dels textos tingui una distribució comparable entre classes;
* s'eliminin artefactes evidents de procedència;
* no s'utilitzi sempre l'inici dels documents;
* es redueixi la presència de plantilles i textos duplicats;
* es mantingui suficient context perquè la classificació continuï sent representativa d'una tasca documental real.

L'objectiu no és reduir artificialment la precisió dels models, sinó evitar que aquests puguin resoldre la tasca mitjançant pistes no relacionades directament amb el contingut semàntic del document.

---

## 3. Classes documentals

Es mantenen les cinc classes definides en les versions anteriors:

```text
complaint
job_posting
news
policy_or_terms
product_description
```

Aquestes categories representen tipus de text habituals en contextos empresarials i permeten estudiar una tasca de classificació multiclasse.

---

## 4. Diversificació de fonts

Una de les principals modificacions respecte de `v0.1.1` i `v0.2` és utilitzar dues fonts diferents per cada classe.

### complaint

Font original:

```text
WillisBack/dataset-financial-user-claim
```

Conté reclamacions de consumidors relacionades principalment amb serveis financers.

Segona font candidata:

```text
Yelp/yelp_review_full
```

S'utilitzaran únicament ressenyes negatives que representin una reclamació clara sobre un producte o servei, evitant en la mesura del possible opinions purament subjectives sense una incidència concreta.

La combinació permet diversificar la classe entre reclamacions financeres i reclamacions relacionades amb altres serveis o negocis.

### job_posting

Font original:

```text
jacob-hugging-face/job-descriptions
```

Segona font:

```text
lang-uk/recruitment-dataset-job-descriptions-english
```

La segona font aporta una quantitat molt elevada d'ofertes laborals i permet reduir la dependència de l'estil d'un únic dataset.

S'ha detectat que aquesta font presenta una concentració important d'ofertes relacionades amb tecnologia i alguns textos molt semblants entre si. Per aquest motiu es realitzaran controls de duplicació i diversitat abans de seleccionar les mostres finals.

### news

Font original:

```text
KrossKinetic/SP500-Financial-News-Articles-Time-Series
```

Segona font:

```text
danidanou/Reuters_Financial_News
```

La segona font conté més de 100.000 articles de Reuters relacionats amb empreses, economia i mercats.

La combinació de fonts editorials diferents permet reduir la dependència de vocabulari, estructures o noms específics d'un únic mitjà.

### policy_or_terms

Font original:

```text
joelniklaus/online_terms_of_service
```

Aquesta font està formada principalment per fragments i clàusules procedents de Terms of Service.

Segona font:

```text
chenghao/tos_pp_dataset
config: privacy_glue__policy_detection
```

D'aquesta font es seleccionaran únicament els documents classificats com:

```text
is_policy
```

La inspecció ha identificat `1105` documents d'aquest tipus, la gran majoria amb longitud suficient per a la construcció de fragments controlats.

Aquesta segona font aporta polítiques de privacitat completes i incrementa la diversitat interna de la classe `policy_or_terms`.

### product_description

### product_description

Primera font:

Shopify/product-catalogue

Aquesta font conté un catàleg heterogeni de productes procedents de múltiples categories comercials. A diferència de la font ASOS utilitzada en versions anteriors, no està limitada principalment al domini de la moda.

La inspecció realitzada sobre un shard del dataset ha identificat 1909 descripcions en anglès entre 2576 mostres inspeccionades. D'aquestes, 1038 tenen almenys 80 paraules, fet que proporciona marge suficient per a la construcció de fragments controlats de 80–200 paraules.

Segona font:

tasksource/esci

ESCI aporta una segona font independent de descripcions de productes i conté productes de múltiples categories.

La combinació de Shopify i ESCI permet construir una classe product_description més heterogènia i evita que aquesta categoria quedi associada exclusivament a productes de moda.

---

## 5. Dimensions previstes

La configuració inicial proposada per `v0.3` és:

| Característica              | Valor |
| --------------------------- | ----: |
| Classes                     |     5 |
| Documents totals            |  2000 |
| Documents per classe        |   400 |
| Fonts per classe            |     2 |
| Documents per font i classe |   200 |
| Random state                |    42 |

Mantenir 2000 documents facilita la comparació amb `v0.1.1`, que tenia la mateixa mida total.

La distribució balancejada també permet utilitzar el Macro-F1 com una de les mètriques principals sense que el resultat quedi dominat per classes majoritàries.

---

## 6. Control de longitud

No es mantindrà l'estratègia de `v0.2` d'utilitzar exactament 30 paraules per mostra.

La longitud fixa va ser útil com a experiment diagnòstic, però genera fragments massa curts i poc representatius de documents empresarials reals.

Per `v0.3` es proposa treballar amb fragments d'entre aproximadament:

```text
80–200 paraules
```

La distribució de longitud es controlarà perquè sigui similar entre les cinc classes.

Una possible estratègia és dividir les mostres en intervals:

```text
80–119 paraules
120–159 paraules
160–200 paraules
```

i seleccionar una quantitat similar de documents de cada classe dins de cada interval.

Això permet reduir la capacitat del model d'utilitzar la longitud com a pista sense eliminar completament la variabilitat natural dels textos.

---

## 7. Selecció de fragments

A les versions anteriors alguns documents es truncaven començant sempre des de la primera paraula.

Aquesta estratègia pot introduir pistes molt fortes, ja que els inicis dels documents acostumen a contenir elements com:

```text
Privacy Policy
Product Details
Job Responsibilities
Terms and Conditions
```

A `v0.3`, quan el document original sigui més llarg que la longitud desitjada, el fragment es podrà extreure des d'una posició variable del document.

La selecció serà aleatòria però reproduïble mitjançant:

```text
random_state = 42
```

D'aquesta manera, els models hauran de basar-se en una part més variada del contingut documental.

---

## 8. Neteja i normalització

La neteja estarà orientada principalment a eliminar artefactes de procedència i problemes de format.

Entre els elements que es normalitzaran hi ha:

* URLs;
* HTML i marques de format;
* salts de línia i espais redundants;
* placeholders d'anonimització com `XXXX`;
* valors buits convertits accidentalment a strings com `None` o `nan`;
* identificadors interns;
* metadades explícites que revelin directament la font;
* estructures artificials afegides pel procés de construcció del dataset.

No s'eliminarà vocabulari legítimament relacionat amb les classes.

Per exemple, termes com:

```text
refund
agreement
employment
market
product
```

poden ser informatius per distingir els tipus documentals i formen part del contingut que realment hauria d'aprendre el classificador.

Per tant, no s'utilitzarà una blacklist extensa de vocabulari semàntic amb l'únic objectiu de reduir el rendiment dels models.

---

## 9. Control de duplicats

Les versions anteriors ja eliminaven duplicats exactes i normalitzats.

A `v0.3` aquest control es reforçarà perquè algunes de les noves fonts contenen estructures o plantilles molt similars.

Es contemplen tres nivells:

1. duplicats exactes;
2. duplicats després de normalitzar el text;
3. detecció de textos molt similars o plantilles repetitives.

Per al tercer cas es podrà estudiar una aproximació basada en similitud textual, per exemple mitjançant representacions TF-IDF i similitud cosinus.

Aquest control és especialment important per evitar que textos pràcticament idèntics apareguin simultàniament als conjunts d'entrenament i test.

---

## 10. Metadades i traçabilitat

Cada mostra continuarà mantenint informació sobre la seva procedència.

Com a mínim es conservaran camps equivalents a:

```text
text
label
label_text
source_dataset
source_split
original_label
text_length_words
original_text_length_words
```

Això permetrà estudiar posteriorment el rendiment dels models segons la font i detectar si existeixen diferències sistemàtiques entre datasets.

La informació de procedència no serà utilitzada com a entrada del classificador.

---

## 11. Comparació amb les versions anteriors

Les tres versions tindran funcions diferents dins del projecte.

### v0.1.1

Dataset inicial amb longitud relativament natural.

Permet estudiar el comportament dels models en unes dades poc controlades i va permetre detectar els primers biaixos.

### v0.2

Dataset diagnòstic amb totes les mostres truncades a 30 paraules.

La seva funció principal és demostrar experimentalment l'efecte del control de longitud.

No es considera necessàriament el dataset principal del benchmark final.

### v0.3

Dataset multi-font i amb controls metodològics més estrictes.

Es planteja com a principal candidat per realitzar les comparacions finals entre models.

---

## 12. Resultat esperat

No s'estableix com a objectiu obtenir una accuracy o un Macro-F1 determinats.

Un rendiment elevat continuarà sent vàlid si el model l'obté després d'haver reduït les principals fonts de biaix identificades.

El que es pretén és que el resultat representi millor la capacitat del model de generalitzar sobre diferents tipus de documents empresarials i no simplement la seva capacitat per reconèixer la font, la longitud o la plantilla del text.

---

## 13. Estat del disseny

En aquest punt s'han identificat dues fonts candidates per cadascuna de les cinc classes.

El següent pas serà implementar el procés de construcció de `v0.3`, aplicant de manera uniforme els criteris de:

* selecció de fonts;
* balanceig;
* longitud;
* fragmentació;
* neteja;
* deduplicació;
* traçabilitat;
* reproduïbilitat.

Una vegada construït el dataset, es repetirà el procés de validació i s'executaran els mateixos baselines diagnòstics utilitzats amb les versions anteriors.

Aquesta comparació permetrà determinar si les modificacions introduïdes han reduït els biaixos detectats i si `v0.3` és adequada com a dataset principal per a l'avaluació posterior dels models.
