# Regles de construcció per font del dataset v0.3

## 1. Objectiu

Aquest document defineix les regles específiques que s'aplicaran a cadascuna de les fonts de dades utilitzades per construir el dataset compost `v0.3`.

L'objectiu és transformar fonts heterogènies en mostres comparables, mantenint el contingut semàntic dels documents però reduint artefactes específics de la font que podrien facilitar artificialment la classificació.

Cada classe estarà formada per dues fonts independents.

---

# 2. Classe `complaint`

## 2.1. WillisBack — Financial User Claims

**Dataset**

```text
WillisBack/dataset-financial-user-claim
```

**Camp textual principal**

```text
text
```

**Etiqueta final**

```text
complaint
```

**Regles**

* Utilitzar únicament el contingut de la columna `text`.
* Eliminar textos buits.
* Exigir una longitud mínima suficient per generar el fragment final.
* Normalitzar marques d'anonimització com `XXXX`.
* Eliminar o normalitzar URLs.
* No utilitzar la categoria financera original com a entrada del model.
* Conservar la categoria original únicament com a metadada.

**Metadades**

```text
source_dataset = WillisBack/dataset-financial-user-claim
original_label = categoria financera original
```

---

## 2.2. Yelp

**Dataset**

```text
Yelp/yelp_review_full
```

**Camp textual principal**

```text
text
```

**Etiqueta final**

```text
complaint
```

Inicialment es consideren únicament:

```text
label = 0
```

corresponent a ressenyes d'una estrella.

No obstant això, una ressenya negativa no implica necessàriament una reclamació. Per aquest motiu s'ha realitzat una validació manual inicial de 100 mostres.

Resultat:

```text
complaint: 79
negative_review: 19
unclear: 2
```

**Regles**

* Considerar inicialment només ressenyes d'una estrella.
* Utilitzar únicament mostres validades com a `complaint`.
* No utilitzar automàticament totes les ressenyes negatives.
* No aplicar filtres basats en paraules com `refund`, `manager` o `customer service`, ja que això podria introduir un nou biaix.
* Eliminar duplicats.
* Aplicar els mateixos criteris de longitud que a la resta de fonts.

**Observació**

Serà necessari ampliar posteriorment la mostra validada manualment per obtenir el nombre definitiu de documents Yelp necessaris per `v0.3`.

---

# 3. Classe `news`

## 3.1. SP500 Financial News

**Dataset**

```text
KrossKinetic/SP500-Financial-News-Articles-Time-Series
```

**Camp textual principal**

```text
Text
```

**Etiqueta final**

```text
news
```

A diferència de versions anteriors, no es concatenarà sistemàticament `Title + Text`.

**Regles**

* Utilitzar principalment la columna `Text`.
* No utilitzar `symbol`, `company`, `Publishdate`, `links` o altres metadades com a entrada.
* Eliminar URLs.
* Normalitzar marques editorials quan siguin clarament metadades.
* Mantenir el vocabulari financer i empresarial legítim.

---

## 3.2. Reuters Financial News

**Dataset**

```text
danidanou/Reuters_Financial_News
```

**Camp textual principal**

```text
Article
```

**Etiqueta final**

```text
news
```

**Camps disponibles**

```text
Headline
Journalists
Date
Link
Summary
Article
```

**Regles**

* Utilitzar `Article` com a text principal.
* No utilitzar `Headline`, `Journalists`, `Date` o `Link` com a entrada.
* Eliminar URLs.
* Normalitzar marques editorials clarament associades a Reuters quan apareguin com a metadades.

Exemples:

```text
Reporting by ...
Additional reporting by ...
```

* No eliminar vocabulari financer o empresarial legítim.

---

# 4. Classe `job_posting`

## 4.1. Jacob Hugging Face Job Descriptions

**Dataset**

```text
jacob-hugging-face/job-descriptions
```

**Camp textual principal**

```text
job_description
```

**Etiqueta final**

```text
job_posting
```

En versions anteriors es construïa el text mitjançant:

```text
position_title + job_description
```

A `v0.3` s'utilitzarà principalment `job_description`.

**Regles**

* No concatenar sistemàticament `position_title`.
* Utilitzar el contingut de `job_description`.
* No utilitzar `model_response`.
* Eliminar textos buits.
* Aplicar control de longitud i duplicats.

**Motivació**

El títol de l'oferta pot revelar massa directament que el document és una oferta laboral.

---

## 4.2. Recruitment Dataset Job Descriptions

**Dataset**

```text
lang-uk/recruitment-dataset-job-descriptions-english
```

**Camp textual principal**

```text
Long Description
```

**Etiqueta final**

```text
job_posting
```

**No utilitzar com a text**

```text
Position
Company Name
Exp Years
Primary Keyword
English Level
Published
```

Aquests camps es podran conservar com a metadades quan siguin útils.

**Regles**

* Utilitzar `Long Description`.
* Eliminar textos buits.
* Controlar textos duplicats o gairebé duplicats.
* Vigilar plantilles repetitives.
* Excloure mostres amb contingut predominantment en altres llengües.
* Intentar evitar una concentració excessiva de documents gairebé idèntics procedents de la mateixa empresa.

**Observació**

Aquesta font està molt orientada al sector tecnològic, per la qual cosa aquesta limitació s'haurà de documentar.

---

# 5. Classe `policy_or_terms`

## 5.1. Online Terms of Service

**Dataset**

```text
joelniklaus/online_terms_of_service
```

**Camp textual principal**

```text
sentence
```

**Etiqueta final**

```text
policy_or_terms
```

**Filtres**

* Utilitzar únicament:

```text
language == en
```

* Aplicar els criteris de rellevància jurídica utilitzats en les versions anteriors.
* Eliminar URLs i soroll.
* Excloure textos massa curts quan no puguin formar una mostra útil.

**Limitació**

Aquesta font conté principalment frases o clàusules curtes, mentre que la resta de fonts disposen de documents molt més llargs.

Per aquest motiu queda pendent estudiar si és possible agrupar frases consecutives del mateix document o empresa per construir fragments més naturals d'entre aproximadament 80 i 200 paraules.

Aquesta agrupació només es realitzarà si es pot garantir que les frases pertanyen al mateix document original i mantenen un ordre coherent.

---

## 5.2. Privacy Policies

**Dataset**

```text
chenghao/tos_pp_dataset
```

**Configuració**

```text
privacy_glue__policy_detection
```

**Etiqueta original requerida**

```text
is_policy
```

**Camp textual**

El contingut es troba dins del JSON de la columna `document`.

S'utilitzarà:

```text
document.text
```

**No utilitzar**

```text
document.title
```

com a part del text del classificador.

Molts títols contenen expressions com:

```text
privacy policy
privacy & cookies
```

que podrien facilitar excessivament la classificació.

**Regles**

* Parsejar el JSON.
* Conservar només documents amb etiqueta `is_policy`.
* Utilitzar `document.text`.
* Eliminar HTML i marques de format.
* Aplicar control de longitud i duplicats.

La inspecció ha identificat:

```text
1105 documents is_policy
1100 documents amb >= 80 paraules
1096 documents amb >= 100 paraules
```

Per tant, aquesta font disposa de suficients mostres.

---

# 6. Classe `product_description`

## 6.1. Shopify Product Catalogue

**Dataset**

Shopify/product-catalogue

**Camp textual principal**

product_description

**Etiqueta final**

product_description

**Regles**

- Utilitzar principalment `product_description`.
- Detectar automàticament la llengua i conservar únicament textos en anglès.
- Eliminar HTML, CSS i altres marques de format.
- Normalitzar problemes evidents de codificació.
- Eliminar textos buits.
- Aplicar el control comú de longitud.
- No utilitzar `ground_truth_category`, `ground_truth_brand` o altres metadades com a entrada del classificador.
- Conservar aquestes variables només si són útils per a la traçabilitat o l'anàlisi posterior.
- Aplicar control de duplicats exactes i normalitzats.

La inspecció de viabilitat ha identificat 1909 descripcions angleses sobre 2576 mostres inspeccionades, de les quals 1038 contenen almenys 80 paraules.

Aquesta font substitueix `UniqueData/asos-e-commerce-dataset` en `v0.3`, ja que ASOS no proporcionava suficients textos nets amb la longitud necessària i estava excessivament concentrat en el domini de la moda.

---

## 6.2. ESCI / Amazon Products

**Dataset**

```text
tasksource/esci
```

**Filtres inicials**

```text
product_locale == "us"
```

Primer s'eliminaran repeticions utilitzant:

```text
product_id
```

ja que una mateixa referència de producte apareix associada a múltiples queries.

**Construcció del text**

El text es construirà a partir de:

```text
product_title
product_description
product_bullet_point
```

Només s'afegirà un camp quan el seu valor sigui realment existent.

S'utilitzarà un control equivalent a:

```python
pd.notna(value)
```

per evitar strings artificials com:

```text
nan
None
```

**No utilitzar com a entrada**

```text
query
query_id
esci_label
product_brand
product_color
```

**Regles**

* Deduplicar inicialment per `product_id`.
* Seleccionar productes dels EUA.
* Construir el text amb títol, descripció i bullet points.
* Eliminar HTML.
* Eliminar duplicats textuals.
* Aplicar els mateixos criteris de longitud que a les altres classes.

La inspecció ha identificat aproximadament:

```text
979714 productes únics US
735957 amb >= 50 paraules
632996 amb >= 80 paraules
576623 amb >= 100 paraules
```

Per tant, existeix suficient volum per seleccionar mostres diverses.

---

# 7. Regles comunes de neteja

Totes les fonts passaran per un procés comú de neteja.

Es normalitzaran:

* HTML;
* URLs;
* salts de línia;
* espais múltiples;
* placeholders d'anonimització;
* identificadors interns;
* camps buits;
* strings artificials `nan` o `None`;
* marques explícites de procedència quan siguin metadades.

No s'eliminarà vocabulari legítimament relacionat amb el tipus documental.

Per exemple:

```text
refund
agreement
employee
market
product
privacy
```

poden formar part legítima de la semàntica del document.

L'objectiu no és reduir artificialment la precisió del classificador, sinó eliminar pistes que només existeixen per la forma en què s'ha construït o publicat el dataset.

---

# 8. Control de longitud

La longitud objectiu de `v0.3` serà aproximadament:

```text
80–200 paraules
```

Es buscarà que la distribució sigui comparable entre les cinc classes.

Inicialment es consideren tres intervals:

```text
80–119
120–159
160–200
```

amb una representació similar de cada interval dins de cada classe.

Abans d'implementar definitivament aquesta regla s'ha de resoldre el cas de `joelniklaus/online_terms_of_service`, ja que moltes de les seves mostres són frases curtes.

---

# 9. Selecció de fragments

Quan un document superi la longitud necessària, no s'utilitzaran sempre les primeres paraules.

S'extraurà un fragment des d'una posició variable.

La selecció serà reproduïble mitjançant:

```text
random_state = 42
```

Aquesta decisió redueix la dependència de capçaleres i estructures inicials típiques.

---

# 10. Control de duplicats

S'aplicaran tres nivells de control:

1. duplicats exactes;
2. duplicats després de normalitzar el text;
3. textos molt similars o plantilles repetitives.

Per estudiar el tercer cas es podrà utilitzar TF-IDF i similitud cosinus.

L'objectiu principal és evitar que versions gairebé idèntiques d'un document apareguin tant a train com a test.

---

# 11. Balanceig de fonts

La configuració prevista és:

```text
400 documents per classe
200 documents de la font A
200 documents de la font B
```

Per tant:

```text
5 classes × 400 = 2000 documents
```

La distribució final serà balancejada tant per classe com per font dins de cada classe.

---

# 12. Traçabilitat

Cada mostra conservarà informació sobre la seva procedència.

Com a mínim:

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

Si és útil, es podran afegir identificadors interns de grup o font per permetre anàlisis posteriors.

Aquestes metadades no s'utilitzaran com a entrada dels classificadors.

---

# 13. Avaluació relacionada amb la font

La diversificació de fonts permetrà realitzar dues formes d'avaluació.

## Avaluació estàndard

Les dues fonts de cada classe es combinaran i posteriorment es realitzarà una partició train/test estratificada.

Aquesta configuració facilitarà la comparació amb els experiments de `v0.1.1` i `v0.2`.

## Avaluació cross-source

També es podrà estudiar la capacitat de generalització entre fonts.

Per exemple:

```text
TRAIN

complaint -> WillisBack
news -> SP500
job_posting -> jacob-HF
policy_or_terms -> online_terms_of_service
product_description -> ASOS
```

i:

```text
TEST

complaint -> Yelp
news -> Reuters
job_posting -> lang-uk
policy_or_terms -> privacy policies
product_description -> ESCI
```

Posteriorment es podrà repetir l'experiment invertint les fonts.

Aquesta configuració permet estudiar si un model és capaç d'aprendre el tipus documental i generalitzar-lo a una font que no ha vist durant l'entrenament.

---

# 14. Punt pendent abans de la implementació

Abans de desenvolupar `build_dataset_v03.py`, queda un punt metodològic per resoldre:

```text
joelniklaus/online_terms_of_service
```

La majoria de mostres d'aquesta font són clàusules o frases curtes.

S'ha de determinar si es poden agrupar frases consecutives del mateix document per obtenir fragments d'una longitud comparable a la resta de fonts.

Aquest serà l'últim estudi de viabilitat abans de començar la implementació definitiva de `v0.3`.
