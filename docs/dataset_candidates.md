# Datasets candidats per al dataset compost

Aquest document registra únicament datasets candidats que poden servir com a font per construir una classe documental dins del dataset compost del TFG.

L’objectiu és construir un dataset final amb entre 5 i 7 categories documentals empresarials, clares, independents i amb baix risc de solapament conceptual.

---

## 1. Estat global de classes candidates

| Classe final candidata | Descripció | Dataset candidat principal | Estat |
|---|---|---|---|
| `complaint` | Queixes o reclamacions de clients | `WillisBack/dataset-financial-user-claim` | Acceptar provisionalment |
| `news` | Notícies empresarials, econòmiques o financeres | `KrossKinetic/SP500-Financial-News-Articles-Time-Series` | Acceptar provisionalment |
| `contract` | Contractes o fragments contractuals | Pendent | No explorat |
| `financial_report` | Informes o comunicats financers | Pendent | No explorat |
| `product_description` | Descripcions comercials de productes o serveis | `UniqueData/asos-e-commerce-dataset` | Acceptar provisionalment amb neteja |
| `policy_or_terms` | Polítiques, condicions o termes de servei | `joelniklaus/online_terms_of_service` | Acceptar provisionalment amb filtratge |
| `support_request` | Sol·licituds o incidències de suport | Pendent | Problemàtica si se solapa amb `complaint` |
| `job_posting` | Ofertes laborals o descripcions de lloc de treball | `jacob-hugging-face/job-descriptions` | Acceptar provisionalment |

---

## 2. Criteris específics per acceptar una font

Una font candidata només s’acceptarà si compleix aquests criteris:

- representa clarament una classe documental concreta;
- el text és directament usable sense OCR;
- no se solapa conceptualment amb una altra classe candidata;
- té prou mostres per extreure un subconjunt equilibrat;
- es pot carregar o processar de manera raonable en local;
- permet conservar traçabilitat amb el dataset original;
- la llicència és acceptable o, com a mínim, revisable per a ús acadèmic;
- no introdueix marques artificials massa evidents que facin trivial la classificació.

---

## 3. Fonts candidates explorades

---

### 3.1. Classe final candidata: `complaint`

#### Dataset candidat

| Camp | Valor |
|---|---|
| Nom del dataset | `WillisBack/dataset-financial-user-claim` |
| Font | Hugging Face |
| Possible classe final | `complaint` |
| Domini | Financer, reclamacions de consumidors |
| Idioma | Anglès |
| Tasca original | Classificació de queixes per producte financer |
| Tipus de text | Narratives de queixes o reclamacions |
| Splits | `train`, `test` |
| Mostres train | 293698 |
| Mostres test | 73425 |
| Columnes | `text`, `label` |
| Nombre de classes originals | 11 |
| Llicència | No detectada automàticament pel builder |
| Estat | Acceptar provisionalment com a font per a `complaint` |

#### Classes originals

| Label original | Categoria |
|---:|---|
| 0 | Bank account |
| 1 | Consumer Loan |
| 2 | Credit card |
| 3 | Credit reporting |
| 4 | Debt collection |
| 5 | Money transfer |
| 6 | Mortgage |
| 7 | Other financial service |
| 8 | Payday loan |
| 9 | Student loan |
| 10 | Vehicle loan or lease |

#### Distribució observada al train

| Categoria original | Mostres | Percentatge |
|---|---:|---:|
| Credit reporting | 88234 | 30.04% |
| Debt collection | 67454 | 22.97% |
| Mortgage | 42356 | 14.42% |
| Credit card | 33198 | 11.30% |
| Bank account | 22171 | 7.55% |
| Student loan | 17425 | 5.93% |
| Consumer Loan | 7554 | 2.57% |
| Money transfer | 5562 | 1.89% |
| Payday loan | 4924 | 1.68% |
| Vehicle loan or lease | 4576 | 1.56% |
| Other financial service | 244 | 0.08% |

#### Exemples observats

```text
I am filing a complaint on a hard inquiry that was made on my credit report without my authorization.

I paid off the balance as stated when I signed into online banking...

I paid off most of the loan and my husband lost his job...
```

#### Avantatges

- Representa clarament queixes o reclamacions de clients.
- El text és directament usable sense OCR.
- Té un volum molt elevat de mostres.
- Té particions `train` i `test`.
- El domini financer encaixa amb l’àmbit empresarial.
- És una bona font per construir la classe documental `complaint`.

#### Limitacions

- El dataset és massa gran per utilitzar-lo complet en un benchmark local.
- Caldrà extreure un subconjunt manejable.
- Les etiquetes originals no seran les classes finals, sinó metadades.
- Els textos poden ser més llargs que els d’altres classes candidates.
- Conté placeholders d’anonimització com `XXXX`.
- Existeix risc que el model aprengui característiques pròpies d’aquest dataset i no només el tipus documental.

#### Decisió preliminar

S’accepta provisionalment com a font candidata per a la classe `complaint` dins del dataset compost.

En la construcció final, totes les mostres seleccionades rebran:

```text
label_text = complaint
source_dataset = WillisBack/dataset-financial-user-claim
original_label = categoria financera original
```

---

## 4. Datasets descartats o deixats en pausa

De moment, es deixen fora d’aquest document els datasets explorats que encaixaven millor amb una estratègia de dataset únic o amb altres tipus de tasques:

| Dataset | Motiu |
|---|---|
| `mteb/banking77` | És classificació d’intencions bancàries, no una classe documental clara per al dataset compost |
| `mteb/FinancialPhrasebankClassification` | És sentiment financer, no una classe documental clara |
| `PolyAI/banking77` | No carregable directament amb la versió actual de `datasets` per dependència de script antic |

---

### 3.2. Classe final candidata: `news`

#### Dataset candidat

| Camp | Valor |
|---|---|
| Nom del dataset | `KrossKinetic/SP500-Financial-News-Articles-Time-Series` |
| Font | Hugging Face |
| Possible classe final | `news` |
| Domini | Notícies financeres i empresarials |
| Idioma | Anglès |
| Tasca original | Recull d’articles financers relacionats amb empreses de l’S&P 500 |
| Tipus de text | Articles de notícies financeres |
| Splits | `train` |
| Mostres train | 4589 |
| Columnes | `id_`, `links`, `symbol`, `company`, `Title`, `Text`, `Publishdate` |
| Llicència | No detectada automàticament pel builder |
| Estat | Acceptar provisionalment com a font per a `news` |

#### Exemples observats

```text
Stocks making the biggest moves midday: Palo Alto Networks, 3M, Amedisys, Target and more

3M will spin off its health-care business into a new public company

3M to cut 2,500 jobs as demand weakens, profit drops
```

#### Avantatges

- Representa clarament notícies financeres i empresarials.
- Els textos són articles complets, no només frases curtes.
- El dataset és relativament petit i viable per treballar en local.
- Conté títol i cos de notícia, cosa que permet construir un text documental ric.
- Encaixa bé amb una classe final `news` dins del dataset compost.

#### Limitacions

- Només disposa de split `train`; caldrà crear una partició pròpia `train/test`.
- La llicència no ha estat detectada automàticament.
- Pot tenir biaix d’estil perquè molts articles provenen d’una mateixa font periodística.
- Caldrà eliminar o no utilitzar com a entrada camps com `links`, `symbol`, `company` i `Publishdate`.
- Cal decidir si el text final serà només `Text` o la concatenació de `Title` i `Text`.
- Pot contenir marques pròpies d’articles periodístics, com signatures o notes de contribució.

#### Decisió preliminar

S’accepta provisionalment com a font candidata per a la classe `news` dins del dataset compost.

En la construcció final, les mostres seleccionades podrien rebre:

```text
label_text = news
source_dataset = KrossKinetic/SP500-Financial-News-Articles-Time-Series
original_label = None
```

Com a text d’entrada, es valorarà utilitzar:

```text
Title + "\n\n" + Text
```

sempre que això no introdueixi marques artificials excessives.

---

### 3.3. Classe final candidata: `policy_or_terms`

#### Dataset candidat

| Camp | Valor |
|---|---|
| Nom del dataset | `joelniklaus/online_terms_of_service` |
| Font | Hugging Face |
| Possible classe final | `policy_or_terms` |
| Domini | Termes de servei, condicions d’ús, clàusules contractuals digitals |
| Idioma útil | Anglès |
| Tasca original | Detecció/anotació de clàusules potencialment injustes en termes de servei |
| Tipus de text | Frases o clàusules de termes de servei |
| Splits | `train`, `validation`, `test` |
| Mostres train totals | 19942 |
| Mostres train en anglès | 5378 |
| Mostres train en anglès netes | 3979 |
| Mostres train en anglès netes i legalment rellevants | 522 |
| Columna de text | `sentence` |
| Columnes útils com a metadades | `language`, `company`, `unfairness_level`, `all_topics` |
| Llicència | No detectada automàticament pel builder |
| Estat | Acceptar provisionalment amb filtratge |

#### Criteri de filtratge proposat

Per utilitzar aquest dataset dins del dataset compost, es proposa seleccionar només mostres que compleixin:

```text
language == "en"
sentence no és soroll
sentence té almenys 8 paraules
unfairness_level != "untagged" o all_topics no és buit
```

Aquest filtratge redueix el soroll i manté frases més representatives de termes de servei o clàusules contractuals digitals.

#### Distribució observada després del filtratge legal

| Unfairness level | Mostres | Percentatge |
|---|---:|---:|
| potentially_unfair | 395 | 75.67% |
| clearly_unfair | 91 | 17.43% |
| clearly_fair | 36 | 6.90% |

#### Distribució de topics observada

| Topic | Mostres | Percentatge aproximat |
|---|---:|---:|
| ltd | 185 | 35.44% |
| ter | 90 | 17.24% |
| ch | 75 | 14.37% |
| j | 52 | 9.96% |
| use | 46 | 8.81% |
| law | 46 | 8.81% |
| cr | 39 | 7.47% |
| a | 28 | 5.36% |
| pinc | 19 | 3.64% |

#### Exemples observats

```text
These terms and conditions, as may be amended from time to time, apply to all our services directly or indirectly made available online, through any mobile device, by email or by telephone.

By accessing, browsing and using our website or applications, you acknowledge and agree to have read, understood and agreed to the terms and conditions set out below.

Booking.com may, at its discretion, alter, limit or modify the Genius programme structure or any other feature of the programme, for any reason, without prior notice.
```

#### Avantatges

- Representa clarament termes de servei i condicions d’ús.
- Té exemples reals d’empreses digitals conegudes.
- Es pot carregar correctament amb `datasets`.
- Té splits `train`, `validation` i `test`.
- Les metadades permeten conservar informació sobre empresa, nivell d’injustícia i topics.
- Pot aportar una classe documental legal/digital diferenciada de `news` i `complaint`.

#### Limitacions

- No són contractes complets, sinó frases o clàusules.
- El nombre de mostres legalment rellevants en anglès és limitat.
- Cal aplicar filtratge per eliminar soroll.
- Algunes frases poden ser massa curtes o massa genèriques.
- Pot haver-hi diferències importants de longitud respecte a altres classes.
- La categoria final s’hauria de defensar com `policy_or_terms`, no com `contract`.

#### Decisió preliminar

S’accepta provisionalment com a font candidata per a la classe `policy_or_terms`.

En la construcció final, les mostres seleccionades rebran:

```text
label_text = policy_or_terms
source_dataset = joelniklaus/online_terms_of_service
original_label = unfairness_level
```

Com a text d’entrada s’utilitzarà la columna:

```text
sentence
```

---

### 3.4. Classe final candidata: `product_description`

#### Dataset candidat

| Camp | Valor |
|---|---|
| Nom del dataset | `UniqueData/asos-e-commerce-dataset` |
| Font | Hugging Face |
| Possible classe final | `product_description` |
| Domini | E-commerce, moda, productes comercials |
| Idioma | Anglès |
| Tasca original | Recull de productes d’e-commerce |
| Tipus de text | Descripcions comercials de productes |
| Splits | `train` |
| Mostres train | 30845 |
| Columnes | `url`, `name`, `size`, `category`, `price`, `color`, `sku`, `description`, `images` |
| Columna principal de text | `description`, combinada amb `name` |
| Llicència | No detectada automàticament pel builder |
| Estat | Acceptar provisionalment amb neteja |

#### Anàlisi de qualitat observada

| Mètrica | Valor |
|---|---:|
| Files totals | 30845 |
| SKUs únics | 29971 |
| Noms únics | 29493 |
| Descripcions originals úniques | 29971 |
| Textos nets amb almenys 20 paraules | 30827 |
| Textos nets únics | 29971 |
| Ràtio aproximada de duplicats | 2.78% |

#### Transformació proposada

La columna `description` conté una estructura tipus llista de diccionaris amb seccions com:

```text
Product Details
Brand
Size & Fit
Look After Me
About Me
```

Es proposa transformar-la en un text únic combinant:

```text
name + ". " + parsed_description
```

Exemple de text final:

```text
New Look trench coat in camel. Product Details: Coats & Jackets by New Look...
Brand: Since setting up shop in the 60s, New Look has become...
Size & Fit: Model wears...
Look After Me: Machine wash according to instructions on care label...
About Me: Stretch, plain-woven fabric...
```

#### Avantatges

- Representa clarament descripcions comercials de productes.
- Té un volum suficient de mostres per extreure un subconjunt equilibrat.
- El percentatge de duplicats observat és baix.
- El text és directament usable després d’un procés de parseig i neteja.
- És una classe documental força diferent de `complaint`, `news` i `policy_or_terms`.
- Pot aportar varietat al benchmark, incorporant textos comercials d’e-commerce.

#### Limitacions

- Només disposa de split `train`; caldrà crear una partició pròpia.
- La columna `description` requereix parseig.
- Algunes seccions poden tenir patrons molt repetitius.
- El domini està centrat en moda i ASOS, cosa que pot introduir biaix de font.
- Caldrà eliminar o ignorar camps com `url`, `images`, `sku` i `price` com a entrada textual.
- Caldrà eliminar duplicats abans de construir el dataset final.

#### Decisió preliminar

S’accepta provisionalment com a font candidata per a la classe `product_description`.

En la construcció final, les mostres seleccionades rebran:

```text
label_text = product_description
source_dataset = UniqueData/asos-e-commerce-dataset
original_label = category
```

Com a text d’entrada es valorarà utilitzar:

```text
name + ". " + parsed_description
```

---

### 3.5. Classe final candidata: `job_posting`

#### Dataset candidat

| Camp | Valor |
|---|---|
| Nom del dataset | `jacob-hugging-face/job-descriptions` |
| Font | Hugging Face |
| Possible classe final | `job_posting` |
| Domini | Recursos humans, ofertes laborals |
| Idioma | Anglès |
| Tasca original | Recull de descripcions de llocs de treball |
| Tipus de text | Ofertes de feina / job descriptions |
| Splits | `train` |
| Mostres train | 853 |
| Mostres útils amb almenys 30 paraules | 842 |
| Textos nets únics | 841 |
| Ràtio aproximada de duplicats | 0.12% |
| Columnes | `company_name`, `job_description`, `position_title`, `description_length`, `model_response` |
| Columna principal de text | `job_description`, combinada amb `position_title` |
| Llicència | No detectada automàticament pel builder |
| Estat | Acceptar provisionalment |

#### Anàlisi de longitud observada

| Mètrica | Valor |
|---|---:|
| Paraules mínimes | 37 |
| Paraules màximes | 3581 |
| Mitjana de paraules | 492.11 |
| Mediana de paraules | 451.50 |

#### Transformació proposada

Es proposa construir el text final combinant:

```text
position_title + ". " + job_description
```

No s’utilitzarà la columna `model_response` com a entrada del model, ja que sembla una resposta estructurada generada o processada per un model.

#### Exemples observats

```text
Sales Specialist. minimum qualifications bachelors degree or equivalent practical experience...

Apple Solutions Consultant. description as an asc you will be highly influential...

Web Developer. at trackfive weve got big goals were on a mission to revolutionize recruiting...
```

#### Avantatges

- Representa clarament una classe documental empresarial de recursos humans.
- Té molt pocs duplicats.
- Els textos són informatius i suficientment llargs.
- La classe és conceptualment diferent de `complaint`, `news`, `policy_or_terms` i `product_description`.
- Té prou mostres per construir un subconjunt balancejat petit.

#### Limitacions

- Només disposa de split `train`; caldrà crear una partició pròpia.
- El nombre total de mostres és menor que en altres fonts.
- Alguns textos són molt llargs i caldrà truncar o controlar la longitud.
- La columna `model_response` no s’hauria d’utilitzar per evitar contaminació del benchmark.
- La llicència no ha estat detectada automàticament.

#### Decisió preliminar

S’accepta provisionalment com a font candidata per a la classe `job_posting`.

En la construcció final, les mostres seleccionades rebran:

```text
label_text = job_posting
source_dataset = jacob-hugging-face/job-descriptions
original_label = position_title
```

Com a text d’entrada es valorarà utilitzar:

```text
position_title + ". " + job_description
```