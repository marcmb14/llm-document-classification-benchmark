# Protocol experimental del benchmark

## 1. Objectiu del protocol

Aquest document defineix el protocol experimental que s'utilitzarà per comparar els models de llenguatge dins del benchmark de classificació de documents empresarials.

L'objectiu és garantir que tots els models siguin avaluats sota unes condicions homogènies i reproduïbles, de manera que les diferències observades en els resultats es puguin atribuir principalment al comportament dels models i no a diferències en les dades, les mètriques o el procediment d'avaluació.

El protocol es defineix abans de seleccionar i executar els models finals amb l'objectiu d'evitar modificar les condicions experimentals en funció dels resultats obtinguts.

---

## 2. Dataset utilitzat

La versió oficial del dataset per al benchmark és:

`composite_business_docs_v0_3`

Aquesta versió conté:

- 2.000 documents;
- 5 classes;
- 400 documents per classe;
- 2 fonts independents per classe;
- 200 documents per font.

Les classes són:

- `complaint`
- `job_posting`
- `news`
- `policy_or_terms`
- `product_description`

El dataset v0.3 es considera congelat i no es modificarà durant la fase d'avaluació dels models.

El SHA-256 de la versió utilitzada és:

`b390e5de537478ae925194760fcd959fb028dde46d40f484dca0756d37d992d7`

Aquest hash permet verificar que tots els experiments s'executen sobre exactament la mateixa versió del dataset.

---

## 3. Particions del dataset

El dataset es divideix en tres conjunts:

| Split | Documents | Documents per classe | Documents per font |
|---|---:|---:|---:|
| Train | 1.400 | 280 | 140 |
| Validation | 300 | 60 | 30 |
| Test | 300 | 60 | 30 |

La divisió s'ha realitzat independentment dins de cadascuna de les deu fonts, de manera que totes mantenen exactament la mateixa representació en els tres splits.

### 3.1. Train

El conjunt de train es podrà utilitzar per:

- entrenar models supervisats;
- realitzar fine-tuning, si s'inclou aquesta estratègia;
- seleccionar exemples per a experiments few-shot.

### 3.2. Validation

El conjunt de validation es podrà utilitzar per:

- seleccionar hiperparàmetres;
- definir el prompt utilitzat pels LLM;
- decidir el nombre d'exemples few-shot;
- validar el format de sortida dels models;
- seleccionar configuracions experimentals.

### 3.3. Test

El conjunt de test es reserva exclusivament per a l'avaluació final.

No s'utilitzarà per:

- seleccionar models;
- modificar prompts;
- seleccionar exemples few-shot;
- modificar hiperparàmetres;
- decidir configuracions experimentals.

Aquesta separació evita adaptar indirectament el benchmark als exemples del test.

---

## 4. Unitat d'avaluació

Cada document del conjunt d'avaluació serà classificat en exactament una de les cinc categories possibles.

Per tant, el problema es defineix com una classificació:

`single-label multiclass`

amb cinc classes.

Tots els models hauran de produir una de les següents etiquetes:

- `complaint`
- `job_posting`
- `news`
- `policy_or_terms`
- `product_description`

No s'acceptaran noves categories ni etiquetes intermèdies.

---

## 5. Mètriques de qualitat

### 5.1. Mètrica principal

La mètrica principal del benchmark serà:

`Macro-F1`

Macro-F1 calcula el F1 de cadascuna de les classes de manera independent i posteriorment en fa la mitjana.

Aquesta mètrica s'ha escollit perquè dona el mateix pes a totes les classes i permet detectar models que obtenen un bon resultat global però funcionen malament en una categoria concreta.

Tot i que el dataset està balancejat, Macro-F1 continua sent adequada perquè permet analitzar conjuntament precision i recall de totes les categories.

### 5.2. Mètriques secundàries

També es registraran:

- Accuracy
- Micro-F1
- Balanced Accuracy
- Precision per classe
- Recall per classe
- F1 per classe

En aquest dataset, com que totes les classes del test tenen el mateix nombre de mostres, Accuracy i Balanced Accuracy poden donar resultats molt semblants. Tot i així, es conservaran per mantenir una descripció completa del comportament dels models.

### 5.3. Matriu de confusió

Per cada model es generarà també una matriu de confusió.

Aquesta permetrà estudiar quines categories tendeixen a confondre's entre elles i realitzar una anàlisi qualitativa dels errors.

---

## 6. Baseline clàssic

El benchmark inclourà com a mínim un baseline clàssic basat en:

`TF-IDF + Logistic Regression`

Aquest model servirà com a punt de referència per determinar si els models de llenguatge aporten una millora respecte a un sistema de classificació textual tradicional.

Els experiments TF-IDF executats durant la construcció del dataset es consideren experiments diagnòstics de validació del dataset.

Per a la comparació final, el baseline s'haurà de tornar a executar utilitzant exclusivament els splits congelats de:

- train;
- validation;
- test.

D'aquesta manera, la puntuació final del baseline serà directament comparable amb la dels altres models.

---

## 7. Règims experimentals

Es consideren diferents formes d'utilitzar els models.

No tots els models hauran de participar necessàriament en tots els règims si la seva arquitectura no ho permet.

### 7.1. Zero-shot

En zero-shot el model haurà de classificar el document sense rebre cap exemple etiquetat.

El model rebrà:

- la descripció de la tasca;
- les cinc classes possibles;
- una definició breu de cada classe;
- el document a classificar.

No rebrà exemples procedents del dataset.

Aquest experiment permet estudiar la capacitat del model d'aplicar coneixement preentrenat directament a la tasca.

### 7.2. Few-shot

En few-shot el model rebrà, a més de la descripció de la tasca, un nombre reduït d'exemples etiquetats.

Els exemples few-shot:

- procediran exclusivament del train;
- mai procediran del validation o test;
- seran els mateixos per a tots els models comparables;
- es seleccionaran de manera reproduïble.

El nombre exacte d'exemples es determinarà utilitzant el conjunt de validation abans de l'avaluació final.

Per evitar ambigüitats, quan s'utilitzi el terme `n-shot` s'especificarà si es refereix a exemples totals o exemples per classe.

Preferentment s'utilitzarà la definició:

`n-shot per class`

de manera que totes les categories estiguin representades de forma equilibrada.

### 7.3. Fine-tuning

Es podrà considerar un experiment de fine-tuning si:

- existeix un model adequat;
- els recursos computacionals disponibles ho permeten;
- el cost temporal i computacional és compatible amb l'abast del TFG.

En aquest cas:

- train s'utilitzarà per entrenar;
- validation per seleccionar configuracions;
- test només per a l'avaluació final.

El fine-tuning no es considera obligatori per completar el benchmark.

---

## 8. Prompt per als models generatius

Els models generatius utilitzaran una estructura de prompt comuna.

L'objectiu és evitar que cada model rebi una formulació substancialment diferent de la tasca.

El prompt contindrà:

1. descripció de la tasca;
2. definició de les cinc classes;
3. instrucció d'escollir exactament una classe;
4. document;
5. instrucció de retornar únicament l'etiqueta.

L'estructura conceptual serà equivalent a:

Classify the following business document into exactly one of these categories:

- complaint
- job_posting
- news
- policy_or_terms
- product_description

[DEFINICIONS DE LES CLASSES]

Document:
[TEXT]

Return only the class label.

La versió exacta del prompt es definirà i validarà sobre el conjunt de validation abans d'executar el test.

Una vegada fixat, no es modificarà en funció dels resultats del test.

---

## 9. Decodificació dels LLM

Sempre que el model ho permeti, la generació s'executarà de manera determinista.

Preferentment:

`do_sample = False`

Això evita que dues execucions del mateix model sobre el mateix document produeixin resultats diferents únicament per mostreig aleatori.

La generació també utilitzarà un nombre reduït de tokens de sortida, ja que el model només necessita retornar una etiqueta.

Quan existeixi algun component aleatori, s'utilitzarà:

`random_state / seed = 42`

sempre que la llibreria ho permeti.

---

## 10. Normalització de la resposta del model

Les respostes dels models generatius es normalitzaran abans de comparar-les amb l'etiqueta real.

Es permetrà:

- eliminar espais inicials o finals;
- ignorar diferències entre majúscules i minúscules;
- eliminar signes de puntuació trivials al final.

Per exemple:

`News`

`news`

`news.`

podran interpretar-se com:

`news`

No es realitzarà, però, una correcció semàntica arbitrària de respostes incorrectes.

Si el model retorna una resposta que no es pot associar inequívocament a una de les cinc etiquetes, es registrarà com:

`invalid_output`

i es considerarà una predicció incorrecta.

També es conservarà la resposta original del model per permetre una auditoria posterior.

---

## 11. Reproduïbilitat

Quan sigui aplicable s'utilitzarà:

`RANDOM_STATE = 42`

Aquesta seed s'utilitzarà per:

- selecció d'exemples few-shot;
- models supervisats;
- operacions aleatòries;
- particions experimentals addicionals, si fossin necessàries.

També es registraran:

- nom exacte del model;
- versió o revision, quan sigui possible;
- llibreries utilitzades;
- configuració de generació;
- hiperparàmetres;
- prompt utilitzat;
- data d'execució;
- hardware utilitzat.

---

## 12. Mesura de l'eficiència computacional

El benchmark no compararà únicament la qualitat predictiva.

Per cada model es registraran també indicadors relacionats amb l'eficiència.

### 12.1. Temps de càrrega

Es registrarà, quan sigui aplicable:

`model_load_time_seconds`

Aquest valor mesura el temps necessari per carregar el model abans de començar la inferència.

### 12.2. Temps total d'inferència

Es registrarà:

`inference_time_seconds`

El temps de càrrega del model no s'inclourà dins d'aquest valor.

### 12.3. Temps mitjà per document

Es calcularà:

`average_time_per_document = inference_time / number_of_documents`

Aquesta mètrica permet comparar models independentment del nombre de documents processats.

### 12.4. Throughput

Es calcularà:

`documents_per_second = number_of_documents / inference_time`

Aquesta mètrica permet mesurar la capacitat de processament del model.

### 12.5. Memòria

Quan sigui tècnicament viable es registrarà també el consum màxim aproximat de memòria RAM durant l'execució.

---

## 13. Cost computacional o monetari

Per models executats localment no existeix un cost monetari directe per inferència, però es registraran els recursos computacionals utilitzats.

Si excepcionalment s'utilitzés algun servei extern o API, es registrarien:

- tokens d'entrada;
- tokens de sortida;
- cost total;
- cost mitjà per document.

Aquest tipus de model s'hauria d'identificar explícitament com una configuració externa i no confondre's amb els models executats localment.

---

## 14. Registre de prediccions

Cada experiment generarà un CSV de prediccions.

Com a mínim, s'intentarà conservar:

- `label`
- `label_text`
- `prediction`
- `prediction_text`
- `correct`
- `source_dataset`
- `model_name`
- `evaluation_regime`
- `raw_output`, quan sigui un model generatiu
- `inference_time`, quan es pugui mesurar per mostra

Això permetrà reproduir les mètriques i realitzar anàlisis d'errors sense haver de tornar a executar el model.

---

## 15. Registre resum dels experiments

A més de les prediccions individuals, es mantindrà un fitxer resum amb una fila per experiment.

Els camps podran incloure:

- model
- model_family
- regime
- parameters
- accuracy
- macro_f1
- micro_f1
- balanced_accuracy
- model_load_time
- inference_time
- average_time_per_document
- documents_per_second
- peak_memory_mb
- input_tokens
- output_tokens
- monetary_cost
- random_state
- dataset_version
- dataset_sha256

Aquest fitxer servirà com a base per construir posteriorment les taules comparatives de la memòria.

---

## 16. Anàlisi per classe

A més de les mètriques globals, s'analitzarà el rendiment individual de:

- complaint;
- job_posting;
- news;
- policy_or_terms;
- product_description.

Es prestarà especial atenció a:

- classes amb menor recall;
- classes amb menor precision;
- parelles de classes que es confonen habitualment;
- diferències sistemàtiques entre models.

---

## 17. Anàlisi per font

Com que el dataset conté dues fonts per classe, les prediccions també s'analitzaran segons:

`source_dataset`

Aquesta anàlisi permetrà detectar si un model funciona bé en una classe globalment però presenta problemes amb una de les seves dues fonts.

La informació de `source_dataset` només s'utilitzarà per a l'anàlisi dels resultats i mai com a entrada del model.

---

## 18. Avaluació cross-source

Durant la validació del dataset ja s'ha executat una avaluació cross-source amb el baseline TF-IDF + Logistic Regression.

Els resultats obtinguts han estat:

- A → B Macro-F1: 0.9659
- B → A Macro-F1: 0.9212
- Macro-F1 mitjà: 0.9436

Aquest experiment ha servit principalment per validar que el dataset v0.3 redueix la dependència d'una única font per classe.

En el benchmark final, l'avaluació principal dels models es realitzarà sobre el test congelat de 300 documents.

L'avaluació cross-source podrà utilitzar-se com a experiment complementari per models supervisats o fine-tuned, quan tingui sentit entrenar explícitament en una font i provar en una altra.

Per als models purament zero-shot aquest protocol no té exactament la mateixa interpretació, ja que no existeix entrenament sobre la font A.

---

## 19. Ordre experimental

Per reduir el risc de contaminació del test, el procés seguirà aquest ordre:

1. seleccionar els models candidats;
2. implementar-los;
3. validar que funcionen correctament amb train/validation;
4. definir el prompt;
5. definir la configuració zero-shot/few-shot;
6. seleccionar hiperparàmetres, si és necessari;
7. congelar la configuració de cada experiment;
8. executar el test;
9. guardar prediccions i mètriques;
10. analitzar els resultats.

No es repetirà el test simplement perquè el resultat d'un model sigui inesperat.

Només es repetirà una execució si s'identifica un error tècnic objectiu en l'experiment.

---

## 20. Criteri principal de comparació

La comparació principal dels models es realitzarà mitjançant:

`Macro-F1`

No obstant això, no es considerarà automàticament que el model amb major Macro-F1 sigui el millor model per a qualsevol escenari.

La conclusió final tindrà en compte conjuntament:

- qualitat de classificació;
- comportament per classe;
- robustesa entre fonts;
- temps d'execució;
- consum de recursos;
- mida del model;
- cost, quan sigui aplicable.

L'objectiu final del benchmark és estudiar el compromís entre qualitat predictiva i eficiència, no produir únicament un rànquing per una sola mètrica.

---

## 21. Decisions pendents

Aquest protocol fixa les regles generals del benchmark.

Abans de començar els experiments finals encara cal decidir:

- models concrets que s'avaluaran;
- famílies de models que es volen representar;
- prompt exacte;
- nombre d'exemples few-shot;
- models que participaran en fine-tuning, si n'hi ha;
- hiperparàmetres específics de cada família.

Aquestes decisions es documentaran durant la fase de selecció de models i es prendran utilitzant exclusivament train i validation.

Una vegada tancades, no es modificaran a partir dels resultats del test.