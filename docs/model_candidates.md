# Models candidats del benchmark

## 1. Objectiu

Aquest document registra els models considerats per formar part del benchmark de classificació de documents empresarials i documenta el procés utilitzat per arribar a la selecció definitiva.

Els criteris generals de selecció es defineixen separadament a `model_selection_criteria.md`. En aquest document s'apliquen aquests criteris a models concrets i es documenten:

- els models candidats estudiats;
- la seva funció dins del benchmark;
- els avantatges i limitacions de cada candidat;
- la configuració utilitzada durant les proves de viabilitat;
- els resultats de les proves tècniques preliminars;
- la selecció final de models.

La selecció es realitza abans de l'avaluació sobre el conjunt de test congelat.

L'objectiu no és incloure el màxim nombre possible de models, sinó construir un conjunt experimental reduït però representatiu que permeti comparar diferents paradigmes de classificació textual.

---

## 2. Estratègia general de selecció

Es busca representar tres aproximacions diferents a la classificació de documents.

### 2.1. Classificació supervisada tradicional

Es manté un baseline clàssic:

`TF-IDF + Logistic Regression`

Aquest sistema necessita exemples etiquetats d'entrenament i representa una aproximació tradicional, de baix cost computacional i fàcilment reproduïble.

### 2.2. Classificació zero-shot basada en NLI

S'incorpora:

`facebook/bart-large-mnli`

Aquest model permet formular la classificació com un problema de Natural Language Inference i realitzar prediccions sense entrenament específic sobre el dataset del TFG.

### 2.3. LLM generatius instruction-tuned

Es seleccionen diversos LLM capaços de seguir instruccions i retornar directament una etiqueta.

Els principals candidats es concentren aproximadament en l'escala de 3–4B paràmetres.

Aquesta decisió busca reduir l'efecte de la mida com a variable de confusió. Comparar, per exemple, un model de 500M amb un model de 30B faria difícil determinar si una diferència de rendiment prové de la família del model o simplement de la seva escala.

A més, models de 3–4B són més compatibles amb la restricció d'execució local del projecte.

Els quatre LLM seleccionats són:

- `Qwen/Qwen3-4B-Instruct-2507`
- `microsoft/Phi-4-mini-instruct`
- `google/gemma-3-4b-it`
- `mistralai/Ministral-3-3B-Instruct-2512`

---

## 3. Resum dels candidats principals

| Sistema | Família | Tipus | Escala aproximada | Règim principal |
|---|---|---|---:|---|
| TF-IDF + Logistic Regression | Model clàssic | Supervisat | — | Supervisat |
| facebook/bart-large-mnli | BART / NLI | Encoder-decoder | < 1B | Zero-shot |
| Qwen/Qwen3-4B-Instruct-2507 | Qwen3 | LLM generatiu | 4.0B | Zero-shot / few-shot |
| microsoft/Phi-4-mini-instruct | Phi-4 | LLM generatiu | 3.8B | Zero-shot / few-shot |
| google/gemma-3-4b-it | Gemma 3 | LLM generatiu multimodal | 4B | Zero-shot / few-shot |
| mistralai/Ministral-3-3B-Instruct-2512 | Ministral 3 | LLM generatiu multimodal | classe 3B | Zero-shot / few-shot |

Aquesta composició permet comparar no només models concrets, sinó també paradigmes de classificació diferents.

---

# 4. TF-IDF + Logistic Regression

## 4.1. Tipus

Baseline supervisat tradicional.

## 4.2. Funcionament

El text es representa mitjançant TF-IDF i posteriorment es classifica amb una regressió logística.

El model necessita exemples etiquetats i, per tant, utilitzarà el conjunt de train del dataset v0.3.

## 4.3. Justificació

La inclusió d'un baseline clàssic és important perquè els LLM no s'han de comparar únicament entre ells.

Una pregunta rellevant del TFG és si la complexitat i el cost computacional d'un model de llenguatge modern aporten un benefici real respecte d'una tècnica molt més senzilla.

Durant la construcció del dataset ja s'han realitzat experiments amb TF-IDF + Logistic Regression.

Sobre v0.3 es va obtenir:

`Macro-F1 = 0.9800`

mitjançant validació creuada estratificada de cinc folds.

Aquest resultat va servir com a experiment diagnòstic per validar el dataset.

No es considerarà, però, el resultat oficial del benchmark final perquè es va obtenir abans de congelar els splits definitius.

El baseline final s'haurà de tornar a executar utilitzant:

- train per entrenar;
- validation quan sigui necessari;
- test per a l'avaluació final.

## 4.4. Avantatges

- cost computacional molt baix;
- execució ràpida en CPU;
- implementació senzilla;
- elevada reproduïbilitat;
- proporciona una referència forta per interpretar els LLM.

## 4.5. Limitacions

- necessita dades etiquetades;
- es basa principalment en informació lèxica;
- no proporciona capacitat zero-shot;
- la representació TF-IDF no captura el context de la mateixa manera que els models Transformer.

## 4.6. Estat

**SELECCIONAT.**

---

# 5. facebook/bart-large-mnli

## 5.1. Família

BART.

## 5.2. Tipus

Model encoder-decoder ajustat sobre Natural Language Inference.

El checkpoint està entrenat sobre MultiNLI i pot utilitzar-se mitjançant la pipeline:

`zero-shot-classification`

de Hugging Face Transformers.

## 5.3. Llicència

MIT.

## 5.4. Règim experimental

Principalment:

`zero-shot`

No necessita entrenament específic sobre el dataset v0.3.

## 5.5. Justificació

BART-large-MNLI representa una aproximació especialment interessant perquè és anterior als LLM instruction-tuned actuals però està específicament adaptat per resoldre classificació zero-shot mitjançant NLI.

La seva inclusió permet respondre una pregunta important:

> És necessari utilitzar un LLM generatiu de diversos milers de milions de paràmetres per obtenir una bona classificació zero-shot?

Per tant, actuarà com a baseline zero-shot especialitzat.

## 5.6. Funcionament conceptual

Per cada categoria es formula una hipòtesi.

Per exemple:

`This document is a customer complaint.`

El model estima fins a quin punt el document implica cadascuna de les hipòtesis candidates.

La categoria amb major puntuació d'entailment es considera la predicció.

## 5.7. Avantatges

- dissenyat per NLI;
- zero-shot sense entrenament;
- execució possible en CPU;
- menor complexitat que els LLM generatius seleccionats;
- pipeline oficial disponible a Transformers;
- permet comparar NLI zero-shot amb prompting generatiu.

## 5.8. Limitacions

El comportament del model depèn de la formulació de:

- les candidate labels;
- el hypothesis template.

Per aquest motiu, aquesta formulació es considerarà una part de la configuració experimental i només es podrà ajustar mitjançant validation.

No s'ajustarà utilitzant el test.

## 5.9. Estat

**SELECCIONAT.**

---

# 6. Qwen/Qwen3-4B-Instruct-2507

## 6.1. Família

Qwen3.

## 6.2. Tipus

Causal Language Model instruction-tuned.

## 6.3. Mida

4.0B paràmetres aproximadament.

## 6.4. Context

262.144 tokens de context natiu.

Aquest valor és molt superior al necessari en el benchmark, ja que els documents de v0.3 tenen entre 80 i 200 paraules.

Per tant, la longitud de context no constitueix un avantatge important per aquesta tasca.

## 6.5. Llicència

Apache 2.0.

## 6.6. Règims experimentals previstos

- zero-shot;
- few-shot.

## 6.7. Justificació

Qwen representa una de les famílies open-weight actuals més rellevants i ofereix un model instruction-tuned de mida suficientment reduïda per estudiar-ne l'execució local.

La versió `Instruct-2507` està preparada per seguir instruccions i, per tant, encaixa directament amb la formulació del benchmark:

`document -> instrucció -> una etiqueta`

## 6.8. Avantatges

- model actual;
- instruction-tuned;
- escala de 4B;
- llicència permissiva;
- adequat per zero-shot i few-shot;
- quantitzacions disponibles;
- executable localment amb quantització.

## 6.9. Limitacions

Els pesos originals en precisió completa són poc adequats per al portàtil utilitzat.

Per aquest motiu, la prova de viabilitat s'ha realitzat mitjançant GGUF i quantització `Q4_K_M`.

La quantització pot produir una certa pèrdua respecte dels pesos originals, fet que s'haurà de documentar en la metodologia del benchmark.

## 6.10. Estat

**SELECCIONAT.**

---

# 7. microsoft/Phi-4-mini-instruct

## 7.1. Família

Microsoft Phi-4.

## 7.2. Tipus

Dense decoder-only Transformer instruction-tuned.

## 7.3. Mida

3.8B paràmetres.

## 7.4. Context

128K tokens.

## 7.5. Llicència

MIT.

## 7.6. Règims experimentals previstos

- zero-shot;
- few-shot.

## 7.7. Justificació

Phi-4-mini és especialment interessant per aquest projecte perquè està dissenyat per proporcionar capacitats competitives amb una mida relativament reduïda.

La mida de 3.8B és molt semblant a la de Qwen3-4B i Gemma 3 4B.

Aquesta proximitat facilita una comparació entre famílies sense introduir diferències extremes d'escala.

## 7.8. Avantatges

- model compacte;
- instruction-tuned;
- llicència MIT;
- adequat per prompting;
- executable de forma quantitzada;
- bona viabilitat potencial en entorns amb recursos limitats.

## 7.9. Limitacions

Durant la càrrega mitjançant `llama.cpp` es va observar l'avís:

`Phi SWA is currently disabled - results might be suboptimal for some models`

Aquest avís no va impedir l'execució ni la generació correcta de prediccions.

Tot i així, abans de l'experiment final s'haurà de comprovar si aquesta característica de `llama.cpp` pot afectar el model o si cal documentar-la com una limitació de la configuració.

## 7.10. Estat

**SELECCIONAT.**

---

# 8. google/gemma-3-4b-it

## 8.1. Família

Gemma 3.

## 8.2. Tipus

Model instruction-tuned multimodal.

Pot rebre text i imatges i generar text.

En aquest benchmark només s'utilitzarà la capacitat textual.

## 8.3. Mida

4B paràmetres aproximadament.

## 8.4. Context

128K tokens per a la variant 4B.

## 8.5. Llicència

Gemma Terms of Use.

A Hugging Face l'accés als pesos oficials requereix acceptar les condicions d'ús de Google.

## 8.6. Règims experimentals previstos

- zero-shot;
- few-shot.

## 8.7. Justificació

Gemma permet incorporar una família desenvolupada per Google DeepMind dins del mateix rang aproximat de mida que Qwen i Phi.

Això aporta diversitat d'arquitectura i entrenament mantenint una escala comparable.

## 8.8. Avantatges

- família actual;
- instruction-tuned;
- escala similar als altres candidats;
- preparada per seguir instruccions;
- quantitzacions compatibles amb inferència local.

## 8.9. Limitacions

És un model multimodal encara que el benchmark sigui exclusivament textual.

Durant la prova amb `llama.cpp` es va carregar també el projector multimodal (`mmproj`).

Aquesta característica no impedeix la classificació textual, però s'haurà de considerar quan es comparin:

- temps de càrrega;
- consum de memòria;
- mida total carregada.

No seria correcte atribuir directament una diferència de recursos al component lingüístic si part del consum prové del mòdul visual.

## 8.10. Estat

**SELECCIONAT.**

---

# 9. mistralai/Ministral-3-3B-Instruct-2512

## 9.1. Família

Ministral 3.

## 9.2. Tipus

Model instruction-tuned multimodal.

Per al TFG s'utilitzarà exclusivament entrada textual.

## 9.3. Escala

Variant de classe 3B.

## 9.4. Context

El checkpoint disposa d'una longitud màxima configurada de fins a 262.144 tokens.

Aquesta capacitat excedeix àmpliament les necessitats del benchmark.

## 9.5. Llicència

Apache 2.0.

## 9.6. Règims experimentals previstos

- zero-shot;
- few-shot.

## 9.7. Justificació

Ministral és especialment interessant perquè aporta una quarta família dins d'una escala similar als altres LLM seleccionats.

A més, la seva orientació cap a models compactes encaixa amb l'interès del TFG per estudiar la viabilitat en entorns amb recursos limitats.

## 9.8. Avantatges

- model recent;
- instruction-tuned;
- escala compacta;
- Apache 2.0;
- adequat per inferència local quantitzada;
- permet comparar qualitat i eficiència amb models d'escala similar.

## 9.9. Limitacions

Igual que Gemma, el checkpoint utilitzat és multimodal.

Durant la càrrega de la versió GGUF es va carregar també un fitxer `mmproj`.

Aquest fet s'haurà de tenir en compte especialment en la mesura formal de recursos.

## 9.10. Estat

**SELECCIONAT.**

---

# 10. Altres models considerats

Durant la fase de selecció es van considerar altres alternatives.

## 10.1. Meta Llama 3.2 3B Instruct

Llama 3.2 3B es va considerar com una possible alternativa perquè representa una família molt coneguda i disposa d'una mida adequada per al projecte.

Finalment no s'ha incorporat al conjunt principal.

La raó no és un problema de qualitat, sinó que el benchmark ja conté quatre LLM generatius d'una escala molt similar.

Afegir un cinquè model augmentaria el nombre d'experiments zero-shot i few-shot sense introduir un nou paradigma experimental.

Es manté conceptualment com a model de reserva en cas que aparegui un problema greu amb algun dels candidats seleccionats.

## 10.2. Gemma 3 1B

També es va considerar Gemma 3 1B com a possible experiment de mida.

Comparar:

`Gemma 3 1B`

amb:

`Gemma 3 4B`

permetria estudiar l'efecte de l'escala dins d'una mateixa família.

Finalment no s'incorpora al benchmark principal perquè l'objectiu actual és comparar famílies diferents sota una escala relativament homogènia, no realitzar un estudi específic de scaling.

Podria utilitzar-se com a experiment addicional si el temps disponible al final del TFG ho permet.

---

# 11. Prova de viabilitat tècnica

Abans de tancar la selecció definitiva es va realitzar una prova de viabilitat dels cinc models de llenguatge candidats.

L'objectiu d'aquesta prova no era estimar el rendiment predictiu.

Es volia comprovar:

- que els models es podien carregar;
- que la inferència era possible amb els recursos disponibles;
- que no es produïen errors de memòria;
- que els LLM respectaven el format de classificació;
- que el temps d'inferència era assumible;
- que totes les fonts del dataset podien ser processades.

Cap resultat d'aquesta prova es considera una mètrica oficial del benchmark.

---

## 12. Entorn de la prova de viabilitat

La prova es va executar en el mateix ordinador utilitzat principalment durant el desenvolupament:

- sistema operatiu: Windows;
- CPU: Intel Core i7-1165G7;
- RAM: 16 GB;
- GPU dedicada: no disponible;
- Python: 3.11.9.

Per als quatre LLM generatius es va utilitzar:

`llama.cpp`

Versió observada:

`0.4.0-dev`

Build:

`10831`

Commit:

`8fe90e1fb`

Compilació:

`Clang 20.1.8 for Windows x86_64`

La configuració comuna va ser:

- quantització `Q4_K_M`;
- `-ngl 0`;
- inferència exclusivament en CPU;
- context configurat a 2048 tokens;
- 4 threads detectats per `llama.cpp`;
- servidor local sobre `127.0.0.1:8080`.

S'ha utilitzat deliberadament la mateixa quantització i configuració general per als quatre LLM amb l'objectiu de fer la prova de viabilitat el més comparable possible.

---

# 13. Checkpoints GGUF utilitzats a la prova

Els pesos originals dels models no es van carregar directament en precisió completa.

Per la prova local s'han utilitzat quantitzacions GGUF de comunitat compatibles amb `llama.cpp`.

## Qwen

Model original:

`Qwen/Qwen3-4B-Instruct-2507`

Artefacte GGUF utilitzat:

`bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF:Q4_K_M`

## Phi

Model original:

`microsoft/Phi-4-mini-instruct`

Artefacte GGUF utilitzat:

`bartowski/microsoft_Phi-4-mini-instruct-GGUF:Q4_K_M`

## Gemma

Model original:

`google/gemma-3-4b-it`

Artefacte GGUF utilitzat:

`bartowski/google_gemma-3-4b-it-GGUF:Q4_K_M`

## Ministral

Model original:

`mistralai/Ministral-3-3B-Instruct-2512`

Artefacte GGUF utilitzat:

`bartowski/mistralai_Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M`

És important distingir entre el model original i la quantització utilitzada per a inferència.

La configuració final del benchmark haurà de registrar ambdues informacions perquè la quantització pot afectar tant el consum de recursos com, potencialment, el rendiment predictiu.

---

# 14. Mostra utilitzada per a la prova

La prova es va executar exclusivament sobre el conjunt:

`validation`

No es va utilitzar cap document del test congelat.

Es van seleccionar:

`10 documents`

corresponents a:

`1 document per source_dataset`

Com que v0.3 conté deu fonts, això permetia comprovar el pipeline amb totes les procedències del dataset.

Les fonts cobertes van ser:

1. `Shopify/product-catalogue`
2. `Yelp/yelp_review_full`
3. `chenghao/tos_pp_dataset`
4. `joelniklaus/online_terms_of_service`
5. `lang-uk/recruitment-dataset-job-descriptions-english`
6. `WillisBack/dataset-financial-user-claim`
7. `danidanou/Reuters_Financial_News`
8. `tasksource/esci`
9. `jacob-hugging-face/job-descriptions`
10. `KrossKinetic/SP500-Financial-News-Articles-Time-Series`

La selecció es va realitzar prenent la primera mostra disponible de cada `source_dataset` dins del fitxer de validation.

La prova no es va dissenyar per calcular accuracy.

La mida de 10 documents és massa petita per extreure conclusions fiables sobre qualitat predictiva.

---

# 15. Prompt utilitzat amb els LLM generatius

Els quatre LLM van rebre exactament la mateixa definició de la tasca.

El system prompt utilitzat va ser conceptualment:

```text
You are a document classification system.

Classify each business document into exactly one of these categories:

- complaint: a customer complaint or grievance about a product, service,
  company, or financial issue.
- job_posting: a job advertisement or description of an employment position.
- news: a journalistic news article about companies, markets, economics,
  or business events.
- policy_or_terms: terms of service, privacy policy, legal conditions,
  or similar policy text.
- product_description: a commercial description of a product and its
  characteristics.

Return only the class label.

Valid labels:
complaint
job_posting
news
policy_or_terms
product_description
```

El document es proporcionava posteriorment com a missatge d'usuari.

La configuració utilitzada era:

```text
temperature = 0
seed = 42
max_tokens = 20
```

La resposta es normalitzava:

- convertint-la a minúscules;
- eliminant espais;
- eliminant un punt final trivial.

Només es consideraven vàlides les cinc etiquetes definides.

Aquesta configuració va permetre comprovar si els models podien seguir una instrucció de classificació restringida.

El prompt utilitzat en aquesta prova encara no constitueix necessàriament el prompt final del benchmark.

La configuració definitiva es podrà estudiar sobre validation abans de congelar-la.

---

# 16. Configuració utilitzada amb BART-large-MNLI

BART-large-MNLI es va executar directament mitjançant Hugging Face Transformers sobre CPU.

Model:

`facebook/bart-large-mnli`

Pipeline:

`zero-shot-classification`

Durant la prova es van utilitzar les següents candidate labels:

| Classe final | Candidate label NLI |
|---|---|
| complaint | `customer complaint` |
| job_posting | `job posting` |
| news | `business news article` |
| policy_or_terms | `policy or terms of service` |
| product_description | `product description` |

El hypothesis template utilitzat va ser:

```text
This document is a {}.
```

Es va utilitzar:

`multi_label = False`

de manera que el model havia d'escollir una única categoria.

Aquesta formulació és provisional.

La definició de les candidate labels i del hypothesis template es podrà ajustar mitjançant validation abans de l'avaluació final.

---

# 17. Resultats de viabilitat dels LLM generatius

Els resultats obtinguts van ser:

| Model | Sortides vàlides | Encerts diagnòstics | Temps mitjà/document | Mediana | Mínim | Màxim | Estimació 300 docs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | 10/10 | 10/10 | 5.95 s | 4.43 s | 2.63 s | 15.88 s | 29.8 min |
| Phi-4-mini-instruct | 10/10 | 10/10 | 3.71 s | 2.91 s | 2.53 s | 8.20 s | 18.6 min |
| Gemma 3 4B IT | 10/10 | 9/10 | 5.79 s | 5.66 s | 4.89 s | 6.88 s | 29.0 min |
| Ministral 3 3B Instruct | 10/10 | 10/10 | 3.32 s | 3.10 s | 2.70 s | 5.67 s | 16.6 min |

Tots els models:

- van carregar correctament;
- van poder executar-se en CPU;
- van processar les deu fonts;
- van generar sempre una etiqueta vàlida.

Per tant, tots quatre es consideren tècnicament viables.

---

# 18. Resultat de viabilitat de BART-large-MNLI

BART-large-MNLI també va poder executar-se correctament sobre CPU.

Resultats:

| Mètrica | Valor |
|---|---:|
| Documents | 10 |
| Correctes diagnòstics | 6/10 |
| Accuracy diagnòstica | 0.6000 |
| Temps mitjà/document | 5.81 s |
| Mediana | 5.78 s |
| Mínim | 4.61 s |
| Màxim | 7.76 s |
| Estimació 300 documents | 29.0 min |

Durant la primera execució es va registrar:

`Model load time = 172.35 s`

Aquest valor no s'ha d'utilitzar per comparar el temps de càrrega amb la resta de models, ja que la primera execució va incloure la descàrrega inicial dels pesos de Hugging Face.

En execucions posteriors el model ja queda emmagatzemat a la cache local.

---

# 19. Prediccions observades a la prova

La prova de 10 documents va produir:

## Qwen3-4B

`10/10` classificacions correctes.

## Phi-4-mini

`10/10` classificacions correctes.

## Gemma 3 4B

`9/10` classificacions correctes.

L'error observat va ser:

```text
Font:
lang-uk/recruitment-dataset-job-descriptions-english

Etiqueta real:
job_posting

Predicció:
product_description
```

## Ministral 3 3B

`10/10` classificacions correctes.

## BART-large-MNLI

`6/10` classificacions correctes.

Es van observar errors, entre altres, en:

- policy_or_terms;
- job_posting;
- news.

Aquestes diferències no s'utilitzen per decidir si un model entra o no al benchmark.

---

# 20. Interpretació correcta de la prova

Els encerts de la prova de viabilitat no es poden interpretar com una estimació del rendiment dels models.

En particular:

`10/10`

no implica:

`Accuracy = 100%`

en el benchmark.

La mostra:

- només conté 10 documents;
- no és una mostra estadísticament suficient;
- s'ha seleccionat amb un objectiu tècnic;
- conté exactament una mostra de cada font.

La prova respon únicament a la pregunta:

> És tècnicament possible executar aquest model dins de l'entorn experimental del TFG?

Per als cinc models la resposta és afirmativa.

Per evitar biaix de selecció, no s'ha descartat BART pel seu 6/10 ni Gemma pel seu 9/10.

Descartar models a partir d'aquest resultat preliminar hauria implicat seleccionar els participants en funció del seu comportament sobre dades ja observades.

---

# 21. Comparació preliminar d'eficiència

Encara que la mostra és petita, els temps permeten obtenir una primera estimació de viabilitat.

Ordre observat segons el temps mitjà:

1. Ministral 3 3B — 3.32 s/document
2. Phi-4-mini — 3.71 s/document
3. Gemma 3 4B — 5.79 s/document
4. BART-large-MNLI — 5.81 s/document
5. Qwen3-4B — 5.95 s/document

En aquesta prova, Ministral i Phi han estat notablement més ràpids.

Aquesta observació és interessant per al TFG perquè una de les dimensions del benchmark és precisament el compromís entre:

`qualitat predictiva ↔ cost computacional`

No obstant això, aquestes velocitats encara no es consideren resultats definitius.

La comparació formal haurà d'utilitzar:

- un nombre més gran de documents;
- la mateixa metodologia temporal;
- una configuració congelada;
- separació del temps de càrrega i del temps d'inferència;
- preferentment mesures de memòria;
- el mateix estat de warm-up quan sigui possible.

---

# 22. Observacions tècniques detectades

## 22.1. Windows i symlinks

Durant les descàrregues amb Hugging Face i `llama.cpp` es van observar avisos relacionats amb la impossibilitat de crear symlinks a Windows.

Aquests avisos no van impedir la descàrrega ni l'execució.

El sistema va utilitzar un mode degradat de cache que pot consumir més espai en disc.

No s'ha observat cap efecte sobre les prediccions.

## 22.2. Phi-4-mini i SWA

`llama.cpp` va mostrar:

```text
Phi SWA is currently disabled - results might be suboptimal for some models
```

Aquesta observació s'haurà de revisar abans de congelar la configuració final de Phi.

## 22.3. Gemma i Ministral multimodals

Gemma 3 4B i Ministral 3 3B van carregar també un projector multimodal.

Com que el benchmark és exclusivament textual, abans de comparar formalment memòria o temps de càrrega s'haurà d'estudiar si aquest component:

- és necessari;
- pot evitar-se;
- o simplement s'ha de documentar com a part de la configuració utilitzada.

## 22.4. Quantització

Els quatre LLM s'han provat mitjançant:

`Q4_K_M`

Aquest nivell proporciona una reducció important del consum de memòria i fa possible executar models de 3–4B al portàtil disponible.

Tanmateix, la quantització és una diferència respecte dels pesos originals i s'haurà d'incloure explícitament a la metodologia.

---

# 23. Decisió final de selecció

Després d'aplicar els criteris definits a `model_selection_criteria.md` i completar les proves de viabilitat, es decideix seleccionar els següents sistemes:

## Baseline supervisat

1. `TF-IDF + Logistic Regression`

## Baseline zero-shot especialitzat

2. `facebook/bart-large-mnli`

## LLM generatius

3. `Qwen/Qwen3-4B-Instruct-2507`
4. `microsoft/Phi-4-mini-instruct`
5. `google/gemma-3-4b-it`
6. `mistralai/Ministral-3-3B-Instruct-2512`

Aquesta selecció queda tancada abans de l'avaluació sobre el conjunt de test.

---

# 24. Paper de cada sistema dins del benchmark

La comparació final queda conceptualment estructurada de la següent manera:

```text
SUPERVISED CLASSIFICATION

TF-IDF + Logistic Regression
        |
        └── train -> test


ZERO-SHOT NLI

BART-large-MNLI
        |
        └── document + candidate labels -> prediction


GENERATIVE ZERO-SHOT / FEW-SHOT

Qwen3-4B
Phi-4-mini
Gemma 3 4B
Ministral 3 3B
        |
        ├── zero-shot
        └── few-shot
```

Aquesta estructura permet comparar tres paradigmes diferents sota el mateix problema documental.

---

# 25. Experiments previstos per model

| Model | Supervisat | Zero-shot | Few-shot |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | Sí | No | No |
| BART-large-MNLI | No | Sí | No |
| Qwen3-4B-Instruct-2507 | No | Sí | Sí |
| Phi-4-mini-instruct | No | Sí | Sí |
| Gemma 3 4B IT | No | Sí | Sí |
| Ministral 3 3B Instruct | No | Sí | Sí |

El fine-tuning de models Transformer o LLM es manté com una possible extensió, però no forma part encara del conjunt obligatori d'experiments.

La seva inclusió dependrà dels recursos i del temps disponible.

---

# 26. Decisions que encara s'han de congelar

La selecció de models queda tancada, però encara hi ha configuracions experimentals que s'han de definir abans d'utilitzar el test.

Aquestes decisions inclouen:

- prompt zero-shot definitiu dels LLM;
- formulació definitiva de les candidate labels de BART;
- hypothesis template definitiu de BART;
- nombre de shots dels experiments few-shot;
- selecció exacta dels exemples few-shot;
- configuració definitiva de `llama.cpp`;
- tractament de components multimodals de Gemma i Ministral;
- revisió de l'avís SWA de Phi;
- metodologia definitiva per mesurar temps i memòria.

Aquestes decisions s'hauran de prendre utilitzant exclusivament:

`train + validation`

El conjunt de test continuarà sense utilitzar-se fins que les configuracions quedin congelades.

---

# 27. Fitxers generats durant les proves

Les proves de viabilitat han generat:

```text
results/predictions/qwen3_4b_viability_10_samples.csv

results/predictions/phi4_mini_viability_10_samples.csv

results/predictions/gemma3_4b_viability_10_samples.csv

results/predictions/ministral3_3b_viability_10_samples.csv

results/predictions/bart_large_mnli_viability_10_samples.csv
```

Aquests resultats es conservaran com a evidència de la prova tècnica.

No es barrejaran amb els CSV dels experiments finals.

---

# 28. Estat de la fase de selecció

La fase de selecció de models es considera finalitzada.

S'han completat:

- definició dels criteris de selecció;
- exploració de famílies candidates;
- selecció d'una shortlist;
- instal·lació del backend d'inferència local;
- comprovació de càrrega dels LLM;
- comprovació d'inferència en CPU;
- prova amb les deu fonts del dataset;
- comprovació de BART-large-MNLI;
- selecció definitiva dels sis sistemes.

El següent pas del projecte és implementar els experiments finals començant pel baseline supervisat sobre els splits congelats i, posteriorment, definir i validar les configuracions zero-shot i few-shot abans d'avaluar-les sobre el test.