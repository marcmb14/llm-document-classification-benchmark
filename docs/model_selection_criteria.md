# Criteris de selecció de models

## 1. Objectiu

Aquest document defineix els criteris que s'utilitzaran per seleccionar els models que formaran part del benchmark de classificació de documents empresarials.

L'objectiu és construir un conjunt de models prou divers per representar diferents enfocaments actuals de classificació textual, però alhora prou reduït perquè els experiments siguin viables dins l'abast del TFG.

La selecció dels models no es farà únicament en funció de la seva popularitat o del rendiment reportat en benchmarks generals. Es prioritzarà que el conjunt final permeti comparar famílies de models amb característiques diferents sota el mateix protocol experimental.

---

## 2. Principi general de selecció

El conjunt final de models hauria de permetre respondre preguntes com:

- fins a quin punt un model clàssic continua sent competitiu;
- com es comporten models especialitzats en representació de text;
- quin rendiment ofereixen els LLM en zero-shot;
- com canvia el rendiment en few-shot;
- quin cost computacional té cada aproximació;
- si models més grans ofereixen una millora proporcional al seu cost.

Per tant, no es pretén seleccionar molts models similars entre si, sinó obtenir varietat experimental.

---

## 3. Famílies de models candidates

Es consideren les següents famílies.

### 3.1. Baseline clàssic

Com a mínim s'inclourà:

`TF-IDF + Logistic Regression`

Aquest baseline representa una aproximació tradicional de classificació textual.

La seva inclusió és necessària perquè permet comparar els models moderns amb una solució senzilla, interpretable i de baix cost computacional.

---

### 3.2. Models encoder per classificació

Es consideraran models basats en arquitectures encoder, especialment variants de BERT o similars.

Exemples de famílies:

- BERT
- RoBERTa
- DistilBERT
- DeBERTa
- MiniLM

Aquests models són especialment adequats per a tasques de classificació textual quan es disposa d'un conjunt d'entrenament etiquetat.

Poden ser utilitzats mitjançant:

- fine-tuning complet;
- classificació amb embeddings;
- classificació zero-shot si existeix una versió entrenada en NLI.

La seva inclusió dependrà de la viabilitat computacional.

---

### 3.3. Models zero-shot basats en NLI

Es consideraran models entrenats en Natural Language Inference que permetin formular la classificació com una tasca zero-shot.

Aquest tipus de model pot classificar textos sense entrenament específic sobre el dataset.

La seva inclusió permet comparar una aproximació zero-shot especialitzada amb LLM generatius.

Exemples de famílies:

- BART-MNLI
- DeBERTa-MNLI
- RoBERTa-MNLI

---

### 3.4. LLM generatius

Es consideraran Large Language Models capaços de seguir instruccions i retornar una etiqueta de classificació.

S'utilitzaran principalment en:

- zero-shot;
- few-shot.

Exemples de famílies candidates:

- Llama
- Mistral
- Qwen
- Gemma
- Phi

La selecció final dependrà de la mida del model, la llicència i la viabilitat d'inferència.

---

## 4. Criteris obligatoris

Un model candidat només podrà formar part del benchmark si compleix els criteris següents.

### 4.1. Disponibilitat

El model ha d'estar disponible públicament o ser accessible de manera reproduïble.

Preferentment:

- Hugging Face;
- repositori oficial;
- API documentada, només si es justifica.

---

### 4.2. Llicència

La llicència ha de permetre com a mínim l'ús acadèmic o experimental.

La llicència es documentarà per cada model seleccionat.

---

### 4.3. Compatibilitat amb la tasca

El model ha de poder utilitzar-se raonablement per classificar text.

Això pot incloure:

- classificació supervisada;
- zero-shot;
- few-shot;
- classificació mitjançant prompting.

No s'inclouran models que requereixin adaptar de manera artificial la tasca.

---

### 4.4. Reproduïbilitat

Ha de ser possible registrar:

- nom exacte del model;
- versió o revision;
- nombre aproximat de paràmetres;
- configuració d'inferència;
- prompt, quan sigui aplicable.

---

## 5. Criteris de viabilitat computacional

La selecció dels models ha de tenir en compte els recursos disponibles.

L'entorn local principal és:

- Intel Core i7-1165G7;
- 16 GB de RAM;
- sense GPU dedicada.

Per tant, no és realista executar localment qualsevol model de gran mida en precisió completa.

Es valoraran especialment:

- models petits o mitjans;
- quantització;
- CPU inference;
- execució amb serveis externs només quan sigui necessari;
- ús de recursos addicionals si estan disponibles.

---

## 6. Mida dels models

La mida és una variable important del benchmark.

Es procurarà representar diferents escales.

Una possible divisió orientativa és:

### Models petits

Aproximadament:

`< 1B paràmetres`

Avantatges:

- menor ús de memòria;
- inferència més ràpida;
- millor viabilitat local.

---

### Models mitjans

Aproximadament:

`1B – 8B paràmetres`

Representen una part important dels LLM open-source actuals i poden oferir un bon compromís entre qualitat i cost.

---

### Models grans

`> 8B paràmetres`

Només s'inclouran si existeix una manera viable d'executar-los dins dels recursos del projecte.

No és necessari incloure models molt grans si això converteix l'experiment en inviable.

---

## 7. Model base o instruct

En el cas dels LLM generatius es prioritzaran variants:

`Instruct`

o models específicament ajustats per seguir instruccions.

La tasca del benchmark requereix que el model interpreti una descripció de classes i retorni una etiqueta concreta.

Els models base, sense instruction tuning, poden requerir prompting molt més complex i produir sortides menys consistents.

Per tant, només s'inclouran models base si existeix una raó experimental concreta per comparar-los.

---

## 8. Context window

Els documents finals tenen entre 80 i 200 paraules.

Per tant, la longitud de context no és un factor limitant per a la majoria de models actuals.

Tot model seleccionat haurà de poder processar còmodament:

- prompt;
- definició de les classes;
- document;
- exemples few-shot, quan sigui aplicable.

No es prioritzaran models amb context extremadament llarg, ja que aquesta característica no aporta un avantatge directe per al dataset actual.

---

## 9. Idioma

El benchmark actual està format per textos en anglès.

Per tant:

- no és obligatori que el model sigui multilingüe;
- és suficient que tingui un bon comportament en anglès.

Els models multilingües només es seleccionaran si aporten interès experimental addicional.

---

## 10. Antiguitat del model

Es prioritzaran models relativament actuals.

La selecció final intentarà representar l'estat actual de l'ecosistema de models open-source en el moment de realitzar el TFG.

No obstant això, es podrà incloure algun model més antic si:

- és una referència important;
- representa una arquitectura diferent;
- permet establir una comparació històrica o metodològica útil.

---

## 11. Diversitat entre models

S'evitarà seleccionar molts models gairebé idèntics.

Per exemple, comparar cinc variants molt semblants de la mateixa família aportaria menys informació que comparar models amb diferents arquitectures o escales.

Es prioritzarà diversitat en:

- arquitectura;
- mida;
- família;
- estratègia de classificació;
- requeriments computacionals.

---

## 12. Nombre total de models

El nombre final de models ha de ser suficient per permetre una comparació interessant però compatible amb el temps disponible.

Com a orientació inicial, es considera raonable treballar amb:

`5–8 configuracions principals`

sense comptar totes les variants zero-shot/few-shot com a models diferents.

Un possible conjunt podria incloure:

- 1 baseline clàssic;
- 1 model zero-shot NLI;
- 3–5 LLM generatius de diferents famílies o mides;
- 1 model fine-tuned, si és viable.

El nombre definitiu es determinarà després d'analitzar els candidats.

---

## 13. Criteris per descartar models

Un model podrà ser descartat si:

- la seva llicència no permet l'ús previst;
- no es pot executar amb els recursos disponibles;
- requereix una infraestructura excessiva;
- és redundant amb un altre model ja seleccionat;
- no és adequat per a classificació textual;
- presenta problemes de compatibilitat tècnica;
- el seu format o tokenizer dificulta de manera injustificada la comparació;
- no existeix documentació suficient per reproduir-ne l'ús.

---

## 14. Criteris de comparació entre candidats

Abans de seleccionar els models finals es registrarà per cada candidat:

- nom;
- família;
- arquitectura;
- data aproximada de publicació;
- nombre de paràmetres;
- context window;
- llicència;
- model base o instruct;
- mida aproximada en disc;
- requisits de RAM/VRAM;
- possibilitat d'execució local;
- suport de quantització;
- adequació per zero-shot;
- adequació per few-shot;
- possibilitat de fine-tuning;
- avantatges;
- limitacions.

Aquesta informació permetrà justificar la selecció final.

---

## 15. Criteri de selecció final

La selecció no es farà únicament en funció del model que tingui millor reputació o millor rendiment reportat.

Es buscarà un conjunt que maximitzi:

- diversitat metodològica;
- representativitat de l'ecosistema actual;
- viabilitat computacional;
- reproductibilitat;
- utilitat de la comparació.

La pregunta principal no serà:

"Quins són els millors models disponibles?"

sinó:

"Quins models formen un conjunt experimental que permet comparar de manera informativa diferents aproximacions a la classificació documental?"

---

## 16. Informació que no s'utilitzarà per seleccionar models

No es faran servir els resultats sobre el test congelat per decidir quins models entren al benchmark.

Tampoc es provaran molts models sobre el test per després conservar només els que obtenen millor rendiment.

La selecció es farà abans de l'avaluació final.

Si és necessari executar proves preliminars, s'utilitzaran train i validation.

---

## 17. Decisions pendents

Després de definir aquests criteris, el següent pas serà construir una llista de models candidats i comparar-los segons:

- família;
- mida;
- llicència;
- requisits;
- estratègies disponibles;
- viabilitat.

A partir d'aquesta comparació es seleccionarà el conjunt definitiu de models del benchmark.