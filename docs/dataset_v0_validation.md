# Validació del dataset compost v0.1

## 1. Fitxers generats

S’ha generat una primera versió del dataset compost:

| Fitxer | Descripció |
|---|---|
| `data/processed/composite_business_docs_v0.csv` | Dataset principal |
| `data/processed/composite_business_docs_v0_summary.csv` | Resum estadístic per classe |

## 2. Composició general

El dataset conté 2000 documents distribuïts en 5 classes balancejades:

| Classe | Mostres |
|---|---:|
| `complaint` | 400 |
| `job_posting` | 400 |
| `news` | 400 |
| `policy_or_terms` | 400 |
| `product_description` | 400 |

## 3. Columnes del dataset

| Columna | Descripció |
|---|---|
| `text` | Text final net del document |
| `label` | Etiqueta numèrica |
| `label_text` | Classe documental |
| `source_dataset` | Dataset d’origen |
| `source_split` | Split original |
| `original_label` | Etiqueta original o metadada equivalent |
| `text_length_words` | Longitud del text en paraules |

## 4. Duplicats

No s’han detectat duplicats:

| Tipus de duplicat | Nombre |
|---|---:|
| Textos exactament duplicats | 0 |
| Textos duplicats després de normalització | 0 |

## 5. Longitud dels textos per classe

| Classe | Min | Q25 | Mediana | Q75 | Q90 | Max |
|---|---:|---:|---:|---:|---:|---:|
| `complaint` | 30 | 83.75 | 143 | 259.5 | 418 | 500 |
| `job_posting` | 37 | 287 | 441.5 | 500 | 500 | 500 |
| `news` | 39 | 270 | 420 | 500 | 500 | 500 |
| `policy_or_terms` | 8 | 20 | 30 | 43 | 65.1 | 263 |
| `product_description` | 52 | 114.75 | 124 | 132 | 139 | 167 |

## 6. Observacions de qualitat

### 6.1. Punts positius

- El dataset està perfectament balancejat.
- No hi ha duplicats detectats.
- Les cinc classes són conceptualment diferents.
- Les mostres revisades manualment semblen coherents amb la seva classe.
- El dataset és petit i viable per executar experiments en un portàtil personal.

### 6.2. Limitacions detectades

- La classe `policy_or_terms` és molt més curta que la resta.
- Les classes `news` i `job_posting` tenen molts textos truncats a 500 paraules.
- La classe `product_description` té una estructura textual força repetitiva.
- La classe `complaint` conté placeholders d’anonimització com `XXXX`.
- La columna `original_label` queda buida per a `news`, perquè aquest dataset no tenia etiqueta original.

## 7. Risc metodològic principal

El risc principal és que alguns models aprenguin diferències de longitud o d’estil de font en lloc de diferències documentals reals.

Aquest risc s’haurà de documentar a la memòria del TFG i tenir en compte en l’anàlisi de resultats.

## 8. Decisió provisional

La versió `v0.1` es considera vàlida per començar experiments inicials, especialment el baseline clàssic.

Abans de considerar-la versió definitiva, es podrien fer ajustos menors:

- substituir valors buits de `original_label` per `not_applicable`;
- valorar una versió `v0.2` amb un límit de longitud menor;
- revisar si convé ampliar o ajustar `policy_or_terms`;
- conservar la versió `v0.1` com a baseline de dataset inicial.