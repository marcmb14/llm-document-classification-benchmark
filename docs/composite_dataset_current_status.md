# Estat actual del dataset compost

## 1. Classes provisionals acceptades

| Classe final | Dataset origen | Mostres disponibles útils aproximades | Estat |
|---|---|---:|---|
| `complaint` | `WillisBack/dataset-financial-user-claim` | Molt alta | Acceptada provisionalment |
| `news` | `KrossKinetic/SP500-Financial-News-Articles-Time-Series` | 4589 | Acceptada provisionalment |
| `policy_or_terms` | `joelniklaus/online_terms_of_service` | 522 | Acceptada provisionalment amb filtratge |
| `product_description` | `UniqueData/asos-e-commerce-dataset` | 29971 textos únics aprox. | Acceptada provisionalment amb neteja |
| `job_posting` | `jacob-hugging-face/job-descriptions` | 841 textos únics aprox. | Acceptada provisionalment |

## 2. Anàlisi de separació conceptual

| Classe | Funció documental | Risc de solapament amb altres classes | Comentari |
|---|---|---|---|
| `complaint` | Reclamació o queixa de client | Baix-mitjà | Pot semblar suport al client, però no es barreja amb `support_request` |
| `news` | Article periodístic empresarial o financer | Baix | És clarament diferent de les altres classes |
| `policy_or_terms` | Clàusula o fragment de termes de servei | Baix | És legal/digital, diferent de notícies, queixes i ofertes |
| `product_description` | Descripció comercial de producte | Baix | És comercial i descriptiva |
| `job_posting` | Oferta laboral o descripció de lloc de treball | Baix | Representa documentació de recursos humans |

## 3. Riscos metodològics detectats

### 3.1. Diferència de longitud

Les classes poden tenir longituds força diferents:

- `complaint`: narratives llargues de reclamacions.
- `news`: articles periodístics llargs.
- `policy_or_terms`: frases o clàusules individuals.
- `product_description`: textos comercials estructurats.
- `job_posting`: ofertes laborals llargues.

Aquest risc pot fer que alguns models aprenguin patrons de longitud o estil d’origen en lloc de diferències documentals reals.

### 3.2. Diferència de font

Cada classe prové d’un dataset diferent. Per tant, existeix risc que el model aprengui característiques pròpies de la font.

Mesures previstes:

- neteja homogènia;
- eliminació de metadades;
- eliminació de duplicats;
- truncament o control de longitud;
- balanceig de classes;
- conservació de `source_dataset` només com a metadada, no com a entrada del model.

### 3.3. Limitació per nombre de mostres

La classe més restrictiva és `policy_or_terms`, amb 522 mostres bones en anglès segons el filtratge inicial.

Això suggereix construir una primera versió del dataset amb:

| Paràmetre | Valor provisional |
|---|---:|
| Classes | 5 |
| Mostres per classe | 400 |
| Total documents | 2000 |
| Idioma | Anglès |
| Estratègia | Dataset compost balancejat |

Aquesta mida és adequada per a una primera versió perquè:

- és viable en un portàtil personal;
- permet entrenar un baseline clàssic ràpidament;
- permet comparar models sense costos excessius;
- deixa marge per ampliar després si cal.

## 4. Proposta de dataset final inicial

La primera versió del dataset compost podria tenir l’estructura següent:

| Columna | Descripció |
|---|---|
| `text` | Text final net del document |
| `label` | Etiqueta numèrica |
| `label_text` | Classe documental final |
| `source_dataset` | Dataset d’origen |
| `source_split` | Split original, si existeix |
| `original_label` | Etiqueta o categoria original, si existeix |
| `text_length_words` | Longitud del text en paraules |

Classes finals provisionals:

| Label | label_text |
|---:|---|
| 0 | `complaint` |
| 1 | `news` |
| 2 | `policy_or_terms` |
| 3 | `product_description` |
| 4 | `job_posting` |

## 5. Decisions pendents abans de construir el dataset

Abans de generar el CSV final cal decidir:

- si mantenim exactament 400 mostres per classe;
- si busquem una sisena classe;
- si trunquem textos massa llargs;
- quina longitud mínima exigirem;
- quina longitud màxima aplicarem;
- com dividirem `train/test`;
- com gestionarem les fonts que ja tenen split propi;
- si revisarem manualment una mostra de cada classe abans de construir el dataset final;
- com documentarem les llicències de cada font.

## 6. Decisió provisional

Les cinc classes actuals són prou bones conceptualment per construir una primera versió del dataset compost.

La decisió provisional és avançar cap a una versió inicial balancejada de:

```text
5 classes × 400 mostres = 2000 documents