# Pla inicial per a un dataset compost

## 1. Objectiu

Aquest document defineix una possible estratègia per construir un dataset compost de classificació documental empresarial a partir de diversos datasets independents.

L’objectiu és obtenir entre 5 i 7 classes documentals clares, mútuament excloents i justificables dins l’àmbit empresarial.

## 2. Principi de classificació

El dataset final hauria de classificar documents segons el seu tipus o funció documental, no segons el canal pel qual han estat produïts.

Per tant, es prioritzen categories com:

- notícia empresarial o financera,
- queixa o reclamació de client,
- contracte o document legal,
- informe financer,
- descripció de producte o servei,
- document administratiu,
- comunicació corporativa.

S’evitaran categories que barregin criteris diferents.

Exemple problemàtic:

| Categoria 1 | Categoria 2 | Problema |
|---|---|---|
| `email` | `complaint` | Una queixa pot estar escrita en forma de correu |

Exemple més correcte:

| Categoria 1 | Categoria 2 | Motiu |
|---|---|---|
| `complaint` | `contract` | Representen funcions documentals diferents |
| `news` | `product_description` | Representen tipus textuals diferents |

## 3. Classes candidates inicials

| Classe candidata | Descripció | Risc de solapament | Estat |
|---|---|---|---|
| `news` | Notícies empresarials, econòmiques o financeres | Baix si només s’agafen notícies | Candidata forta |
| `complaint` | Queixes o reclamacions de clients | Mitjà si es barreja amb suport o emails | Candidata forta |
| `contract` | Contractes o fragments contractuals | Baix si el text és clarament legal/contractual | Candidata forta |
| `financial_report` | Informes, resultats o comunicats financers | Mitjà amb `news` si són articles sobre resultats | Revisar |
| `product_description` | Descripcions comercials de productes o serveis | Baix si provenen de catàlegs o e-commerce | Candidata possible |
| `support_request` | Consultes o incidències de suport | Alt amb `complaint` | Problemàtica |
| `email` | Correus corporatius | Alt perquè és canal, no funció | Descartar inicialment |

## 4. Regles d’acceptació per classe

Per acceptar una classe dins el dataset compost, caldrà comprovar:

- que el dataset d’origen representa clarament aquella classe;
- que la classe no se solapa conceptualment amb una altra;
- que hi ha prou mostres textuals;
- que el text és directament usable sense OCR;
- que es pot carregar o processar fàcilment;
- que la llicència és acceptable per ús acadèmic;
- que la longitud dels textos no és extremadament diferent de la resta o, si ho és, es documenta;
- que no hi ha marques artificials evidents del dataset original.

## 5. Riscos metodològics

El risc principal d’un dataset compost és que els models aprenguin l’origen del dataset i no la categoria documental.

Per exemple, si totes les queixes són textos molt curts i tots els contractes són textos molt llargs, el model podria classificar per longitud en lloc de per contingut.

Per reduir aquest risc, caldrà:

- limitar o normalitzar la longitud màxima dels textos;
- balancejar el nombre de mostres per classe;
- eliminar duplicats;
- aplicar una neteja homogènia;
- conservar una columna `source_dataset`;
- analitzar la longitud mitjana i mediana per classe;
- revisar exemples manualment abans de construir el dataset final.

## 6. Estructura prevista del dataset final

El dataset final hauria de tenir com a mínim aquestes columnes:

| Columna | Descripció |
|---|---|
| `text` | Text del document |
| `label` | Etiqueta final numèrica |
| `label_text` | Nom textual de la classe |
| `source_dataset` | Dataset d’origen |
| `source_split` | Split original, si existeix |
| `original_label` | Etiqueta original, si existeix |

## 7. Decisió pendent

Encara no es decideix si el dataset final serà únic o compost.

La decisió dependrà de l’exploració de candidats i de si és possible construir 5-7 classes documentals independents, coherents i defensables.