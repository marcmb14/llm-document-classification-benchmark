# Criteris de selecció de datasets

## 1. Definició inicial del problema

Aquest TFG se centra en el disseny i execució d’un benchmark experimental per avaluar models de llenguatge en una tasca de classificació de documents empresarials.

En aquest context, s’entén per document empresarial qualsevol text generat, utilitzat o processat en un entorn organitzatiu, administratiu, comercial, financer, legal o operatiu, i que pugui ser assignat a una categoria documental clara.

Exemples possibles de documents empresarials:

- notícies econòmiques o empresarials,
- informes financers,
- documents legals o contractuals,
- correus o comunicacions corporatives,
- factures, rebuts o documents administratius,
- descripcions de productes o serveis,
- consultes o incidències de clients,
- documents interns d’empresa.

## 2. Requisits mínims del dataset

Un dataset candidat haurà de complir, com a mínim, els criteris següents:

| Criteri | Pregunta guia | Acceptació inicial |
|---|---|---|
| Relació amb l'àmbit empresarial | Els textos representen documents o comunicacions relacionades amb empresa, finances, comerç, administració o organitzacions? | Obligatori |
| Text disponible | El dataset conté text directament usable sense OCR? | Obligatori |
| Etiquetes clares | Les classes estan definides de manera explícita i comprensible? | Obligatori |
| Tasca de classificació | El dataset permet formular una tasca de classificació supervisada o comparable? | Obligatori |
| Nombre de mostres | Hi ha prou exemples per classe per fer experiments mínimament robustos? | Recomanable |
| Balanceig | Les classes no estan extremadament descompensades? | Recomanable |
| Facilitat d’ús | Es pot carregar fàcilment amb `datasets` o descarregar sense processos complexos? | Recomanable |
| Llicència | La llicència permet ús acadèmic o experimental? | Obligatori |
| Cost computacional | El dataset és viable en un portàtil personal sense GPU dedicada? | Obligatori |

## 3. Criteris d’exclusió

Es descartarà un dataset si:

- requereix OCR complex per extreure el text,
- no té etiquetes clares,
- no està relacionat amb l’àmbit empresarial,
- és massa gran per treballar-hi de manera viable en local,
- té restriccions de llicència incompatibles amb un TFG,
- només conté imatges o PDFs sense text extret,
- no permet una comparació justa entre models.

## 4. Informació a recollir per cada dataset candidat

Per cada dataset candidat s’haurà d’anotar:

| Camp | Descripció |
|---|---|
| Nom del dataset | Nom a Hugging Face o font original |
| Font | Hugging Face, Kaggle, repositori oficial, etc. |
| Domini | Empresarial, financer, legal, notícies, administratiu, etc. |
| Idioma | Anglès, català, castellà, multilingüe, etc. |
| Nombre de classes | Nombre total d’etiquetes |
| Nom de les classes | Llista d’etiquetes |
| Nombre de mostres | Total i per split si existeix |
| Columnes disponibles | Text, label, metadata, etc. |
| Format del text | Text curt, document llarg, resum, notícia, formulari, etc. |
| Llicència | Tipus de llicència si està disponible |
| Avantatges | Per què podria ser útil |
| Limitacions | Problemes potencials |
| Decisió preliminar | Acceptar, descartar o revisar més endavant |

## 5. Decisió pendent

En aquesta fase encara no s’escull cap dataset definitiu. La selecció final es farà després d’explorar i comparar diverses alternatives candidates.

## 6. Estratègia alternativa: construcció d’un dataset compost

A més de buscar un únic dataset que ja contingui diverses categories documentals, es considera també l’opció de construir un dataset compost a partir de diversos datasets independents.

En aquesta estratègia, cada dataset candidat aportaria mostres d’un tipus documental concret, i aquest tipus documental es convertiria en una classe del dataset final.

Exemples hipotètics:

| Dataset origen | Tipus de document | Classe final |
|---|---|---|
| Dataset de notícies empresarials | Notícia empresarial o financera | `news` |
| Dataset de queixes de clients | Queixa o reclamació | `complaint` |
| Dataset de contractes | Document contractual/legal | `contract` |
| Dataset d’informes financers | Informe financer | `financial_report` |
| Dataset de descripcions de productes | Descripció comercial | `product_description` |

Aquesta opció pot ser adequada si no es troba un únic dataset que representi prou bé la classificació de documents empresarials.

### 6.1. Condicions per acceptar aquesta estratègia

Per construir un dataset compost, caldrà complir les condicions següents:

- Les classes han de ser mútuament excloents.
- Cada classe ha de representar un tipus documental o una funció documental clara.
- No s’han de barrejar criteris incompatibles, com ara canal i intenció.
- Els datasets d’origen han de ser independents.
- Les mostres han d’estar correctament etiquetades en el dataset original.
- No hi ha d’haver solapament evident entre categories.
- Cal evitar categories ambigus com `email` i `complaint` si les queixes poden aparèixer en forma de correu.
- El nombre de mostres per classe haurà de ser balancejat.
- Totes les mostres hauran de tenir una columna de text comuna i una etiqueta final comuna.
- Caldrà conservar una columna amb el dataset d’origen per traçabilitat.

### 6.2. Riscos d’aquesta estratègia

El risc principal és que el model aprengui diferències específiques dels datasets d’origen en lloc de diferències reals entre tipus documentals.

Per reduir aquest risc, caldrà:

- aplicar una neteja homogènia a tots els textos,
- eliminar metadades o marques pròpies del dataset original,
- balancejar les classes,
- analitzar la longitud mitjana dels textos per classe,
- revisar exemples manualment,
- documentar les limitacions del benchmark.

### 6.3. Decisió pendent

Aquesta estratègia queda oberta com a alternativa viable. La decisió final dependrà de l’exploració de datasets candidats i de si és possible construir entre 5 i 7 categories documentals clares, independents i no solapades.