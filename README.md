# LLM Benchmark for Business Document Classification

A reproducible, CPU-only benchmark comparing traditional machine learning, zero-shot natural language inference, and compact generative large language models (LLMs) for automatic business document classification.

Developed as a Bachelor's Thesis in Computer Engineering (Information Systems) at the Barcelona School of Informatics (FIB), Universitat Politècnica de Catalunya (UPC), in 2026.

**Full thesis:** [Bachelor's Thesis (PDF, in Catalan)](EntregaFinalTFG_MarcMoreyBergas.pdf)

## Overview

The project investigates whether compact LLMs can achieve competitive classification quality without task-specific training, and whether their flexibility justifies the computational cost of local inference.

Rather than comparing models exclusively on predictive performance, the benchmark also analyses inference latency, robustness across data sources, and the effect of adding labelled examples to the prompt.

The main contributions are:

- A controlled experimental dataset of 2,000 documents from ten independent sources, balanced across five categories.
- A common evaluation protocol with fixed train, validation and test splits.
- A comparison of six systems across three classification paradigms, including four generative LLMs evaluated in zero-shot and 5-shot settings.
- A paired statistical analysis of prompting strategies and a quality–latency comparison under CPU-only conditions.

## Dataset and experimental design

The final dataset (v0.3) contains 400 documents per category and 200 documents per source. Documents are English-language fragments of 80–200 words, with matched length distributions across sources.

| Document category | Source 1 | Source 2 |
| --- | --- | --- |
| `complaint` | [WillisBack financial claims](https://huggingface.co/datasets/WillisBack/dataset-financial-user-claim) | [Yelp Review Full](https://huggingface.co/datasets/Yelp/yelp_review_full) |
| `job_posting` | [Jacob Job Descriptions](https://huggingface.co/datasets/jacob-hugging-face/job-descriptions) | [lang-uk Recruitment](https://huggingface.co/datasets/lang-uk/recruitment-dataset-job-descriptions-english) |
| `news` | [SP500 Financial News](https://huggingface.co/datasets/KrossKinetic/SP500-Financial-News-Articles-Time-Series) | [Reuters Financial News](https://huggingface.co/datasets/danidanou/Reuters_Financial_News) |
| `policy_or_terms` | [Online Terms of Service](https://huggingface.co/datasets/joelniklaus/online_terms_of_service) | [chenghao ToS/Privacy](https://huggingface.co/datasets/chenghao/tos_pp_dataset) |
| `product_description` | [Shopify Product Catalogue](https://huggingface.co/datasets/Shopify/product-catalogue) | [ESCI Product Search](https://huggingface.co/datasets/tasksource/esci) |

The dataset was developed iteratively to reduce confounding factors, including document length, source-specific artefacts and explicit metadata. Preprocessing, exact and normalised deduplication, and source traceability are documented in the project.

### Evaluation protocol

| Split | Documents | Purpose |
| --- | ---: | --- |
| Train | 1,400 (70%) | Supervised training and few-shot example selection |
| Validation | 300 (15%) | Configuration and hyperparameter selection |
| Test | 300 (15%) | Final evaluation |
| **Total** | **2,000** | |

Splits were stratified by source, using seed 42. The final test set and evaluation rules were frozen before the official experiments. The 5-shot experiments use the same five training examples for every generative model, one per class.

Diagnostic experiments included a length-only baseline and cross-source evaluation. After controlling for length, the length-only classifier achieved 18.6% accuracy, close to the 20% random-guessing reference. The cross-source TF-IDF experiments obtained a mean Macro-F1 of 0.9436 across the two source-transfer directions.

### Data availability and third-party rights

**The raw and processed datasets are not distributed with this repository.** Redistribution rights for the complete composite corpus have not been established. The original sources have different licences and terms of use; some are restricted to academic or non-commercial use, and others have unclear rights over the underlying documents.

The source links above identify the datasets used in the thesis. To reproduce the experiments, users must obtain the applicable datasets independently, only where authorised, and comply with each source's licence, attribution requirements and terms of use. No rights to third-party datasets or model weights are granted by this repository.

Document-level predictions, restricted text samples and the frozen few-shot example file are also excluded. The intended shared artefacts are the original source code, methodological documentation and aggregate experimental results.

## Evaluated systems

| System | Classification approach |
| --- | --- |
| TF-IDF + Logistic Regression | Supervised classical baseline |
| [BART-large-MNLI](https://huggingface.co/facebook/bart-large-mnli) | Zero-shot natural language inference (NLI) |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Generative LLM, zero-shot and 5-shot |
| [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) | Generative LLM, zero-shot and 5-shot |
| [Gemma 3 4B IT](https://huggingface.co/google/gemma-3-4b-it) | Generative LLM, zero-shot and 5-shot |
| [Ministral 3 3B Instruct](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) | Generative LLM, zero-shot and 5-shot |

The primary evaluation metric is Macro-F1. Additional metrics include accuracy, per-class precision and recall, confusion matrices, per-source accuracy, invalid outputs and inference latency.

## Results

The following results are reported in the final thesis and correspond to the common held-out test set of 300 documents.

| Model | Regime | Accuracy | Macro-F1 | Mean latency (s/doc) |
| --- | --- | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | Supervised | 0.9700 | 0.9701 | **0.000172** |
| BART-large-MNLI | Zero-shot NLI | 0.8533 | 0.8548 | 4.7031 |
| Qwen3-4B | Zero-shot | 0.9733 | 0.9732 | 2.9578 |
| Qwen3-4B | 5-shot | **0.9800** | **0.9800** | 2.8962 |
| Phi-4-mini | Zero-shot | 0.9267 | 0.9267 | 2.7196 |
| Phi-4-mini | 5-shot | 0.8533 | 0.8553 | 2.6241 |
| Gemma 3 4B | Zero-shot | 0.9367 | 0.9355 | 4.4563 |
| Gemma 3 4B | 5-shot | 0.9600 | 0.9600 | 2.9998 |
| Ministral 3 3B | Zero-shot | 0.9767 | 0.9799 | 2.4751 |
| Ministral 3 3B | 5-shot | 0.9767 | 0.9768 | 2.3303 |

Latency refers to the original CPU-only experimental environment, excludes the warm-up request for generative models, and is hardware-dependent. The highest observed values do not establish statistically significant superiority between different systems.

### Does few-shot prompting improve performance?

The paired analysis uses 10,000 bootstrap resamples, 95% confidence intervals for the change in Macro-F1, and the exact McNemar test with Holm correction across the four model comparisons.

| Model | Change in Macro-F1 (5-shot − zero-shot) | 95% bootstrap CI | Holm-adjusted p |
| --- | ---: | --- | ---: |
| Qwen3-4B | +0.0068 | [−0.0095, +0.0238] | 1.0000 |
| Phi-4-mini | −0.0714 | [−0.1140, −0.0320] | **0.0038** |
| Gemma 3 4B | +0.0245 | [−0.0009, +0.0510] | 0.3554 |
| Ministral 3 3B | −0.0031 | [−0.0200, +0.0137] | 1.0000 |

Only the deterioration in Phi-4-mini was statistically significant at α = 0.05 after Holm correction. Repeating its 5-shot experiment produced identical predictions. The other changes are inconclusive on this test set.

**Key takeaway:** compact LLMs can match or slightly exceed a strong supervised baseline on this benchmark without task-specific training, but classical machine learning is substantially faster. Few-shot prompting does not guarantee improvement. Model selection should therefore account for labelled-data availability, predictive quality, flexibility and computational cost.

## Technology and experimental environment

- Python 3.11.9; pandas, scikit-learn, PyTorch and Hugging Face libraries.
- Generative inference through [llama.cpp](https://github.com/ggml-org/llama.cpp) (`0.4.0-dev`, build 10831, commit `8fe990e1fb`).
- GGUF Q4_K_M quantisation, CPU-only inference, four threads and a 2,048-token context window.
- Common prompt and generation configuration: temperature 0, seed 42 and up to 20 output tokens.
- Strict output validation: non-conforming model responses remain errors rather than being repaired after test evaluation.

The original experiments were run on an ASUS ZenBook with an Intel Core i7-1165G7, 16 GB of RAM and no dedicated GPU, under 64-bit Windows.

## Repository structure

```text
.
├── docs/                 # Design decisions and experimental protocol
├── src/                  # Dataset construction, evaluation and analysis
├── results/              # Aggregate metrics, summaries and confusion matrices
│   └── statistical/      # Paired prompting comparisons
├── data/                 # Local-only data (not distributed)
│   ├── raw/
│   └── processed/
├── requirements.txt
└── README.md
```

Local data directories and individual prediction files are required for some experiments but are not included in the repository.

## Reproducing the benchmark

### 1. Python environment

Python 3.11.9 was used in the original thesis. With [uv](https://docs.astral.sh/uv/), create and populate an isolated environment from the project root:

```powershell
uv python install 3.11.9
uv venv --python 3.11.9
uv pip install -r requirements.txt
```

Model files and the llama.cpp executable must be obtained separately. Use the original software and model revisions where available.

### 2. Dataset preparation

Obtain authorised access to the original datasets listed above. Consult the [experimental protocol](docs/experimental_protocol.md) and [v0.3 source rules](docs/dataset_v03_source_rules.md) for preprocessing, sampling and validation decisions.

The Yelp source requires manual semantic annotation of a candidate pool; a one-star review alone is not treated as a complaint. The original annotations and selected documents are not distributed. Repeating the annotation process may yield a different corpus.

### 3. Experiment workflow

The main scripts are listed in their intended execution order. Review each script's configuration and data paths before running it.

| Stage | Script |
| --- | --- |
| Prepare Yelp candidates | [`prepare_yelp_v03_annotation.py`](src/prepare_yelp_v03_annotation.py) |
| Build final dataset | [`build_dataset_v03.py`](src/build_dataset_v03.py) |
| Create stratified splits | [`create_v03_splits.py`](src/create_v03_splits.py) |
| Evaluate supervised baseline | [`evaluate_tfidf_final.py`](src/evaluate_tfidf_final.py) |
| Select BART configuration | [`select_bart_mnli_config.py`](src/select_bart_mnli_config.py) |
| Evaluate BART | [`evaluate_bart_mnli_final.py`](src/evaluate_bart_mnli_final.py) |
| Evaluate generative models (zero-shot) | [`evaluate_llm_zero_shot_final.py`](src/evaluate_llm_zero_shot_final.py) |
| Select frozen training examples | [`select_fewshot_examples.py`](src/select_fewshot_examples.py) |
| Evaluate generative models (5-shot) | [`evaluate_llm_few_shot_final.py`](src/evaluate_llm_few_shot_final.py) |
| Compare prompting strategies | [`analyze_zero_vs_fewshot.py`](src/analyze_zero_vs_fewshot.py) |
| Analyse errors | [`analyze_errors.py`](src/analyze_errors.py) |

For a generative evaluation, start the corresponding GGUF model using `llama-server`. The original common server configuration was:

```text
-c 2048 -ngl 0 -t 4 -tb 4 --host 127.0.0.1 --port 8080
```

For Gemma and Ministral, add `--no-mmproj` to disable the unused vision components. The original community GGUF conversions were:

| Model | GGUF artefact (`-hf` identifier) |
| --- | --- |
| Qwen3-4B | `bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF:Q4_K_M` |
| Phi-4-mini | `bartowski/microsoft_Phi-4-mini-instruct-GGUF:Q4_K_M` |
| Gemma 3 4B | `bartowski/google_gemma-3-4b-it-GGUF:Q4_K_M` |
| Ministral 3 3B | `bartowski/mistralai_Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M` |

Exact reproduction requires the original frozen data and example selection, as well as compatible software, hardware and model artefacts. A reconstructed dataset may produce different results. The thesis records these SHA-256 fingerprints for verification:

| Local artefact | SHA-256 |
| --- | --- |
| Frozen composite dataset (v0.3) | `b390e5de537478ae925194760fcd959fb028dde46d40f484dca0756d37d992d7` |
| Frozen 5-shot examples | `0e0f6889e1b94bdbe77e0bf13ccf0f124cc9cdf60020d7a58105db2dc41dd66a` |

## Limitations and future work

- Results are based on an English-language, balanced corpus with five categories and a 300-document test set; they should not be generalised directly to all business documents.
- The main test contains all ten sources. The separate cross-source experiment addresses source transfer, not universal out-of-domain generalisation.
- Few-shot results reflect one fixed set of examples. Further experiments could vary the examples and the number of shots.
- Generative inference was limited to compact, quantised models running locally on CPU. Larger models, fine-tuning, alternative quantisation levels and GPU execution remain directions for future work.

## Author and academic context

**Marc Morey Bergas** — Bachelor's Degree in Computer Engineering, Information Systems specialisation, FIB · UPC.

**Thesis supervisor:** Alberto Abelló Gamazo.

**Original thesis (2026):** *Comparació de LLMs per la classificació de documents empresarials*.

The numerical results and experimental settings in this README are drawn from the final thesis, particularly Chapters 19–26 and the experimental summary in Appendix B.
