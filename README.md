# EviSift

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](https://docs.pytest.org/)

Reproducible code for training SciBERT role-unit classifiers and scoring them on PubMed 200k RCT, CSAbstruct, and CODA-19. This repository contains evaluation scripts only. It does not include the paper or manuscript materials.

## Paper

- **Title:** EviSift: Reliable Model Selection for Scientific Evidence Extraction
- **Preprint:** [[Preprints.org (202611.3190)](https://preprints.org)](https://www.preprints.org/manuscript/202611.3190)

## Install

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install torch transformers accelerate
.venv\Scripts\python -m pytest
```

Use a CUDA environment for training. Reporting and tests run on CPU with the packages in `requirements.txt`.

## Official datasets

Place the official splits here:

```text
data/raw/public_roles/pubmed200k/dev.txt
data/raw/public_roles/pubmed200k/test.txt
data/raw/public_roles/csabstruct/train.jsonl
data/raw/public_roles/csabstruct/dev.jsonl
data/raw/public_roles/csabstruct/test.jsonl
data/raw/public_roles/coda19/CODA19_v1_20200504.zip
```

Sources:

- [PubMed 200k RCT](https://github.com/Franck-Dernoncourt/pubmed-rct) — `scripts/train_role_baseline.py` can download and unpack `train.7z` when you train.
- [CSAbstruct](https://github.com/allenai/sequential_sentence_classification) — copy `train.jsonl`, `dev.jsonl`, and `test.jsonl` into `data/raw/public_roles/csabstruct/`.
- CODA-19 — `scripts/eval_coda19.py` downloads the release zip when the file is missing.

`data/gold/public_role_manifest.json` stores SHA-256 checksums for the PubMed and CSAbstruct files. If a split file changes, the trainer stops until the manifest matches.

## Run the pipeline

```powershell
.venv\Scripts\python scripts\train_role_baseline.py
.venv\Scripts\python scripts\score_identity.py
.venv\Scripts\python scripts\score_cleaned.py
.venv\Scripts\python scripts\eval_coda19.py
.venv\Scripts\python scripts\run_replication.py
```

Optional local LLM labels (OpenAI-compatible server on your machine, not the OpenAI cloud API):

```powershell
.venv\Scripts\python scripts\serve_hf.py --model Qwen/Qwen2.5-14B-Instruct
$env:EVISIFT_VLLM_BASE_URL = "http://127.0.0.1:8000/v1"
$env:EVISIFT_MODEL = "Qwen/Qwen2.5-14B-Instruct"
.venv\Scripts\python scripts\score_llm_labels.py --base-url $env:EVISIFT_VLLM_BASE_URL --model $env:EVISIFT_MODEL
.venv\Scripts\python scripts\score_label_identity.py
```

JSON reports are written under `data/reports/`. That directory is gitignored.

## Layout

| Path | Role |
| --- | --- |
| `evisift/evaluation/` | Metrics, parsers, training helpers |
| `evisift/extraction/` | Heuristic extractor and local LLM client |
| `scripts/` | CLI entry points for train and score |
| `tests/` | Unit tests |
| `data/gold/public_role_manifest.json` | Frozen split checksums |

## License

[MIT](LICENSE)
