<div align="center">

# Benchmarking Transformer Encoders for<br>Large-Scale Vietnamese News Classification

### Performance and Computational Trade-Offs

**Bao Nhan Chau**<sup>1</sup> [![ORCID](https://img.shields.io/badge/ORCID-iD-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0009-5027-314X) &nbsp;·&nbsp; **Phuoc Tran**<sup>2,✉</sup> [![ORCID](https://img.shields.io/badge/ORCID-iD-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0003-0793-9590)

<sup>1</sup> Faculty of Information Technology, Ton Duc Thang University, Vietnam<br>
<sup>2</sup> Natural Language Processing and Knowledge Discovery Research Group,<br>Faculty of Information Technology, Ton Duc Thang University, Vietnam

[![PLOS ONE](https://img.shields.io/badge/PLOS_ONE-Under_review-E67E22?style=for-the-badge)](https://journals.plos.org/plosone/)
[![Cite](https://img.shields.io/badge/Cite-BibTeX-1F5FA8?style=for-the-badge)](#-citation)
[![License](https://img.shields.io/badge/License-MIT-lightgrey?style=for-the-badge)](LICENSE)

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Models](https://img.shields.io/badge/🤗_Models-Collection-FFD21E)](https://huggingface.co/collections/BaoNhan/plos-one-6a67a6bec70112e23e5e93e5)
[![Dataset](https://img.shields.io/badge/🤗_Dataset-BN--VN3S-FFD21E)](https://huggingface.co/datasets/BaoNhan/Vietnam_News_3_Sources)

[Citation](#-citation) · [Introduction](#-introduction) · [Results](#-results) · [Installation](#%EF%B8%8F-installation) · [Usage](#-usage) · [Data](#-data)

</div>

> [!IMPORTANT]
> 📝 **This paper is under review at [PLOS ONE](https://journals.plos.org/plosone/).** It has not been accepted yet, and the text and numbers may change during review.

**Research areas:** Natural Language Processing · Text Classification · Benchmarking

**Keywords:** `Vietnamese news classification` `transformer encoders` `benchmark` `computational cost` `temporal shift` `BN-VN3S`

## 📌 Citation

> [!TIP]
> **If you use this code, the models or the results, please cite our manuscript.** Copy the BibTeX below, or use GitHub's **“Cite this repository”** button in the sidebar.

```bibtex
@unpublished{chau2026benchmarking,
  title  = {Benchmarking transformer encoders for large-scale {V}ietnamese news classification:
            performance and computational trade-offs},
  author = {Chau, Bao Nhan and Tran, Phuoc},
  year   = {2026},
  note   = {Manuscript under review},
  url    = {https://github.com/chaubaonhan/chaubaonhan-vietnamese-news-encoder-benchmark}
}
```

<details>
<summary><b>Source corpus BN-VN3S (IEEE Access, 2026)</b></summary>
<br>

```bibtex
@article{chau2026bnvn3s,
  author  = {Chau, Bao Nhan and Duong, Dat and Tran, Phuoc},
  title   = {A Large-Scale {V}ietnamese News Dataset for Text Classification: Construction and Evaluation},
  journal = {IEEE Access},
  volume  = {14},
  pages   = {109797--109808},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3711994}
}
```

</details>

## 📖 Introduction

Many pretrained encoders can read Vietnamese, but they had not been compared on one large task. We fine-tune **nine public checkpoints** on **BN-VN3S**, a corpus of **946,696 news articles** from VnExpress, VietNamNet and Dân Trí (2019–2025) in ten categories, and score them on the same 94,670 test articles with three seeds. We report classification quality together with the time that each model needs.

<p align="center"><img src="results/figures/summary.png" alt="Left: macro-F1 of nine encoders against fine-tuning plus inference time. Right: macro-F1 of PhoBERT-base trained on 2019 to 2022 by publication year of the test articles." width="900"></p>

- **CafeBERT is the most accurate, PhoBERT-base the better bargain.** CafeBERT leads by about 0.2 points of macro-F1 (paired bootstrap, *p* ≤ 0.005), but takes 2.8 times as long.
- **Vietnamese-only is not automatically better.** XLM-R-base and mBERT outperform four of the five monolingual models. The checkpoints differ in many ways at once, so the ranking does not isolate a cause.
- **Politics and Law are the hardest to separate.** This pair is the largest source of confusion in all 27 runs.
- **Scores drop on future news.** PhoBERT-base trained on 2019–2022 falls from 93.5 to 90.8 macro-F1 on articles from 2025.

## 📊 Results

Best model in **bold**, second best <ins>underlined</ins>.

### 1. Performance and cost

| Model | Accuracy (%) | Macro-F1 (%) | Macro-AUC (%) | Time per run (min) |
|:--|:-:|:-:|:-:|:-:|
| CafeBERT | **94.92** ± 0.03 | **94.41** ± 0.02 | **99.800** | 155.6 |
| PhoBERT-base | <ins>94.78</ins> ± 0.03 | <ins>94.24</ins> ± 0.04 | <ins>99.794</ins> | 56.0 |
| XLM-R-base | 94.49 ± 0.01 | 93.95 ± 0.01 | 99.770 | 51.7 |
| mBERT | 94.27 ± 0.02 | 93.67 ± 0.02 | 99.750 | 53.0 |
| DistilBERT (multilingual) | 93.79 ± 0.04 | 93.17 ± 0.04 | 99.713 | **25.9** |
| vELECTRA-base | 93.79 ± 0.06 | 93.16 ± 0.06 | 99.710 | 53.2 |
| WikiBERT | 93.02 ± 0.03 | 92.30 ± 0.02 | 99.635 | 51.3 |
| viBERT | 92.90 ± 0.05 | 92.19 ± 0.05 | 99.629 | <ins>51.1</ins> |
| ViSoBERT | 92.62 ± 0.01 | 91.93 ± 0.00 | 99.604 | 53.5 |

<sub>Mean ± standard deviation over seeds 42, 22 and 202 on 94,670 test articles. Time is fine-tuning plus test inference on one NVIDIA A100 (80 GB), called TCC in the paper. It depends on hardware and batch size, so read it as a relative measure.</sub>

### 2. Is CafeBERT's lead real?

| Seed | Δ macro-F1 (pp) | 95% interval | *p* (bootstrap) | Only CafeBERT correct | Only PhoBERT correct | *p* (McNemar) |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 42 | +0.22 | [0.09, 0.35] | 0.001 | 1,693 | 1,516 | 0.002 |
| 22 | +0.19 | [0.06, 0.32] | 0.005 | 1,655 | 1,519 | 0.017 |

<sub>Paired tests on the same articles. The lead is statistically detectable but small: 136 to 177 more correct articles out of 94,670. Article-level CafeBERT predictions exist for two seeds.</sub>

### 3. Future news and truncation

PhoBERT-base, seed 42, one run per row.

| Experiment | Test articles | Accuracy (%) | Macro-F1 (%) |
|:--|:--|:-:|:-:|
| Trained on 2019–2022 | 2019–2022 (49,421) | 93.97 | 93.47 |
| | 2023 (148,423) | 93.52 | 92.54 |
| | 2024 (141,965) | 93.07 | 92.11 |
| | 2025 (144,189) | 91.63 | 90.76 |
| First 256 tokens | full test set | 94.53 | 93.96 |
| First + last tokens, same length | full test set | **95.79** | **95.42** |

> [!NOTE]
> Part of the gain from the last tokens may be a leak. At least 50 of 200 sampled articles end with the opening of another article, and 43 of these 50 pairs share the category. The benchmark itself uses the first tokens only.

<details>
<summary><b>4. Macro-F1 by publisher</b></summary>
<br>

| Model | Dân Trí (22,049) | VnExpress (32,934) | VietNamNet (38,026) |
|:--|:-:|:-:|:-:|
| CafeBERT | 94.61 | 95.30 | 93.07 |
| PhoBERT-base | 94.45 | 94.95 | 92.98 |
| XLM-R-base | 94.24 | 94.73 | 92.57 |
| mBERT | 94.00 | 94.64 | 92.13 |
| DistilBERT | 93.58 | 93.94 | 91.71 |
| vELECTRA-base | 93.61 | 93.99 | 91.63 |
| WikiBERT | 92.75 | 92.90 | 90.87 |
| viBERT | 92.53 | 92.81 | 90.77 |
| ViSoBERT | 92.23 | 92.70 | 90.47 |

Every model scores lowest on VietNamNet. CafeBERT is averaged over two seeds. The results by year are in [`per_source_year.csv`](results/tables/per_source_year.csv).

</details>

<details>
<summary><b>5. F1 by category</b></summary>
<br>

| Category | CafeBERT | PhoBERT | XLM-R | mBERT | DistilBERT | vELECTRA | WikiBERT | viBERT | ViSoBERT |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Sports | 99.4 | 99.4 | 99.4 | 99.4 | 99.3 | 99.2 | 99.1 | 99.0 | 99.0 |
| World | 98.4 | 98.3 | 98.2 | 98.1 | 97.8 | 97.8 | 97.1 | 97.1 | 96.5 |
| Entertainment | 97.8 | 97.9 | 97.6 | 97.5 | 97.3 | 97.0 | 96.6 | 96.7 | 96.5 |
| Automotive | 97.4 | 97.4 | 97.2 | 97.0 | 96.7 | 96.8 | 96.1 | 95.9 | 95.7 |
| Health | 95.4 | 95.1 | 94.9 | 94.8 | 94.2 | 94.2 | 93.4 | 93.4 | 93.1 |
| Education | 95.1 | 94.9 | 94.7 | 94.4 | 93.9 | 94.0 | 93.2 | 93.1 | 92.8 |
| Business | 93.3 | 93.0 | 92.6 | 92.4 | 91.8 | 91.9 | 90.8 | 90.5 | 90.3 |
| Law | 91.5 | 91.5 | 91.1 | 90.8 | 90.4 | 90.5 | 89.6 | 89.7 | 89.5 |
| Politics | 91.2 | 91.2 | 90.5 | 90.3 | 89.6 | 89.6 | 88.8 | 88.6 | 88.1 |
| Lifestyle | 84.5 | 83.7 | 83.2 | 82.1 | 80.7 | 80.7 | 78.3 | 78.0 | 77.8 |

Politics–Law, Business–Lifestyle and Lifestyle–Health together account for 33 to 39% of the errors in each run.

</details>

<details>
<summary><b>6. Duplicates and truncated articles</b></summary>
<br>

- 994 test articles (1.05%) have an exact or near duplicate in the training or development split (MinHash, Jaccard ≥ 0.8). Without them, macro-F1 is 0.21 to 0.25 points *higher* and the ranking is unchanged.
- The 256-token limit truncates 90.6% (PhoBERT-base) to 98.1% (ViSoBERT) of the test articles. The median share of a truncated article that remains ranges from 24% to 47%, so the models do not see the same amount of text.

</details>

All tables and the confusion matrices of the 27 runs are in [`results/`](results/).

## 🛠️ Installation

```bash
git clone https://github.com/chaubaonhan/chaubaonhan-vietnamese-news-encoder-benchmark.git
cd chaubaonhan-vietnamese-news-encoder-benchmark

python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Check the released results (no GPU or data needed):

```bash
pip install pytest && pytest -q
```

## 🚀 Usage

**Redraw the figures from the released tables** (CPU, no data needed):

```bash
python scripts/make_readme_figure.py            # summary figure above
python scripts/make_fig4_metrics.py             # Fig 4 of the paper
python scripts/make_fig5_cost_and_tables.py     # Fig 5, F1 by category, unpaired bootstrap
```

**Fine-tune one model** (needs a GPU and access to the [data](#-data)):

```bash
huggingface-cli login
python scripts/finetune.py --model XLM-R --seed 42 --out runs/
```

`--model` takes `WikiBERT`, `PhoBERT`, `mBERT`, `DistilBERT`, `XLM-R`, `CafeBERT`, `viBERT`, `vELECTRA` or `ViSoBERT`. To repeat a released run, pass the `--lr` and `--batch` recorded in the `trainer_state.json` of its checkpoint.

**Run the additional analyses** on Google Colab. The notebooks are self-contained, with text in Vietnamese. The [reproduction guide](docs/REPRODUCIBILITY.md) describes each one.

| Notebook | Hardware | What it does |
|:--|:--|:--|
| [`01_statistics_truncation`](notebooks/01_statistics_truncation_CPU.ipynb) | CPU, High-RAM | scores by publisher, year and category; truncation audit |
| [`02_duplicates`](notebooks/02_duplicates_CPU.ipynb) | CPU, High-RAM | exact and near duplicates across splits |
| [`03_paired_test_truncation`](notebooks/03_paired_test_truncation_GPU.ipynb) | GPU | CafeBERT against PhoBERT-base; first against first + last tokens |
| [`04_temporal_holdout`](notebooks/04_temporal_holdout_GPU.ipynb) | GPU | training on 2019–2022, test on 2023, 2024 and 2025 |
| [`05_teaser_check`](notebooks/05_teaser_check_CPU.ipynb) | CPU, High-RAM | article endings that repeat another article |
| [`06_cafebert_subsets`](notebooks/06_cafebert_subsets_CPU.ipynb) | CPU | CafeBERT by publisher and year, and without duplicates |
| [`07_upload_cafebert`](notebooks/07_upload_cafebert_CPU.ipynb) | CPU | upload of the CafeBERT runs to Hugging Face |

<details>
<summary><b>Evaluated checkpoints</b></summary>
<br>

| Model | Hugging Face id | Parameters | Pretraining data |
|:--|:--|:-:|:--|
| CafeBERT | `uitnlp/CafeBERT` | 550M | multilingual corpora, then Vietnamese text |
| PhoBERT-base | `vinai/phobert-base` | 135M | Vietnamese Wikipedia and news |
| XLM-R-base | `FacebookAI/xlm-roberta-base` | 270M | Common Crawl, 100 languages |
| mBERT | `google-bert/bert-base-multilingual-cased` | 179M | Wikipedia, multilingual |
| DistilBERT | `distilbert/distilbert-base-multilingual-cased` | 134M | Wikipedia, multilingual |
| vELECTRA-base | `FPTAI/velectra-base-discriminator-cased` | 110M | Vietnamese NewsCorpus and OSCAR |
| WikiBERT | `TurkuNLP/wikibert-base-vi-cased` | 101M | Vietnamese Wikipedia |
| viBERT | `FPTAI/vibert-base-cased` | 115M | Vietnamese news |
| ViSoBERT | `uitnlp/visobert` | 97M | Vietnamese social media |

All models use the same split, the first 256 tokens of each article, three epochs, AdamW with 6% warm-up and linear decay, and the epoch with the best development macro-F1. PhoBERT-base reads text segmented with VnCoreNLP.

</details>

## 📂 Data

| Split | Articles |
|:--|--:|
| Train | 757,356 |
| Development | 94,670 |
| Test | 94,670 |

BN-VN3S is described in [Chau et al. (IEEE Access, 2026)](https://doi.org/10.1109/ACCESS.2026.3711994). Its [metadata on Hugging Face](https://huggingface.co/datasets/BaoNhan/Vietnam_News_3_Sources) (access on request) covers labels, article URLs and publishers. The articles belong to VnExpress, VietNamNet and Dân Trí, so the full texts are **not** redistributed here. The processed splits that `finetune.py` reads are available from the authors on request for research use.

The fine-tuned checkpoints, training logs and article-level test predictions of eight models are in the [Hugging Face collection](https://huggingface.co/collections/BaoNhan/plos-one-6a67a6bec70112e23e5e93e5). Those of CafeBERT are available on request.

## 🗂️ Repository structure

```
chaubaonhan-vietnamese-news-encoder-benchmark/
├── scripts/
│   ├── finetune.py                    fine-tune and evaluate one model with one seed
│   ├── make_readme_figure.py          the summary figure above
│   ├── make_fig4_metrics.py           Fig 4 of the paper
│   └── make_fig5_cost_and_tables.py   Fig 5, F1 by category, unpaired bootstrap
├── analysis/        statistics, truncation, duplicates, temporal hold-out, teaser check
├── notebooks/       self-contained Colab notebooks that run the analyses
├── results/         result tables, confusion matrices and figures
├── docs/            reproduction guide
└── tests/           consistency checks of the released results
```

## 📬 Contact

Bao Nhan Chau, 522h0093@student.tdtu.edu.vn · Phuoc Tran (corresponding author), tranthanhphuoc@tdtu.edu.vn

## 📄 License

The code is released under the [MIT License](LICENSE). It does not cover the news articles, which remain the property of their publishers. The pretrained checkpoints keep the licenses of their authors.
