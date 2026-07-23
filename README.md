# ALPaCA

Training, evaluation and demonstration code for ALPaCA (Adapting Llama for Pathology Context Analysis), a slide-level vision-language model for whole-slide-image question answering.

![Study overview](figures/figure1.png)

## Scope and licensing

The author-developed ALPaCA code in this repository is released under the [MIT License](LICENSE). The bundled third-party Prov-GigaPath and TorchScale source components remain subject to their respective licences; see [Third-party notices](THIRD_PARTY_NOTICES.md).

The fine-tuned checkpoints, **Llama-slideQA.bin**, **Llama-slideQA-BRCA.bin** and **Llama-slideQA-Morphology.bin**, are available separately at [CNX-PathLLM/Llama-slideQA](https://huggingface.co/CNX-PathLLM/Llama-slideQA). They are subject to the [Llama 3.1 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE), including its applicable use and redistribution conditions. Users must separately obtain access to the `meta-llama/Llama-3.1-8B-Instruct` base model under Meta's applicable terms.

ALPaCA is for research use only and is not a clinical diagnostic tool.

## Installation

Create a Python 3.10 environment and install PyTorch appropriate to the local CUDA configuration. Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

The required Prov-GigaPath and TorchScale source components are included in this repository. Please follow their respective licence terms.

## Data and model assets

The following resources are hosted separately from this code repository:

| Resource | Access |
| --- | --- |
| General ALPaCA checkpoint (`Llama-slideQA.bin`) | [CNX-PathLLM/Llama-slideQA](https://huggingface.co/CNX-PathLLM/Llama-slideQA) |
| Specific Slide-QA (Breast) checkpoint (`Llama-slideQA-BRCA.bin`) | [CNX-PathLLM/Llama-slideQA](https://huggingface.co/CNX-PathLLM/Llama-slideQA) |
| Specific Slide-QA (Morphology) checkpoint (`Llama-slideQA-Morphology.bin`) | [CNX-PathLLM/Llama-slideQA](https://huggingface.co/CNX-PathLLM/Llama-slideQA) |
| GMM prototypes | `GMM_feature_extraction/GTEx-TCGA-prototypes/` in this repository |
| Three-scale CONCH feature example for the GMM demo | `GMM_feature_extraction/src/data/` in this repository |
| TCGA and GTEx slide metadata used by the original scripts | `dataset_csv/` in this repository |
| Sample pre-extracted CONCH features for the demonstration workflow | [CNX-PathLLM/Llama-slideQA-Sample-Features](https://huggingface.co/datasets/CNX-PathLLM/Llama-slideQA-Sample-Features) |
| General Slide-Caption: TCGA | [CNX-PathLLM/TCGA-WSI-Description-4onew](https://huggingface.co/datasets/CNX-PathLLM/TCGA-WSI-Description-4onew) |
| General Slide-Caption: GTEx | [CNX-PathLLM/GTEx-WSI-Description](https://huggingface.co/datasets/CNX-PathLLM/GTEx-WSI-Description) |
| General Slide-QA: TCGA close-ended | [CNX-PathLLM/TCGA-WSI-CloseQA-Balanced](https://huggingface.co/datasets/CNX-PathLLM/TCGA-WSI-CloseQA-Balanced) |
| General Slide-QA: GTEx close-ended | [CNX-PathLLM/GTEx-WSI-CloseQA-Balanced](https://huggingface.co/datasets/CNX-PathLLM/GTEx-WSI-CloseQA-Balanced) |
| General Slide-QA: TCGA open-ended | [CNX-PathLLM/TCGA-WSI-OpenQA](https://huggingface.co/datasets/CNX-PathLLM/TCGA-WSI-OpenQA) |
| General Slide-QA: GTEx open-ended | [CNX-PathLLM/GTEx-WSI-OpenQA](https://huggingface.co/datasets/CNX-PathLLM/GTEx-WSI-OpenQA) |
| Specific Slide-QA (Breast) | [CNX-PathLLM/TCGA-BRCA-Details-CloseQA](https://huggingface.co/datasets/CNX-PathLLM/TCGA-BRCA-Details-CloseQA) and [CNX-PathLLM/TCGA-BRCA-Details-OpenQA](https://huggingface.co/datasets/CNX-PathLLM/TCGA-BRCA-Details-OpenQA) |
| Specific Slide-QA (Morphology) | [CNX-PathLLM/PathChat-CloseQA-Balanced](https://huggingface.co/datasets/CNX-PathLLM/PathChat-CloseQA-Balanced) and [CNX-PathLLM/PathChat-OpenQA](https://huggingface.co/datasets/CNX-PathLLM/PathChat-OpenQA) |

The raw TCGA material is available through the [NCI Genomic Data Commons](https://portal.gdc.cancer.gov/), and GTEx source material is available through the [GTEx Portal](https://gtexportal.org/home/). Access to the original source data is subject to the relevant data-provider terms and any applicable institutional restrictions. This repository does not redistribute raw whole-slide images, pathology reports or notes, curated caption/QA datasets, or model checkpoints.

For the Hybrid adaptor, provide the local GMM prototype directory with `--fea_root` or `--proto-root` as appropriate. Patch features must be prepared separately with the [CONCH encoder](https://huggingface.co/MahmoodLab/CONCH) and can be extracted with the preprocessing utilities in [SMMILe](https://github.com/ZeyuGaoAi/SMMILe).

## Training

The three stages are provided as shell scripts:

```bash
bash run_wsi_stage1.sh  # slide-caption training
bash run_wsi_stage2.sh  # general slide-QA training
bash run_wsi_stage3.sh  # disease-specific fine-tuning
```

Update the dataset names, feature paths, output directory and hardware settings in each script before execution. The principal entry point is `run_wsi.py`; the model implementation is in `model/my_model.py`.

## Evaluation and demo

Use `test_wsi.py`, `test_wsi_stage1.sh`, `test_wsi_stage2.sh` and `test_wsi_stage3.sh` for the reported evaluation workflows. A single-slide demonstration is available in `demo/single_wsi_demo.py`; the GMM feature-generation helper is in `GMM_feature_extraction/src/wsi_single_demo.py`.

## Citation

If you use this code or the accompanying model checkpoint, please cite:

> Gao, Z. *et al.* ALPaCA: Adapting Llama for Pathology Context Analysis to enable slide-level question answering. *medRxiv* 2025.04.22.25326190 (2025). https://doi.org/10.1101/2025.04.22.25326190

Preprint: [https://www.medrxiv.org/content/10.1101/2025.04.22.25326190v1](https://www.medrxiv.org/content/10.1101/2025.04.22.25326190v1)
