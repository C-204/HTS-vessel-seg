# HTS: Hierarchical Topology Supervision for 3D Hepatic Vessel Segmentation

Official code release for the paper:

> **A Hierarchical Topology Supervision Framework for 3D Hepatic Vessel Segmentation**
> C-204 et al. (2026). Author list, journal information, and DOI will be updated upon publication.

HTS is a **training-only supervision framework** for 3D hepatic vessel segmentation.
It leaves the network architecture and the inference pipeline unchanged and consists of
three components:

| Tag | Component | Description |
|---|---|---|
| **DBW** | Dynamic band weighting | Allocates the supervision budget across three caliber-attributed bands (thin / medium / thick) with a rate-based EMA weight controller. |
| **OT** | Omission targeting | Uses skeleton differences to localize missed vessel segments and delivers bounded CE weights with a bridge-versus-tip triage. |
| **DAH** | Dual auxiliary heads | Adds union and HV/PV classification heads on the terminal decoder feature during training only. |

The paper's main recipe uses **DBW + OT + DAH** with `lambda_band = 0.10`, `lambda_OT = 1.0`,
`lambda_union = lambda_cls = 0.5`, and a 100-epoch warm-up on the 1000-epoch protocol.

---

## Repository layout

```text
.
├── hts_plugin/                  # Plug-and-play HTS supervision package (own method)
│   ├── hts/                     # DBW / OT / DAH losses, DWA controller, hooks, adapters, attr maps
│   ├── pyproject.toml
│   └── README.md
├── nnunet_trainers/             # nnU-Net v2 custom trainers for the main HTS method
│   ├── nnUNetTrainerVessel3D.py
│   ├── nnUNetTrainerVessel3DSplit.py
│   ├── nnUNetTrainerVessel3DSplitDynWAttr.py
│   └── nnUNetTrainerVessel3DSplitDynWAttr1000.py
├── scripts/
│   ├── make_attr_maps.py        # Caliber-band attribution map generation / injection
│   ├── eval_stratified_3d.py    # Main stratified evaluation metrics
│   ├── hd95_eval.py             # HD95 / ASSD evaluation
│   ├── wilcoxon_pairs.py        # Paired Wilcoxon + Holm correction
│   └── eval_pu_*.py             # Weak-supervision evaluation utilities
├── LICENSE                      # Apache-2.0
├── CITATION.cff
├── requirements.txt
└── .gitignore
```

**Not included in this repository:** CT images, segmentation labels, model checkpoints,
third-party baseline implementations (clDice, Tversky, Boundary, MONAI/SegMamba baselines),
and the dataset split/ROI-cropping scripts. Datasets are not redistributed here; see
**Data and code availability** below.

---

## Installation

Tested environment: Python 3.11, PyTorch 2.7.1+cu128, cuDNN 9.7.1, nnU-Net v2
(`nnunetv2 2.8.1`).

```bash
pip install -r requirements.txt
pip install -e hts_plugin
```

Install nnU-Net v2 (`nnunetv2==2.8.1`) following its official instructions. Then copy the
custom trainer files into the `nnunetv2/training/nnUNetTrainer/` directory:

```bash
python -c "import glob, os, shutil, nnunetv2; d=os.path.join(os.path.dirname(nnunetv2.__file__), 'training', 'nnUNetTrainer'); [shutil.copy2(f, d) for f in glob.glob('nnunet_trainers/*.py')]; print('copied to', d)"
```

The plugin can be used independently of nnU-Net; see `hts_plugin/README.md` for the
standalone PyTorch / MONAI / Lightning / nnU-Net integration examples.

---

## Data preparation

The code expects an nnU-Net dataset named `Dataset010_HepaticVesselPVHV` (dataset ID `10`)
with three classes: background `0`, hepatic vein (HV) `1`, portal vein (PV) `2`.

Data sources:

- **MSD08** (Medical Segmentation Decathlon, liver tumor task) with the HV/PV dual-tree
  re-annotation released by VSNet.
- External validation: **LIRCAD**, **VEELA**, and the private **FY** cohort.
- No imaging data or annotations are provided in this repository.

### Liver ROI cropping

As described in Section 4.2 of the paper, all CT volumes were cropped to a liver ROI:
an nnU-Net liver model trained on LiTS2017 predicts the liver mask, and the CT is cropped
to that mask dilated by 2 cm. The same cropping protocol is used for training, internal
inference, and the three external domains, and the liver model is used for localization
only. The ROI-cropping script is not included in this release; provide already cropped
nnU-Net raw data, or apply the same cropping protocol before training/inference.

### Caliber-band attribution maps

DBW requires the second target channel containing the band attribution map with values
`0 = background`, `1 = thin (< 1.5 mm radius)`, `2 = medium ([1.5, 3.0) mm)`,
`3 = thick (>= 3.0 mm)`. Generate and inject this channel into the preprocessed
segmentation files with:

```bash
python scripts/make_attr_maps.py \
  --preprocessed /path/to/nnUNet_preprocessed/Dataset010_HepaticVesselPVHV \
  --config 3d_fullres \
  --workers 8
```

The injection is idempotent and should not be run while a training job is reading the
same files. To restore single-channel segmentation files:

```bash
python scripts/make_attr_maps.py \
  --preprocessed /path/to/nnUNet_preprocessed/Dataset010_HepaticVesselPVHV \
  --config 3d_fullres \
  --uninject
```

---

## Training

After preparing the nnU-Net raw/preprocessed dataset and injecting the attribution maps:

```bash
nnUNetv2_train 10 3d_fullres 0 -tr nnUNetTrainerVessel3DSplitWtdiceL10V2
```

This runs the 1000-epoch main HTS model (DBW + OT + DAH) on fold 0. The implementation
uses the standard nnU-Net v2 `3d_fullres` configuration (PlainConvUNet, deep supervision,
SGD with polynomial LR schedule, official augmentation).

---

## Evaluation

Run the main stratified evaluation on a prediction directory:

```bash
python scripts/eval_stratified_3d.py \
  --pred /path/to/preds3d/model \
  --gt /path/to/nnUNet_raw/Dataset010_HepaticVesselPVHV/labelsTs \
  --out /path/to/eval_results/model
```

Compute HD95 and ASSD for the same predictions:

```bash
python scripts/hd95_eval.py \
  --pred /path/to/preds3d/model \
  --gt /path/to/nnUNet_raw/Dataset010_HepaticVesselPVHV/labelsTs \
  --out /path/to/eval_results/model/hd95.csv
```

For paired Wilcoxon signed-rank tests with Holm-Bonferroni correction, pass two per-case
CSV files (control first, method second):

```bash
python scripts/wilcoxon_pairs.py control.csv method.csv
```

If `hd95_mm` is present as a column in both CSVs (merge `hd95_eval.py` output by `case`),
`wilcoxon_pairs.py` includes it in the 10-metric Holm family used in the paper; otherwise
the 9 core metrics available in the CSV are used.

Weak-supervision evaluation utilities (`eval_pu_recovery.py`, `eval_pu_precision.py`,
`eval_pu_paired.py`) are included for evaluating predictions obtained with eroded
ground-truth training; they operate on existing prediction directories.

---

## Plug-and-play package

The `hts_plugin/` package implements DBW, OT, DAH, the DWA controller, warm-up/DWA epoch
hooks, attribution-map construction, and adapters for nnU-Net PlainConvUNet and MONAI
networks. See `hts_plugin/README.md` for the API, a Quickstart example, and adapters.

---

## Data and code availability

The MSD08 dataset and its HV/PV re-annotation released by VSNet are publicly available
from the original data providers under their respective licenses. The LIRCAD and VEELA
datasets are publicly available from their original sources. The FY dataset contains
clinical CT scans and annotations from the First Affiliated Hospital of Fujian Medical
University; owing to patient privacy and institutional ethics restrictions, it is not
publicly available. Access to the FY dataset may be requested from the corresponding
author under an approved data-use agreement and institutional ethics approval. The
source code of HTS and the plug-and-play supervision package are available at
https://github.com/C-204/HTS-vessel-seg (archived at https://doi.org/10.5281/zenodo.25453872) under the Apache-2.0 license. The repository
does not redistribute any CT images or segmentation annotations.

---

## Citation

If you use this code, please cite the paper above. A `CITATION.cff` file is provided;
the author list and DOI will be updated upon publication.

---

## Acknowledgements

The soft skeleton operator follows the clDice-style iterative morphological formulation
(Shit et al., CVPR 2021). We thank the authors of nnU-Net, MONAI, clDice, Tversky loss,
and Boundary loss for publicly releasing their code and papers; their baseline
implementations are not redistributed in this repository.

---

## License

This project is released under the [Apache License 2.0](LICENSE).
