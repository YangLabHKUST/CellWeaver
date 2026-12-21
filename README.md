<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="demo/cellweaver_logo_dark.svg">
    <img src="demo/cellweaver_logo.svg" width="308" alt="CellWeaver">
  </picture>
</p>

<p align="center">
  <strong>Cell-type mapping across spatial transcriptomics and multiplexed protein imaging</strong>
</p>

<p align="center">
  <a href="#live-demo">Live demo</a> ·
  <a href="#install">Install</a> ·
  <a href="#tutorials">Tutorials</a> ·
  <a href="#usage">Usage</a> ·
  <a href="https://cellweaver.space/">Viewer</a>
</p>

---

**CellWeaver** integrates spatial transcriptomics and multiplexed protein imaging to estimate **cell-type proportions at each RNA location** and **cell-type probabilities for each imaged cell**. It can also align adjacent tissue sections without requiring one-to-one cell matches.

[![CellWeaver overview showing assay inputs, joint inference, cell labels, spot composition, uncertainty and applications](demo/CellWeaver_overview.png)](demo/CellWeaver_overview.png)

## Install

Run the following commands in a fresh Python 3.12 environment. For GPU acceleration, install a CUDA-compatible build of PyTorch 2.10.0 first.

```bash
git clone https://github.com/YangLabHKUST/CellWeaver.git
cd CellWeaver
python -m pip install "torch==2.10.0" "pyro-ppl==1.9.2" "anndata>=0.10" "scanpy>=1.10" \
    "numpy>=1.24" "scipy>=1.10" "tqdm>=4.65" "threadpoolctl>=3.1"
```

## Tutorials

[**Quick start with CellWeaver**](tutorials/quickstart.ipynb) · Explore a simulated tissue section on CPU or use your own AnnData files. The notebook covers reference preparation, spatial mapping, cell typing and visualization. It also shows how to align sections with different coordinate systems.

## Usage

Start with spatial RNA counts, protein intensities, an annotated single-cell RNA reference and a list of protein markers for each cell type. Choose the fitting mode based on the spatial relationship between the assays.

| Spatial relationship | How to run CellWeaver |
| --- | --- |
| Both assays share a coordinate system | Use `cw.prepare_data` with spot geometry or known cell-to-spot assignments, then call `cw.fit(data)`. |
| The sections need registration | Supply the original coordinates in `cw.CellWeaverData` and call `cw.fit(data, mode="alignment")`. |

## Outputs

| Result | Interpretation |
| --- | --- |
| `result.pi` | Cell-type proportions at each RNA location |
| `result.cell_probabilities` | Posterior cell-type probabilities for each imaged cell |
| `result.labels` | Index of the most likely cell type in `data.type_names` |
| `result.uncertainty_score()` | Relative uncertainty in each cell assignment |
| `result.alignment.transformed_spots` | RNA coordinates in the protein frame when fitting in alignment mode |

## Live demo

Watch CellWeaver align Visium and CODEX sections from a lung adenocarcinoma sample over 30 rounds. On the left, orange spots show estimated Visium B-cell proportions and blue points mark CODEX B cells. The right panel shows the corresponding cell-type assignments.

![Visium B-cell proportions moving into alignment with CODEX B cells over 30 rounds](demo/CellWeaver_alignment.gif)

[Explore the datasets in the CellWeaver viewer](https://cellweaver.space/)
