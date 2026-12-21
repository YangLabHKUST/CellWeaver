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
  <a href="#the-viewer">Viewer</a>
</p>

---

**CellWeaver** integrates spatial transcriptomics and multiplexed protein imaging to estimate **cell-type proportions at each RNA location** and **cell-type probabilities for each imaged cell**. It can also align adjacent tissue sections without requiring one-to-one cell matches.

[![CellWeaver overview showing assay inputs, joint inference, cell labels, spot composition, uncertainty and applications](demo/CellWeaver_overview.png)](demo/CellWeaver_overview.png)

## Live demo

![Visium B-cell proportions moving into alignment with CODEX B cells over 30 rounds](demo/CellWeaver_alignment.gif)

Watch CellWeaver align Visium and CODEX sections from a lung adenocarcinoma sample over 30 rounds. On the left, orange spots show estimated Visium B-cell proportions and blue points mark CODEX B cells. The right panel shows the corresponding cell-type assignments.

## Install

Run the following commands in a fresh Python 3.12 environment. For GPU acceleration, install a CUDA-compatible build of PyTorch 2.10.0 first.

```bash
git clone https://github.com/YangLabHKUST/CellWeaver.git
cd CellWeaver
python -m pip install "torch==2.10.0" "pyro-ppl==1.9.2" "anndata>=0.10" "scanpy>=1.10" \
    "numpy>=1.24" "scipy>=1.10" "tqdm>=4.65" "threadpoolctl>=3.1"
```

## Tutorials

- [**Quick start with CellWeaver**](tutorials/quickstart.ipynb) · Run a simulated tissue example on CPU or load your own AnnData files. Estimate cell-type proportions, annotate cells and plot the results.
- [**Visium and CODEX integration**](tutorials/quickstart_visium_codex.ipynb) · Start from Space Ranger output and a table of segmented CODEX cells. Align adjacent sections or use an existing registration to annotate cells.

## Usage

Both workflows start with the same inputs. The [usage guide](tutorials/usage.md) shows how to load the two assays, prepare the single-cell RNA reference and define protein markers. Use the same physical units for both coordinate arrays.

```python
import cellweaver as cw

data = cw.prepare_data(rna, protein, reference, markers)
```

Choose one of the following workflows.

**Alignment.** If the sections have different coordinate frames, CellWeaver estimates a rigid transform from the RNA frame to the protein frame during fitting.

```python
result = cw.fit(data, mode="alignment")
```

**Annotation.** If the assays are already registered, construct a fixed mapping before fitting. This example uses a 27.5 µm spot radius and a 50 µm bandwidth for cells outside the spots.

```python
mapped = cw.construct_mapping(data, spot_radius=27.5, bandwidth=50)
result = cw.fit(mapped, mode="annotation")
```

For known assignments, replace `spot_radius=27.5` with `cell_spot=protein.obs["spot_index"].to_numpy()`. Use zero-based RNA row indices and `-1` for cells outside spots.

## Outputs

| Result | Interpretation |
| --- | --- |
| `result.pi` | Cell-type proportions at each RNA location |
| `result.cell_probabilities` | Posterior cell-type probabilities for each imaged cell |
| `result.labels` | Index of the most likely cell type in `data.type_names` |
| `result.uncertainty_score()` | Relative uncertainty in each cell assignment |
| `result.alignment.transformed_spots` | RNA coordinates in the protein frame when fitting in alignment mode |

## The viewer

[Open the CellWeaver viewer](https://cellweaver.space/) to explore six aligned sections from a colorectal cancer sample. Rotate the 3D stack or select a cell type to highlight it across Visium HD, CosMx 6K, Xenium 5K and three CODEX sections.

[![The CellWeaver viewer shows six aligned tissue sections stacked in 3D and colored by cell type.](demo/CellWeaver_viewer.png)](https://cellweaver.space/)
