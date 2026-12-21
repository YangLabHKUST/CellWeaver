# CellWeaver quick start

Use spatial RNA counts and multiplexed protein measurements to estimate cell-type proportions at RNA locations and annotate individual imaged cells. This guide starts with your own data. To try the workflow without downloading a tissue dataset, run the [CPU notebook](quickstart.ipynb).

## Preprocessing

### Required inputs

After [installation](../README.md#install), start Python in the CellWeaver repository root. The examples read three AnnData files from `data/`. Change the directory and field names to match your files.

| File | Measurements in `X` | Additional fields |
| --- | --- | --- |
| `rna.h5ad` | Raw counts, one row per RNA spot, bin or cell | Gene names in `var_names` and coordinates in `obsm["spatial"]` |
| `protein.h5ad` | Nonnegative protein intensities, one row per imaged cell | Protein names in `var_names`, coordinates in `obsm["spatial"]` and marker lists in `uns["markers"]` |
| `reference.h5ad` | Raw single-cell RNA counts | Gene names in `var_names` and cell-type labels in `obs["celltype"]` |

Use unique row and feature names within each file. Match gene identifiers across the RNA assays. For the examples below, convert both coordinate arrays to micrometres before fitting. Each array has one pair of coordinates per observation, in row order.

```python
from pathlib import Path

import anndata as ad
import cellweaver as cw

folder = Path("data")
rna = ad.read_h5ad(folder / "rna.h5ad")
protein = ad.read_h5ad(folder / "protein.h5ad")
sc = ad.read_h5ad(folder / "reference.h5ad")
```

### Reference signatures and protein markers

If an RNA object holds normalized expression in `X`, first copy the raw count layer into `X`, for example `rna.X = rna.layers["counts"].copy()`. Apply the same check to the single-cell reference.

```python
ref = cw.prepare_reference(
    sc, celltype_ref_col="celltype", gene_universe=rna.var_names
)
markers = protein.uns["markers"]
```

CellWeaver selects genes shared by both RNA assays. Each row of `ref.xi` describes one cell type over `ref.gene_names`. If you already have a CellWeaver reference, use `ref = cw.ReferenceData.load(folder / "reference.npz")` in place of reading and preparing `sc`.

The marker dictionary maps reference labels to measured protein names. For example, `{"T cell": ["CD3"], "B cell": ["CD20"]}` describes a two-type panel. Use the exact labels in `ref.type_names` and names in `protein.var_names`. Supply an empty list for a type with no specific marker.

### Prepare both assays

Use the same call for annotation and alignment. CellWeaver selects the RNA genes in reference order, computes the library size over those genes, builds the protein marker mask and reads both coordinate arrays. The two sections can still have different origins and orientations.

```python
prepared = cw.prepare_data(rna, protein, ref, markers)
```

## Choose how to use the coordinates

Choose **one** branch. For registered assays, `cw.construct_mapping` returns a new object with fixed spatial weights. You can reuse `prepared` to try other settings. For unregistered sections, skip mapping and fit the alignment directly.

### A. Registered circular spots

For a registered Visium and CODEX pair, provide the capture radius and a bandwidth for cells between spots. Here the spot diameter is 55 µm. The 50 µm bandwidth is an example for this spatial scale.

```python
data = cw.construct_mapping(prepared, spot_radius=27.5, bandwidth=50)
mode = "annotation"
```

### B. Registered bins or known assignments

For a registered Visium HD grid or a known cell-to-spot mapping, supply one integer per protein cell. Each value indexes a row of `rna` starting at zero. Use `-1` for cells outside spots. Recompute the indices if you filter or reorder the RNA observations.

```python
data = cw.construct_mapping(
    prepared,
    cell_spot=protein.obs["spot_index"].to_numpy(),
    bandwidth=50,
)
mode = "annotation"
```

This example keeps the same 50 µm bandwidth as the circular-spot example so you can compare both mappings on the same data. For a finer grid, choose a bandwidth suited to its spacing. With the default coverage of 0.95, the search radius is about 2.45 times the bandwidth. An 8 µm bandwidth therefore covers only about 19.6 µm. Each assigned cell must lie within this radius of its assigned spot, and an unassigned cell needs at least one spot within range. Check coordinate units, spot indices and tissue overlap before increasing the bandwidth.

For either registered workflow, save a mapping with `data.spatial_mapping.save("mapping.npz")`. To reuse it, call `data = cw.construct_mapping(prepared, spatial_mapping=cw.SpatialMapping.load("mapping.npz"))`. The observation names, row order, coordinates and units must match.

### C. Unregistered tissue sections

For adjacent RNA and CODEX sections, use the original coordinates in a common physical unit. CellWeaver estimates a rigid transformation from the RNA frame to the protein frame during fitting.

```python
data = prepared
mode = "alignment"
```

## Run CellWeaver

Run the same call after any one branch. The selected mode determines whether CellWeaver keeps the spatial mapping fixed or estimates it during fitting.

```python
result = cw.fit(data, mode=mode, verbose=False)
```

For alignment, check the transformed RNA positions against tissue boundaries and shared marker patterns before interpreting cell labels. A good tissue overlay can still contain regions covered by only one assay.

## Save and interpret results

The cell-type columns follow `ref.type_names`. Store them with the original observation IDs so each row stays linked to its spatial measurement.

```python
import pandas as pd

rna.obsm["cell_type_proportions"] = pd.DataFrame(
    result.pi, index=rna.obs_names, columns=ref.type_names
)
protein.obsm["cell_type_probabilities"] = pd.DataFrame(
    result.cell_probabilities, index=protein.obs_names, columns=ref.type_names
)
protein.obs["cell_type"] = [ref.type_names[i] for i in result.labels]
protein.obs["uncertainty"] = result.uncertainty_score()
if mode == "alignment":
    rna.obsm["spatial_aligned"] = result.alignment.transformed_spots

out = Path("results") / mode
out.mkdir(parents=True, exist_ok=True)
rna.write_h5ad(out / "rna_cellweaver.h5ad")
protein.write_h5ad(out / "protein_cellweaver.h5ad")
```

| Output | What to inspect |
| --- | --- |
| `rna_cellweaver.h5ad` | Cell-type proportions for each RNA location. Alignment also adds transformed coordinates in `obsm["spatial_aligned"]` and preserves the original positions. |
| `protein_cellweaver.h5ad` | Posterior probabilities, the most likely label and a relative uncertainty score for each cell. The score does not measure the probability of a wrong label. |

Both registered workflows write to `results/annotation/`. Use a different folder for each experiment you want to keep.
