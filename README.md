<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="demo/cellweaver_logo_dark.svg">
    <img src="demo/cellweaver_logo.svg"
         width="308" alt="CellWeaver">
  </picture>
</p>

<p align="center">
  <strong>Cell-type mapping across spatial transcriptomics and multiplexed protein imaging</strong>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#inputs">Inputs</a> ·
  <a href="#workflows">Workflows</a> ·
  <a href="#outputs">Outputs</a>
</p>

---

One RNA spot can cover several cells, while a protein image can resolve them individually.
**CellWeaver** combines spatial RNA counts and protein measurements to estimate **cell-type proportions at each RNA location** and **cell-type probabilities for each imaged cell**. It can also align adjacent tissue sections without requiring one-to-one cell matches.

[![CellWeaver overview showing assay inputs, joint inference, cell labels, spot composition, uncertainty and applications](demo/CellWeaver_overview.png)](demo/CellWeaver_overview.png)

## Install

Use a fresh Python environment. The CPU example was tested with Python 3.12, PyTorch 2.10.0 and Pyro 1.9.2. For GPU support, install a CUDA-compatible build of PyTorch 2.10.0 first.

```bash
git clone https://github.com/YangLabHKUST/CellWeaver.git
cd CellWeaver
python -m pip install "numpy>=1.24" "scipy>=1.10" "torch==2.10.0" \
    "pyro-ppl==1.9.2" "tqdm>=4.65" "threadpoolctl>=3.1"
```

## Quick start

Start Python from the repository root and run this example on the CPU. It uses three RNA spots, six imaged cells and two cell types. Each cell has a known spot assignment. The short training schedule is for demonstration only.

```python
import numpy as np
import cellweaver as cw

common = dict(
    y=[[7, 1], [1, 8], [3, 4]],
    x=[[0., 2.], [1., 3.], [3., 1.], [6., 9.], [2., 4.], [7., 6.]],
    xi=[[0.8, 0.2], [0.2, 0.8]],
    marker_mask=[[1, 1], [1, 0]],
    type_names=["type_a", "type_b"],
    protein_names=["p", "q"],
    coordinate_units="um",
    device="cpu",
)
spot_xy = np.array([[0., 0.], [20., 0.], [10., 20.]])
cell_xy = np.array([[1., 0.], [5., 3.], [20., 1.],
                    [22., 5.], [10., 22.], [12., 18.]])
demo = cw.FitConfig(rna_steps=2, steps=4, final_fixed_steps=1,
                    eb_every=2, posterior_samples=4, seed=8)

mapped_data = cw.CellWeaverData(**common, cell_spot=[0, 0, 1, 1, 2, 2])
mapped = cw.fit(mapped_data, config=demo, verbose=False)

print(mapped.pi.shape)                  # (3, 2)
print(mapped.cell_probabilities.shape)  # (6, 2)
print(np.asarray(mapped_data.type_names)[mapped.labels])
np.testing.assert_allclose(mapped.cell_probabilities.sum(axis=1), 1, atol=1e-6)
```

The first two lines show the shapes of the spot proportions `(3, 2)` and cell probabilities `(6, 2)`. The third line lists the most likely type for each cell.

## Inputs

Let **S** denote RNA locations, **N** protein-profiled cells, **G** genes, **J** proteins and **K** reference cell types. We use *spot* for an RNA location, which can also be a bin or an individual RNA-profiled cell. The rows of the RNA and protein matrices do not need to correspond one to one.

| Input to `cw.CellWeaverData` | Shape | Values and ordering |
| --- | --- | --- |
| `y` | S × G | Raw, nonnegative integer RNA counts. Dense and supported sparse matrices are accepted. |
| `x` | N × J | Protein intensities. The default hurdle-Gamma model requires nonnegative values and at least one positive measurement per protein. |
| `xi` | K × G | Nonnegative reference RNA signatures. Match the gene order in `y`. Each gene and each type must have positive total reference mass. |
| `marker_mask` | K × J | Boolean or binary marker assignments. Match the type order in `xi` and the protein order in `x`. A 1 marks a protein as a foreground marker for that type. |

<details>
<summary>Reference normalization, AnnData and optional inputs</summary>

CellWeaver uses the supplied signatures without rescaling them. The library size for each spot (`exposure`) must match the gene set used to normalize the reference signatures. If you normalized `xi` over the genes in `y`, use the default row sums of `y`. If you normalized `xi` over all measured genes and then selected a subset, supply the original full library sizes. Keep `y` as raw counts in either case.

For AnnData workflows, `cw.prepare_reference` builds signatures from annotated single-cell RNA counts. For data already in a common coordinate frame, `cw.prepare_data` combines spatial measurements, a reference and a dictionary mapping cell types to protein markers.

| Optional input | Default | Purpose |
| --- | --- | --- |
| `type_names` | String indices starting at `"0"` | Names in reference row order |
| `gene_names`, `protein_names`, `spot_names`, `cell_names` | `None` | Unique identifiers in input order |
| `device` | CUDA if available, otherwise CPU | Choose a device explicitly with `"cpu"` or `"cuda:0"` |
| `dtype` | `torch.float32` | Floating-point precision for model parameters |
| `coordinate_units` | `None` | Records units such as `"um"` without converting coordinates |
| `provenance` | `{}` | Records preprocessing choices, such as protein scaling or gene selection |

</details>

## Workflows

The quick start uses known spot assignments. To try all four workflows, run the remaining examples in order in the same Python session. The prediction example uses the preceding fits.

<details>
<summary>1. Use known spot assignments</summary>

When every protein-profiled cell has an assigned RNA spot, pass one zero-based spot index per cell in `cell_spot`. Coordinates are optional. Each cell uses the composition of its assigned spot together with its protein measurements.

See the [quick start](#quick-start) for a complete example.

The default call `cw.fit(mapped_data)` uses RNA warmup followed by joint training. Use `rna_steps=0` to include both assays from the first training step. To exclude RNA observations from initialization and fitting, use `observation_mode="protein_only"`. This option still requires valid RNA fields and a fixed cell-to-spot mapping.

</details>

<details>
<summary>2. Annotate cells inside and outside capture spots</summary>

Use `-1` for cells outside RNA capture spots. Supply both coordinate arrays in the same tissue frame and a positive `outside_bandwidth` in the same units. In this example, the second and fourth cells are outside.

```python
outside_data = cw.CellWeaverData(
    **common, cell_spot=[0, -1, 1, -1, 2, 2],
    spot_xy=spot_xy, cell_xy=cell_xy,
)
outside = cw.fit(outside_data, config=demo, outside_bandwidth=10., verbose=False)
print(outside.cell_mixtures[[1, 3]])
```

Covered cells keep their assigned spot compositions. For each outside cell, the array-based example above weights all spots by their distance to the cell. With bandwidth h, the normalized weights W and spatial mixtures τ are

```text
W[i, s] = softmax over s of (−‖cell_xy[i] − spot_xy[s]‖² / (2h²))
τ       = W @ π
```

Here π is the S × K matrix of spot compositions. Each row of τ gives the local cell-type mixture before applying that cell's protein likelihood. Outside cells still contribute protein evidence during training. This workflow leaves the coordinates fixed.

</details>

<details>
<summary>3. Align tissue sections and annotate cells</summary>

For unregistered sections, pass the original RNA positions in `spot_xy` (S × 2) and the protein-cell positions in `cell_xy` (N × 2). Convert both to the same physical units first. For example, when aligning Xenium to CODEX, use Xenium as the RNA source and CODEX as the target frame.

The example below shifts the RNA coordinates to create a separate source frame. It uses a small search grid and a frozen warmup posterior for a short CPU run.

```python
alignment_data = cw.CellWeaverData(
    **common, spot_xy=spot_xy + [40., -15.], cell_xy=cell_xy,
)
search = cw.AlignmentConfig(
    warmup_steps=2, joint_warmup_steps=2,
    angles=2, translation_grid=(0.,), search_reflections=False,
    coarse_steps=0, evaluation_draws=2,
    h_start=20., h_end=15.,
    refine_rounds=2, refine_steps=2, geometry_steps=1, final_steps=2,
)
aligned = cw.fit(alignment_data, mode="alignment", config=demo,
                 alignment=search, verbose=False)

rna_in_protein_frame = aligned.alignment.transformed_spots
print(rna_in_protein_frame.shape)  # (3, 2)
print([row["elbo"] for row in aligned.alignment.coarse_history])
```

CellWeaver transforms RNA positions, then uses spatial mixtures for every protein-profiled cell. Alignment ignores `cell_spot`. It estimates rotation and translation and can search over reflections. It does not estimate scale or nonrigid deformation. The resulting transform places the sections in a common frame without assuming that individual cells correspond across slices.

### Default alignment settings

The following defaults apply to `cw.fit(data, mode="alignment")` with the hurdle-Gamma protein model. `AlignmentConfig` controls phase lengths independently of the annotation budget in `FitConfig.steps`.

| Stage | Default | What happens |
| --- | --- | --- |
| Shared warmup | 3,000 RNA steps, then 500 joint steps | Each protein cell initially uses the mean composition across spots. |
| Coarse grid | 12 rotations × 3 horizontal shifts × 3 vertical shifts × 2 orientations | Score 216 placements. Shifts are −10%, 0 or +10% of the target extent on each axis. Set `search_reflections=False` for 108 placements. |
| Candidate fitting | `coarse_steps=50` | Each placement starts from the same warmup state and receives 50 temporary variational updates. |
| Candidate scoring | `evaluation_draws=4` | Estimate the evidence lower bound (ELBO) using common random draws and select the highest finite score. |
| Spatial smoothing | `h_start=500.`, `h_end=50.`, `neighbors=None` | Decrease the bandwidth geometrically during refinement. All RNA locations contribute by default. |
| Refinement | `refine_rounds=100`, `refine_steps=1000` | Each round updates the posterior at fixed geometry, then updates geometry at a fixed posterior. |
| Geometry | `geometry_optimizer="lbfgs"`, `geometry_steps=1`, `geometry_draws=0` | Evaluate the protein loss per cell at the current posterior means. Positive draw counts enable Monte Carlo estimation. |
| Final fit | `final_steps=200` | Update the posterior with geometry and empirical-Bayes priors fixed. |

**Frozen coarse search.** Set `coarse_steps=0` to score each placement with the shared posterior. Each candidate then records zero variational and empirical-Bayes (EB) updates. The warmup retains its own EB history. Set `warmup_checkpoint="warmup.pt"` in `AlignmentConfig` to save the shared state before scoring.

**Refinement.** With hurdle-Gamma, refinement keeps the selected transform and resumes the shared posterior. Candidate-specific updates are discarded. With Gaussian proteins, alignment uses a single 500-step warmup by default and continues from the winning candidate's posterior. The default refinement budget is 100,000 posterior updates. Reducing `refine_rounds` reduces the number of geometry updates as well.

**Diagnostics.** Inspect `aligned.alignment.coarse_history` for candidate ELBOs and `aligned.alignment.refinement_history` for round-by-round transformations. Geometry losses measure the protein objective and cannot be compared directly with ELBOs. When applying the transform to other RNA coordinates in the original frame, use `aligned.alignment.transform(xy)` to preserve the fitted centers and reflection.

</details>

<details>
<summary>4. Predict cell types for additional cells without refitting</summary>

Use `cw.predict_cells` with the original data and its fitted result. Supply new protein measurements in the same column order and on the same scale. Each call returns an M × K NumPy array for M new cells and leaves the fit unchanged.

```python
new_x = np.array([[1., 2.], [5., 1.]])
new_xy = np.array([[3., 1.], [19., 2.]])

# Known memberships in the original spot order
p_known = cw.predict_cells(mapped_data, mapped, x=new_x, cell_spot=[0, 1])

# Outside cells in the shared coordinate frame
p_outside = cw.predict_cells(outside_data, outside, x=new_x, cell_xy=new_xy)

# New cells in the protein frame after alignment
p_aligned = cw.predict_cells(alignment_data, aligned, x=new_x, cell_xy=new_xy)
print(np.asarray(alignment_data.type_names)[p_aligned.argmax(axis=1)])
```

For outside queries, the bandwidth defaults to the fitted `outside_bandwidth`. For aligned queries, CellWeaver applies the saved transformation once and uses the final fitted bandwidth. Keep `alignment_data.spot_xy` in its original RNA frame to avoid applying the transformation twice.

Prediction defaults to `num_draws=64` and `seed=2718`. To match a fit's posterior sampling settings, pass its posterior sample count and `result.metadata["posterior_seed"]` explicitly.

</details>

## Outputs

Both annotation and alignment fits return a `cw.CellWeaverResult`. Predictions from `cw.predict_cells` return a probability matrix.

| Field | Shape or meaning |
| --- | --- |
| `pi` or `pi_mean` | S × K posterior mean cell-type proportions at RNA locations |
| `cell_mixtures` | N × K spatial mixtures before each cell's protein likelihood is applied |
| `cell_probabilities` | N × K posterior cell-type probabilities combining spatial and protein evidence |
| `labels` | N indices of the highest-probability types in `data.type_names` order |
| `mu` | K × J protein means, conditional on positive observations for hurdle-Gamma |
| `alignment` | Fitted transformation and search histories, or `None` for fixed annotation |
| `posterior`, `history`, `metadata` | Posterior summaries, training losses, configuration and input provenance |
| `fit_state` | Variational parameters, prior parameters and optimizer state |
| `uncertainty_score()` | Relative uncertainty for each cell assignment |

<details>
<summary>Save and reload an aligned model</summary>

Save the full result to retain the spatial transformation for later prediction.

```python
aligned.save("cellweaver_result.pt")
restored = cw.CellWeaverResult.load("cellweaver_result.pt", alignment_data)
p_restored = cw.predict_cells(alignment_data, restored, x=new_x, cell_xy=new_xy)
np.testing.assert_allclose(p_restored, p_aligned, atol=1e-6)
uncertainty = restored.uncertainty_score()
```

Keep the original measurements, axis order, marker assignments, precision and mapping with the checkpoint. A standalone `FitState` does not contain the full alignment result. Record the Git commit alongside each analysis to distinguish code revisions that share a version number.

</details>

<details>
<summary>Fitting defaults and hardware</summary>

| Standard RNA and protein annotation | Default |
| --- | --- |
| RNA warmup | 3,000 steps at learning rate 0.005 |
| Joint training | 9,000 steps at learning rate 0.002, full batch |
| Empirical Bayes | First update after joint step 1, then every 200 steps. Priors stay fixed for the last 100 joint steps. |
| Posterior summaries | 50 draws, fit seed 2026, posterior seed 2126 |

Set `cw.FitConfig(eb_every=0)` to freeze priors. Check `mapped.metadata["training_config"]` for the effective schedule. With `training_backend="auto"`, eligible annotation runs use CUDA Graph. Other runs use Pyro. The optional Triton RNA kernel is specific to CUDA Graph annotation.

Alignment uses Pyro and native PyTorch spatial operations. With `spatial_backend="auto"`, compatible CUDA runs can use memory-efficient scaled dot-product attention (SDPA) for the full Gaussian mixture. Other runs use chunked distances. Check `aligned.fit_state.metadata["alignment_optimization"]` for the spatial backend and whether frozen scores used the cache.

For large RNA panels, `rna_chunk_size=4096` limits the number of RNA locations processed together. Sparse input storage alone does not eliminate dense rate calculations. Smaller chunks can reduce peak memory use.

</details>

<details>
<summary>Model assumptions and interpretation</summary>

CellWeaver models RNA counts with a Poisson likelihood and a Dirichlet prior on each spot's composition. By default, annotation uses observed within-spot cell counts to set this prior. Alignment uses a uniform prior unless independent counts or explicit concentrations are supplied.

The default hurdle-Gamma model separates detection from positive protein intensity. For signed protein measurements, set `protein_likelihood="gaussian"`. The marker matrix identifies which cell types can have elevated expression for each protein. An all-zero marker column contributes a shared background across types.

CellWeaver estimates spot compositions jointly from both assays. Thus `cell_mixtures` can reflect protein information even before the individual cell's likelihood is applied. The default uncertainty score compares each cell's posterior to the mean composition across spots. It is a relative measure and does not estimate a calibrated probability of misclassification.

Normalized Gaussian weights still sum to one far from the observed tissue. Inspect the transformed coordinates and tissue overlap before interpreting edge cells. Missing reference types, ambiguous markers and partial overlap can affect both registration and annotation.

</details>
