# Reproduce the MIMIR results

Run from the root of the source checkout after installing MIMIR as described
in the main README. Registration uses a CUDA GPU and requires access to UNI.
Scoring saved transforms runs on CPU. Keep data, weights, caches and results
outside this checkout. The commands below use Bash.

## Public datasets

* [Kartasalo et al., mouse prostate and liver](https://etsin.fairdata.fi/dataset/c76335fa-cdcf-4ddc-ab1c-1882bad82861)
  ([persistent identifier](https://urn.fi/urn:nbn:fi:csc-kata20170705131652639702)).
  Set KART to the extracted Data_to_IDA directory with prostate/001.tif through
  260.tif, liver/001.tif through 047.tif and the two
  fiducialcoordinates_{organ}_observer1.txt files. Keep the original pixel
  coordinates and resolution (0.46 µm/px).
* [ANHIR data](https://anhir.grand-challenge.org/Data/). Obtain the medium
  images and public landmarks through the challenge. Set ANHIR to the directory
  with dataset_medium.csv and the relative paths listed in that file. The 230
  rows labelled training have public target landmarks and are used for testing.
  For independent checks see the [challenge metrics](https://anhir.grand-challenge.org/Performance_Metrics/)
  and [BIRL evaluation code](https://github.com/Borda/BIRL).
* [Lin et al., CRC1 H&E stack](https://www.cycif.org/data/HTA-CRCATLAS-1/crc01-he-overview)
  and [file manifest](https://github.com/labsyspharm/CRC_atlas_2022/blob/main/README.md).
  CRC1 was used for checkpoint selection. Set CRC to the directory with
  WD-76845-NNN.ome.tif at 0.325 µm/px. Use the 22 H&E sections with these IDs.

      001 006 013 019 024 028 033 038 043 048 053
      058 063 068 073 077 083 085 090 096 101 105

## Main results

Set the four paths below. The example uses checkpoint names from [rkinakhuc3m/mimir](https://huggingface.co/rkinakhuc3m/mimir) and requires the corresponding files on the Hub. For local
weights, pass the corresponding folder with config.json and model.safetensors
to --model and optionally pass --uni /path/to/pytorch_model.bin.

```bash
KART=/data/Data_to_IDA
CRC=/data/CRC1-ZStack
ANHIR=/data/anhir
OUT=/results/mimir

python -m reproduce prostate "$KART" --out "$OUT/mimir_stable"
python -m reproduce liver "$KART" --out "$OUT/mimir_stable"
python -m reproduce crc1 "$CRC" --out "$OUT/mimir_stable"
python -m reproduce anhir "$ANHIR" --out "$OUT/mimir_stable"
python -m reproduce anhir "$ANHIR" --model mimir_stable_crossstain --out "$OUT/mimir_stable_crossstain"
python -m reproduce.tables "$OUT" > "$OUT/tables.tex"
```

Each command writes a dataset directory inside its experiment directory.
It saves each link as an NPZ, then computes results.json. Repeat the command
to resume or rescore. Use fresh directories if image contents or weights
change. An optional --tokens directory can be shared across runs with the
same slides and UNI weights. It stores dense embeddings and can be large.
Stack scoring holds the section maps in RAM.

The tables command emits LaTeX fragments for the computed rows of Tables
III to VI. Published comparison values are external to these runs. Missing
datasets appear as omitted rows or dashes. Table III scales relative errors
by 1000. Table VI averages a metric only if every included seed has that metric.

## How to check the output

* ANHIR uses the diagonal from each challenge row. The median of pair
  medians is about 0.0024 (223 pairs improved over affine) and 0.0022 after
  cross-stain fine-tuning. The output also includes per-tissue metrics.
* Stack scores use the fixed anchor grids in grids.py. The prior has weight
  100 in grid units on each dataset. The general-purpose reconstruction API
  chooses a grid from the slide and rescales the weight with spacing.
* Table IV uses all 1,036 prostate correspondences. Without the prior the
  expected TRE and accumulated TRE are 13.5 and 107.0 µm. With the prior
  they are 13.6 and 189.0 µm. Liver TRE with the prior is 62.2 µm.
* Tables V and VI use the 1,031 prostate correspondences covered by the
  reference VALIS run. The shared field excludes five points outside those
  maps. MIMIR uses 40 extra grid cells on each side. The accumulated errors
  on this subset are 102.8 and 189.2 µm. Median stack anisotropy drops from
  1.57 to 1.16. Link shape change in percent is 100 times (link_aniso minus 1).
* CRC1 measures optical-density correlation on shared tissue on an 8 µm
  render grid. The expected median over 21 links is 0.514.

## Ablations

Each invocation below covers the four datasets. Use the same input paths
as above. The main run already gives the no-prior row. The checkpoint
configuration selects the token sampling strategy.

```bash
run_all() {
    local run="$1"
    shift
    python -m reproduce prostate "$KART" --out "$OUT/$run" "$@" &&
    python -m reproduce liver "$KART" --out "$OUT/$run" "$@" &&
    python -m reproduce crc1 "$CRC" --out "$OUT/$run" "$@" &&
    python -m reproduce anhir "$ANHIR" --out "$OUT/$run" "$@"
}
run_all one_way --one-way
run_all global_only --global-only
for model in ablation/{final_recipe_seed1,no_swapped_roles_seed{0,1},no_regularisers_seed{0,1,2},quadrant_sampling_seed{0,2},no_locality_bias_seed0}; do
    run_all "$model" --model "$model" || break
done
python -m reproduce.tables "$OUT" > "$OUT/tables.tex"
```

The paper excludes seeds that stalled on synthetic validation. Reproducing
the training diagnostics would require training data outside this release.

## Optional VALIS comparison

The MIMIR scores run independently of VALIS. For the baseline, first prepare
2 µm/px PNGs in the MIMIR environment. Run the second command in a separate
environment with VALIS 1.2 and its dependencies. Use the MIMIR environment
again for the third command. Replace prostate with liver or crc1 and select
the matching input directory for other stacks.

```bash
python -m reproduce.valis_maps prostate "$KART" "$OUT/baseline" --prepare
CUDA_VISIBLE_DEVICES="" python -m reproduce.valis_maps prostate "$KART" "$OUT/baseline"
python -m reproduce prostate "$KART" --out "$OUT/mimir_stable" --valis "$OUT/baseline/prostate/volume_maps.npz"
```

The baseline uses the ordered brightfield series and default VALIS settings.
The shared subset is fixed to the paper's reference coverage. Check n_common
when comparing a new baseline run, since its coverage may differ.
