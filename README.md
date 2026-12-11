# MPC-HMoE experimental code

## Environment

The reported experiments used Ubuntu 22.04, Python 3.12, PyTorch 2.3.0 and CUDA 12.1. Install the matching CUDA-enabled PyTorch and torchvision builds, and the dependencies in `requirements.txt`. Other dependency versions were not recorded in the supplied files; the requirements file is not a complete environment lock. Keep the modules and configuration files in this directory to preserve direct imports.

## Files

| File | Function |
|---|---|
| `ablation.py` | Independent fresh-training entry for the 12 experiment variants, using frozen task-specific YAML parameters. |
| `ablation_utils.py` | Expert calibration, gates, routing and model-state utilities. |
| `MPC_HMOE.py` | Hierarchical classification heads, prototype banks and neighborhood scoring. |
| `model.py` | Backbone and classifier components. |
| `train.py` | A1, A2 and B training stages. |
| `eval.py` | Classification and open-set evaluation. |
| `data.py` | Hierarchy, class splits, transforms and data loading. |
| `utils.py` | Seeds, replay, losses, metrics and utilities. |
| `save_plot_resources.py` | Native plot-resource export and validation-only Fine-TPE search; no figure rendering. |
| `paper_figs_all_11_one_command.py` | Offline rendering of Figures 2–12. |
| `cifar100_lt_images_Split.py` | CIFAR-100-HLT construction. |
| `CUB-200-2011-HLT.py` | CUB-200-HLT construction. |
| `malnet-images-tiny_Split.py` | MalNet-Images-Tiny preparation. |
| `cifar100_lt.yaml`, `cub128_lt.yaml`, `malnet_tiny.yaml` | Original numerical configurations and frozen T0–T5 parameter sets. |

## Data preparation

Use the supplied dataset construction scripts with paths appropriate to your machine. The expected structure is `train/`, `val/`, `test/`, each containing coarse/fine class subdirectories. Prepare datasets in a working copy; the MalNet script can delete fine classes not shared by all three splits. Use trusted source archives and observe dataset licenses. The original path constants and dataset construction logic are preserved.

## Fresh-training experiments

Each `ablation.py` invocation initializes its own model and proceeds through the incremental tasks. A1 and A2 restore the best state selected within the current run; Phase B is executed where enabled, with its own validation-selected state. Phase C builds and saves new KNN reference assets. Task-to-task model continuity, replay, model-state restoration, checkpoint saving and in-memory reference caching are retained. No existing experiment checkpoint, previous A-stage cache or external KNN asset is loaded by this entry point. The existing ImageNet initialization configuration (`pretrained: 1`) is unchanged; `--pretrained 0` disables it if random initialization is intentionally desired, which differs from the reported setting.

Run from this directory, using separate output directories:

```bash
CONFIG=malnet_tiny.yaml
DATA=/path/to/prepared/malnet-images-tiny
python -u ablation.py --config "$CONFIG" --data_path "$DATA" --ablation full --seed 42 --save_dir ./runs/full_seed42
python -u ablation.py --config "$CONFIG" --data_path "$DATA" --ablation baseline_hmoe --seed 42 --save_dir ./runs/baseline_hmoe_seed42
```

The supported variants are `baseline`, `baseline_mpc`, `baseline_hmoe`, `full`, `full_no_bd_loss`, `full_no_pseudo_dynamic`, `full_no_gate1`, `full_no_gate2`, `full_no_A`, `full_no_B`, `full_no_knn` and `full_no_hier_consistency`. Use `--seed 123` or `--seed 2024` with separate output directories as appropriate. The YAML parameter sets are applied as supplied; no search is performed in `ablation.py`. The five values are ordered as density-gate sign, danger-gate sign, density-gate strength, lower pseudo-OOD percentile and upper pseudo-ID percentile.

Independent training of inference ablations is an alternative execution mode to the reported shared-checkpoint protocol. It must not be assumed to reproduce the same weights or reported statistics without a numerical regression check. The original experiment results are not replaced by new measurements in this code archive.

## Validation search and native resource export

The renamed `save_plot_resources.py` preserves the original model-dependent evaluation, validation-only Fine-TPE selection and resource-export implementation. It can read previously trained models for resource generation. Reuse options are intentionally retained here (and in shared state utilities), not in the fresh-training entry point. It does not render figures. Use the original checkpoint and data paths where possible; existing validation reports are checked for compatibility.

```bash
FULL=./runs/full_seed42
BASELINE=./runs/baseline_seed42
python -u save_plot_resources.py --config "$CONFIG" --data_path "$DATA" --ablation full --seed 42 --reuse_s3_dir "$FULL" --save_dir ./runs/full_seed42_plot_export --plot_export_data 1 --plot_capture_stage_features 1 --tpe_trials 2000 --search_seed 42 --search_objective joint
python -u save_plot_resources.py --config "$CONFIG" --data_path "$DATA" --ablation baseline --seed 42 --reuse_s3_dir "$BASELINE" --save_dir ./runs/baseline_seed42_plot_export --plot_export_data 1 --plot_capture_stage_features 0
```

For compatible pre-existing six-task validation reports, supply `--full_params_dir /path/to/full_report_root` to the resource exporter. The old `--figures_only` and `--integrated_plots` options have been removed. Use `--help` for the available resource and search arguments. The original CUB/CIFAR preset pipeline (`--reuse_to_plot_pipeline 1`) now stops after Baseline and Full resource export. The MalNet workflow uses the explicit commands above. Use working copies of checkpoint directories if cache writes are undesirable.

## Offline figure generation

```bash
python -u paper_figs_all_11_one_command.py --config "$CONFIG" --data_path "$DATA" --seed 42 --save_dir ./runs/full_seed42_plot_export --reuse_s3_dir "$FULL" --plot_baseline_dir ./runs/baseline_seed42_plot_export --plot_rmatrix_baseline_dirs ./runs/baseline_seed42,./runs/baseline_seed123,./runs/baseline_seed2024 --plot_rmatrix_full_dirs ./runs/full_seed42,./runs/full_seed123,./runs/full_seed2024 --plot_dataset_paths /path/to/malnet-images-tiny,/path/to/CUB-Order-Family-HLT-128,/path/to/cifar100_seed42_lt_images --plot_dataset_names MalNet-Images-Tiny,CUB-200-HLT,CIFAR-100-HLT --plot_output_dir ./paper_figures
```

Use the actual stage-feature resources, validation reports and paired seed directories. Inspect the output manifest and supply any missing native resources; the figure program does not fabricate missing inputs. Figure 1 is not generated by this program.

## Scope

The archive includes the supplied implementation and configurations, not raw datasets, model checkpoints, original validation reports, native plotting resources or the external comparison-method implementations. It therefore does not independently reproduce all reported comparison experiments. Full GPU training and numerical equivalence to the reported results require verification with the actual datasets and original experiment environment.
