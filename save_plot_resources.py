import os, sys, json, argparse, warnings, subprocess
import contextlib
import gc
from io import StringIO
from collections import defaultdict

import numpy as np
import torch
import torch.optim as optim

import glob, csv, shutil

from data import (get_transforms, build_loader, _Concat,
                  scan_hier_classes, HierImageFolder,
                  build_experiment_split_hier,
                  build_experiment_split_hier_v2,
                  save_hier_meta)
from model import Backbone
from MPC_HMOE import (MultiTaskHierarchicalHeads, HierBanks,
                      compute_hier_means, _discover_hier_sats,
                      run_ms_knn_eval, compute_sat_budget)
from utils import (set_seed, make_grad_scaler, set_amp_dtype,
                   ClassBalancedReplayBuffer,
                   run_phase_c_knn,
                   compute_incremental_metrics,
                   _print_phase_metrics,
                   _build_best_cls,
                   _auroc_safe, _aupr_in_safe, _au_oscr,
                   compute_fpr_at_tpr)

from ablation_utils import (
    GROUP_PROTOTYPE, GROUP_CONSISTENCY, GROUP_DISTANCE, ALL_8,
    _extract_feats_np_for_hmoe, hmoe_router,
    _density_gate,
    build_pseudo_ood, eval_expert_on_pseudo,
    learn_tearing_and_weights, select_amp_on_val,
    _backbone_state_dict, _load_backbone_state_dict,
    _banks_state_dict, _load_banks_state_dict,
    _heads_state_dict, _load_heads_state_dict,
    _load_a_checkpoint, _save_a_checkpoint,
    _s3_ckpt_path, _s3_knn_assets_path,
    _print_reuse_strategy,
    _make_scheduler, _config_a1, _config_a2,
    _print_diag_within_known_coarse, _pick_best_inc,
    _softmax_np, _rank_norm,
    compute_kcuf_signals, _extract_hier_logits_np,
    build_base_weights_softmax_class, build_base_weights_uniform,
)
from train import train_a1_epoch, train_a2_epoch, train_b_epoch
from eval import eval_nma_only, eval_four_paths

ABLATION_SPECS = {
    'full': {
        'sspc_level': 3, 'enable_hmoe': True,
        'routing_mode': 'dual_and_gate', 'dist_gate_mode': 'g_s',
        'class_gate_mode': 'danger',
        'desc': 'Full: pseudo-OOD base weights + two instance gates'},
    'baseline': {
        'sspc_level': 0, 'enable_hmoe': False,
        'routing_mode': 'original',
        'desc': 'Baseline: without MPC hierarchy enhancement and HMOE fusion'},
    'baseline_mpc': {
        'sspc_level': 3, 'enable_hmoe': False,
        'routing_mode': 'original',
        'desc': 'Baseline + MPC: MPC hierarchy enhancement without HMOE fusion'},
    'baseline_hmoe': {
        'sspc_level': 0, 'enable_hmoe': True,
        'routing_mode': 'dual_and_gate',
        'dist_gate_mode': 'g_s', 'class_gate_mode': 'danger',
        'desc': 'Baseline + HMOE: HMOE fusion without MPC hierarchy enhancement'},
    'full_no_bd_loss': {
        'sspc_level': 3, 'enable_hmoe': True,
        'routing_mode': 'dual_and_gate', 'dist_gate_mode': 'g_s',
        'class_gate_mode': 'danger',
        'lambda_boundary': 0.0,
        'desc': 'Full-no-BDloss: retrain Full with boundary loss disabled'},
    'full_no_pseudo_dynamic': {
        'sspc_level': 3, 'enable_hmoe': True,
        'routing_mode': 'dual_and_gate', 'dist_gate_mode': 'g_s',
        'class_gate_mode': 'danger',
        'fixed_class_weights': 'uniform', 'disable_signal_learning': True,
        'desc': 'No pseudo-OOD learning: uniform expert weights; fixed legacy Danger coefficients (1:0.5:0.5); gates retained'},
    'full_no_gate1': {
        'sspc_level': 3, 'enable_hmoe': True,
        'routing_mode': 'dual_and_gate', 'dist_gate_mode': 'none',
        'class_gate_mode': 'danger',
        'desc': 'Full-no-Gate1: disable Density gate only'},
    'full_no_gate2': {
        'sspc_level': 3, 'enable_hmoe': True,
        'routing_mode': 'dual_and_gate', 'dist_gate_mode': 'g_s',
        'class_gate_mode': 'none',
        'desc': 'Full-no-Gate2: disable Danger gate only'},
    'full_no_A': {
        'sspc_level': 3, 'enable_hmoe': True,
        'routing_mode': 'dual_and_gate', 'dist_gate_mode': 'g_s',
        'class_gate_mode': 'danger',
        'exclude_experts': ['A_coarse', 'A_fine'],
        'desc': 'Full-no-A: remove A-path experts from HMOE expert pool'},
    'full_no_B': {
        'sspc_level': 3, 'enable_hmoe': True,
        'routing_mode': 'dual_and_gate', 'dist_gate_mode': 'g_s',
        'class_gate_mode': 'danger',
        'exclude_experts': ['B_coarse', 'B_fine'],
        'desc': 'Full-no-B: remove B-path experts from HMOE expert pool'},
    'full_no_knn': {
        'sspc_level': 3, 'enable_hmoe': True,
        'routing_mode': 'dual_and_gate', 'dist_gate_mode': 'g_s',
        'class_gate_mode': 'danger',
        'exclude_experts': list(GROUP_DISTANCE),
        'desc': 'Full-no-KNN: remove KNN expert group'},
    'full_no_hier_consistency': {
        'sspc_level': 3, 'enable_hmoe': True,
        'routing_mode': 'dual_and_gate', 'dist_gate_mode': 'g_s',
        'class_gate_mode': 'danger',
        'exclude_experts': list(GROUP_CONSISTENCY),
        'desc': 'Full-no-hier-consistency: remove hierarchy-consistency expert group'},
}

DATASET_DISPLAY_NAMES = {
    'cifar100_hlt': 'CIFAR-100-HLT',
    'cub200_hlt': 'CUB-200-HLT',
    'malnet_images_tiny': 'MalNet-Images-Tiny',
}
DATASET_PROTOCOL_DESCRIPTIONS = {
    'cifar100_hlt': 'Study-specific bi-level long-tailed sampling of CIFAR-100.',
    'cub200_hlt': 'Study-specific Order-Family hierarchy and long-tailed sampling of CUB-200-2011.',
    'malnet_images_tiny': 'Original hierarchical long-tailed dataset; this study filters classes shared by train, validation and test.',
}

ARGUMENT_ALIASES = {
    'density_gate_sign': 'dist_gate_sign',
    'danger_gate_sign': 'class_gate_sign',
    'density_gate_coefficient': 'dist_gate_strength',
    'pseudo_ood_lower_pct': 'low_pct',
    'pseudo_id_upper_pct': 'high_pct',
    'plot_dataset_roots': 'plot_dataset_paths',
    'plot_dataset_display_names': 'plot_dataset_names',
}

def _resolve_dataset_identity(value):
    import re
    normalized = re.sub(r'[^a-z0-9]', '', str(value).lower())
    if 'cifar100' in normalized:
        return 'cifar100_hlt'
    if 'malnet' in normalized:
        return 'malnet_images_tiny'
    if 'cub200' in normalized or 'cub128' in normalized or 'cubhlt' in normalized or 'cuborderfamily' in normalized or normalized == 'cub':
        return 'cub200_hlt'

    if any(re.fullmatch(r'cub(?:[-_]?128)?', part, re.I) for part in re.split(r'[/\\]', str(value))):
        return 'cub200_hlt'
    return None

def _dataset_descriptor(value):
    dataset_id = _resolve_dataset_identity(value)
    return {
        'dataset_id': dataset_id,
        'display_name': DATASET_DISPLAY_NAMES.get(dataset_id, os.path.basename(os.path.normpath(str(value)))),
        'protocol_description': DATASET_PROTOCOL_DESCRIPTIONS.get(dataset_id, ''),
    }

def _academic_parameters(parameters):
    if parameters is None:
        return None
    names = {'dist_gate_sign': 'density_gate_sign', 'class_gate_sign': 'danger_gate_sign',
             'dist_gate_strength': 'density_gate_coefficient', 'low_pct': 'pseudo_ood_lower_pct',
             'high_pct': 'pseudo_id_upper_pct'}
    return {names.get(key, key): value for key, value in parameters.items()}

def parse_args():
    """Parse command-line options for the experiment."""
    p = argparse.ArgumentParser(
        'MPC-HMoE validation search and plot resource export',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    g_cfg = p.add_argument_group('Config')
    g_cfg.add_argument('--config', type=str, default='')

    g_ab = p.add_argument_group('Ablation')
    g_ab.add_argument(
        '--ablation', type=str, default='full',
        choices=sorted(ABLATION_SPECS.keys()))

    g_reuse = p.add_argument_group('Reuse')
    g_reuse.add_argument('--a_cache_dir', type=str, default='')
    g_reuse.add_argument('--reuse_s3_dir', type=str, default='')
    g_reuse.add_argument('--full_params_dir', type=str, default='',
                         help='Full run directory with fine_tpe/taskN/taskN_fine_tpe_best.json; required for other HMoE modes')

    g_data = p.add_argument_group('Data / Split')
    g_data.add_argument('--data_path', type=str,
                        default='/root/autodl-tmp/datasets/cifar100_seed42_lt_images')
    g_data.add_argument('--save_dir', type=str, default='./oslt_cil_hier1')
    g_data.add_argument('--exp_mode', type=str, default='open_lt_cil',
                        choices=['open_lt_cil', 'open_lt_cls', 'lt_cil'])
    g_data.add_argument('--num_unknown', type=int, default=20)
    g_data.add_argument('--num_incremental_base', type=int, default=30)
    g_data.add_argument('--num_incremental_tasks', type=int, default=5)
    g_data.add_argument('--use_mixed_protocol', type=int, default=1, choices=[0, 1])
    g_data.add_argument('--n_fully_unknown_coarse', type=int, default=2)

    g_model = p.add_argument_group('Model')
    g_model.add_argument('--arch', type=str, default='resnet18',
                         choices=['resnet18', 'resnet50'])
    g_model.add_argument('--img_size', type=int, default=32)
    g_model.add_argument('--pretrained', type=int, default=1, choices=[0, 1])
    g_model.add_argument('--classifier_scale_init', type=float, default=16.0)

    g_rt = p.add_argument_group('Runtime')
    g_rt.add_argument('--device', type=str, default='cuda:0')
    g_rt.add_argument('--batch_size', type=int, default=256)
    g_rt.add_argument('--eval_batch_size', type=int, default=256)
    g_rt.add_argument('--num_workers', type=int, default=8)
    g_rt.add_argument('--prefetch_factor', type=int, default=6)
    g_rt.add_argument('--amp', type=int, default=1, choices=[0, 1])
    g_rt.add_argument('--amp_dtype', type=str, default='bf16', choices=['fp16', 'bf16'])
    g_rt.add_argument('--torch_compile', type=int, default=1, choices=[0, 1])
    g_rt.add_argument('--cudnn_benchmark', type=int, default=1, choices=[-1, 0, 1])
    g_rt.add_argument('--fast_aug', type=int, default=1, choices=[0, 1])
    g_rt.add_argument('--seed', type=int, default=42)
    g_rt.add_argument('--deterministic', type=int, default=0, choices=[0, 1])
    g_rt.add_argument('--channels_last', type=int, default=1, choices=[0, 1])
    g_rt.add_argument('--log_curve', type=int, default=0, choices=[0, 1])

    g_sched = p.add_argument_group('Training Schedule')
    g_sched.add_argument('--phase_a_epochs', type=int, default=1)
    g_sched.add_argument('--phase_b_epochs', type=int, default=1)
    g_sched.add_argument('--patience_a', type=int, default=100)
    g_sched.add_argument('--patience_b', type=int, default=200)
    g_sched.add_argument('--val_every_a', type=int, default=1)
    g_sched.add_argument('--warmup_epochs', type=int, default=5)
    g_sched.add_argument('--phase_alr_min', type=float, default=8e-3)
    g_sched.add_argument('--phase_blr_min', type=float, default=8e-3)

    g_opt = p.add_argument_group('Optimizer / Loss')
    g_opt.add_argument('--lr', type=float, default=0.01)
    g_opt.add_argument('--head_lr_mult', type=float, default=5.0)
    g_opt.add_argument('--momentum', type=float, default=0.9)
    g_opt.add_argument('--weight_decay', type=float, default=5e-4)
    g_opt.add_argument('--grad_clip', type=float, default=5.0)
    g_opt.add_argument('--coarse_loss_w', type=float, default=1.0)
    g_opt.add_argument('--tau', type=float, default=0.3)
    g_opt.add_argument('--lambda_boundary', type=float, default=0.1)
    g_opt.add_argument('--boundary_margin', type=float, default=0.6)
    g_opt.add_argument('--proto_infonce_normalize_scale', type=int, default=1, choices=[0, 1])

    g_buf = p.add_argument_group('Replay Buffer')
    g_buf.add_argument('--buffer_per_class', type=int, default=200)
    g_buf.add_argument('--replay_ratio', type=float, default=0.8)

    g_bank = p.add_argument_group('Prototype Banks')
    g_bank.add_argument('--max_sat', type=int, default=12)
    g_bank.add_argument('--star_ema_momentum', type=float, default=0.97)
    g_bank.add_argument('--star_min_count', type=int, default=3)
    g_bank.add_argument('--sat_min_assign', type=int, default=1)
    g_bank.add_argument('--cluster_eps', type=float, default=0.4)
    g_bank.add_argument('--min_cluster_size', type=int, default=10)
    g_bank.add_argument('--sat_decay', type=float, default=0.97)
    g_bank.add_argument('--sat_refresh_every', type=int, default=20)
    g_bank.add_argument('--sat_head_ratio', type=float, default=0.33)
    g_bank.add_argument('--sat_tail_ratio', type=float, default=0.33)
    g_bank.add_argument('--sat_head_budget', type=int, default=2)
    g_bank.add_argument('--sat_medium_budget', type=int, default=None)

    g_os = p.add_argument_group('Open-Set Evaluation')
    g_os.add_argument('--proto_energy_T', type=float, default=0.3)
    g_os.add_argument('--band_split', type=str, default='0.33,0.66')
    g_os.add_argument('--consist_T', type=float, default=0.5)
    g_os.add_argument('--knn_k_list', type=str, default='1')
    g_os.add_argument('--knn_batch_size', type=int, default=4096)
    g_os.add_argument('--knn_threshold_alpha', type=float, default=0.05)
    g_os.add_argument('--knn_max_per_class', type=int, default=100)
    g_os.add_argument('--knn_max_total', type=int, default=20000)
    g_os.add_argument('--evt_u_quantile', type=float, default=0.90)
    g_os.add_argument('--hmoe_k_neighbors', type=int, default=10)
    g_os.add_argument('--hmoe_alpha', type=float, default=2.0)
    g_os.add_argument('--hmoe_beta', type=float, default=3.0)
    g_os.add_argument('--hmoe_tau', type=float, default=0.8)
    g_os.add_argument('--hmoe_gamma', type=float, default=5.0)
    g_os.add_argument('--hmoe_tau_c', type=float, default=0.5)
    g_os.add_argument('--T_class', type=float, default=0.1)
    g_os.add_argument('--pseudo_ood_lower_pct', '--low_pct', dest='low_pct', type=float, default=20)
    g_os.add_argument('--pseudo_id_upper_pct', '--high_pct', dest='high_pct', type=float, default=20)
    g_os.add_argument('--amp_list', type=str, default='10,20,30,50,100,200')

    g_os.add_argument('--density_gate_sign', '--dist_gate_sign', dest='dist_gate_sign', type=int, choices=[-1, 1], default=1)
    g_os.add_argument('--danger_gate_sign', '--class_gate_sign', dest='class_gate_sign', type=int, choices=[-1, 1], default=1)
    g_os.add_argument('--density_gate_coefficient', '--dist_gate_strength', dest='dist_gate_strength', type=float, default=1.0)

    g_ms = p.add_argument_group('MS-KNN')
    g_ms.add_argument('--ms_knn_scales', type=str, default='1.0,0.85,1.15')
    g_ms.add_argument('--ms_knn_hflip', type=int, default=1, choices=[0, 1])
    g_ms.add_argument('--ms_knn_k', type=int, default=20)

    g_plot = p.add_argument_group('Plot resource export')
    g_plot.add_argument('--plot_export_data', type=int, default=1, choices=[0, 1],
                        help='save arrays already computed by ablation for paper figures')
    g_plot.add_argument('--plot_stage_dir', default='', help='directory containing actual stage_features_task5.npz')
    g_plot.add_argument('--plot_baseline_dir', type=str, default='',
                        help='baseline run directory containing plot_data/task*_plot_data.npz')
    g_plot.add_argument('--plot_rmatrix_baseline_dirs', type=str, default='',
                        help='comma-separated baseline seed directories for R-matrix comparison')
    g_plot.add_argument('--plot_rmatrix_full_dirs', type=str, default='',
                        help='comma-separated full seed directories for R-matrix comparison')
    g_plot.add_argument('--plot_dataset_roots', '--plot_dataset_paths', dest='plot_dataset_paths', type=str, default='',
                        help='comma-separated dataset roots; defaults to --data_path')
    g_plot.add_argument('--plot_dataset_display_names', '--plot_dataset_names', dest='plot_dataset_names', type=str, default='',
                        help='dataset display names (CIFAR-100-HLT,CUB-200-HLT,MalNet-Images-Tiny); legacy aliases accepted')
    g_plot.add_argument('--reuse_to_plot_pipeline', type=int, default=0, choices=[0, 1],
                        help='one-command pipeline: export Baseline and Full resources from existing checkpoints')
    g_plot.add_argument('--pipeline_dataset', choices=['cub128', 'cifar100'], default='cub128',
                        help='dataset preset used only with --reuse_to_plot_pipeline 1')
    g_plot.add_argument('--plot_capture_stage_features', type=int, default=1, choices=[0, 1],
                        help='capture T5 feature snapshots at A1/A2/B when those stages run')
    g_plot.add_argument('--no_duplicate_model_assets', type=int, default=1, choices=[0, 1],
                        help='when reusing S3, do not copy checkpoints/KNN assets into the plot output directory')

    g_search = p.add_argument_group('Per-task Fine-TPE search (real validation set)')
    g_search.add_argument('--tpe_strength_min', type=float, default=0.0,
                          help='minimum nonnegative Density Gate coefficient; modulation sign is a separate categorical parameter')
    g_search.add_argument('--tpe_strength_max', type=float, default=6.0,
                          help='maximum nonnegative Density Gate coefficient (global bound <= 6; sign -1 is conditionally capped at 1)')
    g_search.add_argument('--tpe_low_pct_min', type=float, default=5.0,
                          help='minimum pseudo-OOD lower-tail percentile')
    g_search.add_argument('--tpe_low_pct_max', type=float, default=30.0,
                          help='maximum pseudo-OOD lower-tail percentile')
    g_search.add_argument('--tpe_high_pct_min', type=float, default=5.0,
                          help='minimum pseudo-ID upper-tail percentile')
    g_search.add_argument('--tpe_high_pct_max', type=float, default=30.0,
                          help='maximum pseudo-ID upper-tail percentile')
    g_search.add_argument('--search_objective', choices=['joint','mean_auroc','mean_oscr',
                          'coarse_auroc','fine_auroc','kcuf_auroc','coarse_oscr','fine_oscr','kcuf_oscr'], default='joint')
    g_search.add_argument('--tpe_trials', type=int, default=2000,
                          help='standalone Fine-TPE proposal budget; repeated candidates reuse cached evaluations')
    g_search.add_argument('--tpe_strength_step', type=float, default=0.01,
                          help='Fine-TPE nonnegative Density Gate coefficient step; coefficient itself is never signed')
    g_search.add_argument('--tpe_pct_step', type=float, default=0.5,
                          help='Fine-TPE pseudo-tail percentile lattice step over the full ranges')
    g_search.add_argument('--search_seed', type=int, default=42)

    return p.parse_args()

@torch.no_grad()
def _capture_plot_stage_features(backbone, banks, val_known_loader, device, use_amp,
                                 save_dir, task_id, stage_id, seed, max_samples=1500,
                                 include_prototypes=True):
    """Save actual stage representations and prototype metadata."""
    if val_known_loader is None:
        return
    was_training = bool(backbone.training)
    try:
        feats = _extract_feats_np_for_hmoe(backbone, val_known_loader, device, use_amp)
        if feats is None:
            return
        feats = np.asarray(feats, dtype=np.float32)
        fine_labels, coarse_labels = [], []

        for batch in val_known_loader:
            if not isinstance(batch, (tuple, list)) or len(batch) < 3:
                continue
            fine_labels.append(np.asarray(batch[1].detach().cpu() if torch.is_tensor(batch[1]) else batch[1]))
            coarse_labels.append(np.asarray(batch[2].detach().cpu() if torch.is_tensor(batch[2]) else batch[2]))
        if not fine_labels or not coarse_labels:
            return
        fine_labels = np.concatenate(fine_labels).astype(np.int64)
        coarse_labels = np.concatenate(coarse_labels).astype(np.int64)
        n = min(len(feats), len(fine_labels), len(coarse_labels))
        feats, fine_labels, coarse_labels = feats[:n], fine_labels[:n], coarse_labels[:n]
        sample_ids = _loader_plot_ids(val_known_loader, n)
        if n > int(max_samples):
            idx = np.random.RandomState(int(seed) + int(task_id) * 101).choice(
                n, int(max_samples), replace=False)
            idx.sort()
            feats, fine_labels, coarse_labels = feats[idx], fine_labels[idx], coarse_labels[idx]
            if sample_ids is not None: sample_ids = sample_ids[idx]

        def _bank_arrays(bank):
            try:
                p, c = bank.get_all_prototypes()
                p = p.detach().cpu().numpy() if torch.is_tensor(p) else np.asarray(p)
                c = c.detach().cpu().numpy() if torch.is_tensor(c) else np.asarray(c)
                if p.ndim != 2:
                    p = np.empty((0, feats.shape[1]), dtype=np.float32)
                return np.asarray(p, dtype=np.float32), np.asarray(c, dtype=np.int64).reshape(-1)
            except Exception:
                return np.empty((0, feats.shape[1]), dtype=np.float32), np.empty((0,), dtype=np.int64)

        if include_prototypes:
            cp, cpc = _bank_arrays(banks.coarse_bank)
            fp, fpc = _bank_arrays(banks.flat_fine_bank)
        else:
            cp = np.empty((0, feats.shape[1]), dtype=np.float32)
            cpc = np.empty((0,), dtype=np.int64)
            fp = np.empty((0, feats.shape[1]), dtype=np.float32)
            fpc = np.empty((0,), dtype=np.int64)
        path = os.path.join(save_dir, f'stage_features_task{task_id}.npz')
        payload = {}
        if os.path.isfile(path):
            try:
                old = np.load(path, allow_pickle=False)
                payload = {k: old[k] for k in old.files}
                old.close()
            except Exception:
                payload = {}
        payload.update({
            f'stage{stage_id}_feats': feats,
            f'stage{stage_id}_labels': fine_labels,
            f'stage{stage_id}_labels_fine': fine_labels,
            f'stage{stage_id}_labels_coarse': coarse_labels,
            f'stage{stage_id}_protos': fp,
            f'stage{stage_id}_proto_cls': fpc,
            f'stage{stage_id}_coarse_protos': cp,
            f'stage{stage_id}_coarse_proto_cls': cpc,
        })
        if sample_ids is not None: payload[f'stage{stage_id}_sample_id'] = sample_ids
        else: payload.pop(f'stage{stage_id}_sample_id',None)
        if include_prototypes:
            types = _bank_plot_types(banks.flat_fine_bank, fp, fpc)
            if types is not None: payload[f'stage{stage_id}_proto_type'] = types
            else: payload.pop(f'stage{stage_id}_proto_type',None)
        os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(path, **payload)
        print(f'  [plot-stage] saved stage{stage_id} T{task_id}: {len(feats)} features -> {path}')
    except Exception as exc:
        print(f'  [plot-stage][warn] T{task_id} stage{stage_id} capture skipped: {exc}')
    finally:
        if was_training:
            backbone.train()

def _save_native_plot_data(args, task_id, scores_pack, vp_known, fused_test,
                           context, meta_context):
    """Export native task scores, labels, features and fusion resources."""
    if not bool(getattr(args, 'plot_export_data', 1)):
        return
    if not isinstance(scores_pack, dict) or not scores_pack:
        print(f'  [plot-export][skip] T{task_id}: eval_four_paths returned no _scores')
        return
    pdir = os.path.join(args.save_dir, 'plot_data')
    os.makedirs(pdir, exist_ok=True)
    payload = {'task_id': np.asarray([int(task_id)], dtype=np.int64)}

    def _put(prefix, mapping):
        if not isinstance(mapping, dict):
            return
        for key, value in mapping.items():
            if value is None:
                continue
            try:
                if torch.is_tensor(value):
                    value = value.detach().cpu().numpy()
                arr = np.asarray(value)
                if arr.dtype == object:
                    continue
                if arr.dtype.kind not in 'biufcSU':
                    continue
                payload[prefix + str(key)] = arr
            except Exception:
                continue

    _put('test__', scores_pack)
    _put('val__', vp_known)
    labels = scores_pack.get('labels_fine')
    if labels is not None:
        ids = _loader_plot_ids(meta_context.get('test_loader'), len(labels))
        if ids is not None: payload['sample_id'] = ids

    for key in ('coarse_is_known','fine_is_known','labels_coarse','labels_fine',
                'pred_B_coarse','pred_B_fine','feats_np','coarse_np',
                'seen_coarse_set','seen_fine_set'):
        value = scores_pack.get(key)
        if value is not None:
            try:
                arr = np.asarray(value)
                if arr.dtype != object:
                    payload[key] = arr
            except Exception:
                pass
    if fused_test is not None:
        payload['fused_score'] = np.asarray(fused_test, dtype=np.float64)

    for key in ('dist_gate', 'class_gate', 'danger_comb', 'g_s_test', 'matrix_norm',
                'matrix_val', 'instance_w', 'rank_cons', 'rank_fe', 'rank_sc',
                'train_density_raw', 'g_s_relative'):
        value = context.get(key)
        if value is not None:
            try:
                arr = np.asarray(value)
                if arr.dtype != object:
                    payload[key] = arr
            except Exception:
                pass

    aliases = {
        'rank_cons_test': 'rank_cons', 'rank_fe_test': 'rank_fe',
        'rank_sc_test': 'rank_sc', 'logits_c_val': 'logits_c_val_sig',
        'logits_f_val': 'logits_f_val_sig', 'logits_c_test': 'logits_c_test',
        'logits_f_test': 'logits_f_test', 'global_to_coarse': 'global_to_coarse',
        'matrix_norm': 'matrix_norm', 'dist_gate': 'dist_gate',
        'class_gate': 'class_gate', 'g_s_test': 'g_s_test',
    }
    for dst, src in aliases.items():
        value = context.get(src)
        if value is not None:
            try:
                arr = np.asarray(value)
                if arr.dtype != object:
                    payload[dst] = arr
            except Exception:
                pass

    class_to_idx = meta_context.get('class_to_idx', {})
    class_counts = meta_context.get('class_counts', {})
    num_known = int(meta_context.get('num_known', 0))
    count_vec = np.zeros(max(0, num_known), dtype=np.int64)
    for name, idx in class_to_idx.items():
        if 0 <= int(idx) < len(count_vec):
            count_vec[int(idx)] = int(class_counts.get(name, 0))
    payload['class_counts'] = count_vec

    banks = meta_context.get('banks')
    if banks is not None:
        for key, bank in (('coarse', getattr(banks, 'coarse_bank', None)),
                          ('fine', getattr(banks, 'flat_fine_bank', None))):
            if bank is None:
                continue
            try:
                pp, cc = bank.get_all_prototypes()
                pp = pp.detach().cpu().numpy() if torch.is_tensor(pp) else np.asarray(pp)
                cc = cc.detach().cpu().numpy() if torch.is_tensor(cc) else np.asarray(cc)
                payload[f'{key}_protos'] = np.asarray(pp, dtype=np.float32)
                payload[f'{key}_proto_cls'] = np.asarray(cc, dtype=np.int64).reshape(-1)
                types = _bank_plot_types(bank, pp, cc)
                if types is not None: payload[f'{key}_proto_type'] = types
            except Exception as exc:
                print(f'  [plot-export][warn] {key} prototypes unavailable: {exc}')

    npz_path = os.path.join(pdir, f'task{task_id}_plot_data.npz')
    np.savez_compressed(npz_path, **payload)
    route = meta_context.get('route_info') or {}
    meta = {
        'task_id': int(task_id), 'seed': int(args.seed),
        'ablation': str(args.ablation),
        'dataset': _dataset_descriptor(args.data_path),
        'routing_mode': str(route.get('routing_mode', 'original')),
        'routes': list(route.get('routes', [])),
        'base_weights': route.get('base_weights', {}),
        'expert_pseudo_ood_aucs': route.get('expert_pseudo_ood_aucs', {}),
        'signal_weights': route.get('signal_weights', {}),
        'signal_pseudo_ood_aucs': route.get('signal_pseudo_ood_aucs', {}),
        'dist_gate_mode': route.get('dist_gate_mode'),
        'class_gate_mode': route.get('class_gate_mode'),
        'dist_gate_sign': int(route.get('dist_gate_sign', getattr(args, 'dist_gate_sign', 1))),
        'class_gate_sign': int(route.get('class_gate_sign', getattr(args, 'class_gate_sign', 1))),
        'dist_gate_strength': float(route.get('dist_gate_strength', getattr(args, 'dist_gate_strength', 0.0))),
        'low_pct': float(getattr(args, 'low_pct', 20)),
        'high_pct': float(getattr(args, 'high_pct', 20)),
        'num_known': int(meta_context.get('num_known', 0)),
        'num_coarse': int(meta_context.get('num_coarse', 0)),
        'disable_dynamic_gates': bool(route.get('disable_dynamic_gates', False)),
        'danger_variant': str(route.get('danger_variant', 'full')),
        'seen_coarse_set': [int(x) for x in (scores_pack.get('seen_coarse_set').tolist() if isinstance(scores_pack.get('seen_coarse_set'), np.ndarray) else list(scores_pack.get('seen_coarse_set') or []))],
        'seen_fine_set': [int(x) for x in (scores_pack.get('seen_fine_set').tolist() if isinstance(scores_pack.get('seen_fine_set'), np.ndarray) else list(scores_pack.get('seen_fine_set') or []))],
        'class_to_idx': {str(k): int(v) for k, v in class_to_idx.items()},
        'coarse_names': list(meta_context.get('coarse_names', [])),
        'fine_names': list(meta_context.get('fine_names', [])),
        'class_counts': {str(k): int(v) for k, v in class_counts.items()},
        'sensitivity_ready': bool(
            route.get('routing_mode') == 'dual_and_gate'
            and all(k in payload for k in ('matrix_norm','dist_gate','class_gate','g_s_test',
                'rank_cons_test','rank_fe_test','rank_sc_test','logits_c_val','logits_f_val',
                'logits_c_test','logits_f_test','global_to_coarse'))
            and all(k in payload for k in ('val__' + r for r in route.get('routes', [])))
        ),
    }
    with open(os.path.join(pdir, f'task{task_id}_plot_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f'  [plot-export] T{task_id} exact ablation arrays saved: {npz_path}')

def main():
    """Run the configured experiment or resource-export workflow."""
    args = parse_args()

    if getattr(args, 'config', ''):
        import yaml
        with open(args.config, 'r') as f:
            cfg = yaml.safe_load(f) or {}
        cli_set = set()
        for a in sys.argv[1:]:
            if a.startswith('--'):
                name = a[2:].split('=')[0]
                cli_set.add(ARGUMENT_ALIASES.get(name, name))
        SECTIONS = ['ablation', 'dataset', 'model', 'runtime',
                    'schedule', 'optim', 'replay', 'banks',
                    'openset', 'ms_knn']
        applied = 0
        for sec in SECTIONS:
            sub = cfg.get(sec) or {}
            if not isinstance(sub, dict):
                continue
            for k, v in sub.items():
                k = ARGUMENT_ALIASES.get(k, k)
                if v is None: continue
                if not hasattr(args, k): continue
                if k in cli_set: continue
                if k == 'save_dir' and (v == '' or v is None): continue
                setattr(args, k, v); applied += 1
        print(f'[Config] 已加载 {args.config}，覆盖 {applied} 个参数')

    if bool(args.reuse_to_plot_pipeline):
        _run_reuse_to_plot_pipeline(args.pipeline_dataset)
        return

    ab_name = str(args.ablation).strip()
    if ab_name not in ABLATION_SPECS:
        raise ValueError(f'未知消融: {ab_name}')
    ab_spec = ABLATION_SPECS[ab_name]
    sspc_level = int(ab_spec['sspc_level'])
    enable_hmoe = ab_spec.get('enable_hmoe', True)
    ab_desc = ab_spec['desc']

    routing_mode = ab_spec.get('routing_mode', 'original')
    density_gate_mode = ab_spec.get('dist_gate_mode', 'danger')
    danger_gate_mode = ab_spec.get('class_gate_mode', 'danger')
    if not (0.0 <= args.dist_gate_strength <= 6.0):
        raise ValueError('--dist_gate_strength must be between 0 and 6')
    if int(args.dist_gate_sign) == -1 and args.dist_gate_strength > 1.0:
        raise ValueError('Negative Density Gate sign requires strength <= 1 to prevent negative weights')
    if not (0 < args.low_pct < 100 and 0 < args.high_pct < 100 and args.low_pct + args.high_pct < 100):
        raise ValueError('Pseudo-OOD tail percentages must be positive and sum to less than 100')
    density_gate_sign = int(args.dist_gate_sign)
    danger_gate_sign = int(args.class_gate_sign)
    density_gate_coefficient = args.dist_gate_strength
    use_scheme_s3 = (routing_mode == 'dual_and_gate')

    retrain_b = ab_spec.get('retrain_b', False)
    exclude_experts = list(ab_spec.get('exclude_experts', []))
    disable_density_gate = bool(ab_spec.get('disable_density_gate', False))
    force_amp_zero = bool(ab_spec.get('force_amp_zero', False))
    fixed_class_weights = ab_spec.get('fixed_class_weights', None)
    danger_variant = ab_spec.get('danger_variant', 'full')
    disable_dynamic_gates = bool(ab_spec.get('disable_dynamic_gates', False))
    disable_signal_learning = bool(ab_spec.get('disable_signal_learning', False))

    if 'A_coarse' in exclude_experts and 'B_coarse' in exclude_experts:
        raise ValueError('不能同时排除 A 和 B 路径')

    if 'lambda_boundary' in ab_spec:
        args.lambda_boundary = ab_spec['lambda_boundary']
    if 'sat_refresh_every' in ab_spec:
        args.sat_refresh_every = ab_spec['sat_refresh_every']

    use_phase_b = (sspc_level >= 1)
    use_satellites = (sspc_level >= 2)
    use_dbscan_refresh = (sspc_level >= 3)
    use_hmoe_fusion = enable_hmoe
    if (use_hmoe_fusion and args.exp_mode in ('open_lt_cil', 'open_lt_cls')
            and ab_name != 'full' and not args.full_params_dir):
        raise ValueError('Other HMoE ablations require --full_params_dir (same dataset/seed Full validation results)')
    initial_fine_tpe_params = {k: getattr(args, k) for k in
        ('dist_gate_sign', 'class_gate_sign', 'dist_gate_strength', 'low_pct', 'high_pct')}

    if not use_dbscan_refresh:
        args.sat_refresh_every = 0

    INFERENCE_ABLATION_NAMES = {
        'full', 'full_no_pseudo_dynamic', 'full_no_gate1', 'full_no_gate2',
        'full_no_A', 'full_no_B', 'full_no_knn',
        'full_no_hier_consistency'}
    REUSE_S3_OPTIONAL_NAMES = {'baseline', 'baseline_mpc', 'baseline_hmoe', 'full_no_bd_loss'}
    TRAINING_ABLATION_NAMES = {'baseline', 'baseline_mpc', 'baseline_hmoe', 'full_no_bd_loss'}
    SKIP_FEAT_CACHE_ABLATIONS = {"baseline_hmoe", "full_no_bd_loss"}
    inference_ablation = ab_name in INFERENCE_ABLATION_NAMES
    reuse_s3_optional = ab_name in REUSE_S3_OPTIONAL_NAMES
    training_ablation = ab_name in TRAINING_ABLATION_NAMES

    a_cache_dir = args.a_cache_dir if args.a_cache_dir else None
    reuse_s3_dir = args.reuse_s3_dir if args.reuse_s3_dir else None

    if inference_ablation:
        if not reuse_s3_dir:
            raise ValueError(f'{ab_name} 是基于同一 S3 模型的推理消融，必须提供 --reuse_s3_dir；禁止重新训练')
        reuse_s3_active = True
    elif reuse_s3_optional and reuse_s3_dir:
        reuse_s3_active = True
        print(f'[复用] {ab_name} 复用 S3 {reuse_s3_dir}')
    else:
        reuse_s3_active = False

    if reuse_s3_active and reuse_s3_dir:
        if not os.path.isdir(reuse_s3_dir):
            raise FileNotFoundError(f'--reuse_s3_dir 不存在: {reuse_s3_dir}')

    print('=' * 78)
    print(f'[Ablation] mode = {ab_name}  ({ab_desc})')
    print(f'[Ablation] SSPC level       = {sspc_level}')
    print(f'[Ablation] Phase B 启用     = {use_phase_b}')
    print(f'[Ablation] HMOE 8 路融合     = {use_hmoe_fusion}')
    if use_scheme_s3:
        print(f'[S3] density_gate={density_gate_mode}, danger_gate={danger_gate_mode}')
    if exclude_experts:
        print(f'[Ablation] 排除专家         = {exclude_experts}')
    print('=' * 78)

    try:
        band_split_tuple = tuple(
            float(x.strip()) for x in str(args.band_split).split(',') if x.strip())
        assert len(band_split_tuple) == 2
    except Exception as e:
        raise ValueError(f'--band_split 解析失败: {args.band_split}')

    if args.amp_dtype == 'bf16':
        set_amp_dtype(torch.bfloat16)
    else:
        set_amp_dtype(torch.float16)

    if args.deterministic:
        benchmark = False
    elif args.cudnn_benchmark == 1:
        benchmark = True
    else:
        benchmark = False

    set_seed(args.seed, deterministic=bool(args.deterministic), benchmark=benchmark)
    os.makedirs(args.save_dir, exist_ok=True)
    if a_cache_dir:
        os.makedirs(a_cache_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    use_amp = bool(args.amp) and device.type == 'cuda'
    use_scaler = use_amp and (args.amp_dtype != 'bf16')
    scaler = make_grad_scaler(enabled=use_scaler) if use_scaler else None
    rng = np.random.RandomState(args.seed)

    feat_cache_dir = None
    if reuse_s3_dir:

        if ab_name in SKIP_FEAT_CACHE_ABLATIONS:
            print(f'[feat_cache] ablation={ab_name} 跳过KNN特征缓存，不创建feat_cache目录')
            feat_cache_dir = None
        else:
            feat_cache_dir = os.path.join(reuse_s3_dir, 'feat_cache')
            os.makedirs(feat_cache_dir, exist_ok=True)
            print(f'[feat_cache] 目录 = {feat_cache_dir}')
    else:
        print(f'[feat_cache] 未启用（无 --reuse_s3_dir）')

    cache_imgs = args.img_size <= 128
    fast_aug = bool(args.fast_aug)
    use_channels_last = bool(args.channels_last)
    show_openset = args.exp_mode in ('open_lt_cls', 'open_lt_cil')
    show_incremental = args.exp_mode in ('lt_cil', 'open_lt_cil')
    is_single_openset_task = (args.exp_mode == 'open_lt_cls')

    (coarse_names, fine_names, fine_to_coarse, coarse_to_fines,
     class_counts, fine_to_coarse_idx, fine_to_local_fine_idx,
     coarse_start_offsets) = scan_hier_classes(args.data_path, 'train')
    num_coarse = len(coarse_names)

    protocol_meta = None
    if args.use_mixed_protocol and args.exp_mode in ('open_lt_cil', 'open_lt_cls'):
        base, inc_tasks, unknown_classes, protocol_meta = \
            build_experiment_split_hier_v2(
                fine_names, class_counts, args.exp_mode,
                num_unknown=args.num_unknown,
                num_base=args.num_incremental_base,
                num_incremental_tasks=args.num_incremental_tasks,
                fine_to_coarse=fine_to_coarse,
                coarse_to_fines=coarse_to_fines,
                n_fully_unknown_coarse=args.n_fully_unknown_coarse)
    else:
        base, inc_tasks, unknown_classes = build_experiment_split_hier(
            fine_names, class_counts, args.exp_mode,
            num_unknown=args.num_unknown,
            num_base=args.num_incremental_base,
            num_incremental_tasks=args.num_incremental_tasks,
            fine_to_coarse=fine_to_coarse,
            coarse_to_fines=coarse_to_fines)

    known_classes = base + [c for t in inc_tasks for c in t]
    class_to_idx = {c: i for i, c in enumerate(known_classes)}
    num_known = len(known_classes)

    save_hier_meta(
        args.save_dir, coarse_names, fine_names, fine_to_coarse,
        coarse_to_fines, fine_to_coarse_idx, fine_to_local_fine_idx,
        class_counts, coarse_start_offsets, known_classes, class_to_idx,
        protocol_meta=protocol_meta)

    idx_to_count_full = {class_to_idx[c]: int(class_counts[c]) for c in known_classes}
    coarse_idx_to_count = defaultdict(int)
    for key in fine_names:
        cid = int(fine_to_coarse_idx[key])
        coarse_idx_to_count[cid] += int(class_counts[key])
    coarse_idx_to_count = dict(coarse_idx_to_count)

    sat_budget_by_key = compute_sat_budget(
        fine_names, class_counts, max_sat=args.max_sat,
        head_ratio=args.sat_head_ratio, tail_ratio=args.sat_tail_ratio,
        head_budget=args.sat_head_budget, medium_budget=args.sat_medium_budget)
    sat_budget_per_class = {
        class_to_idx[k]: int(sat_budget_by_key.get(k, args.max_sat // 2))
        for k in known_classes
    }

    backbone = Backbone(arch=args.arch, img_size=args.img_size,
                        pretrained=bool(args.pretrained)).to(device)
    heads = MultiTaskHierarchicalHeads(
        feat_dim=backbone.feat_dim, num_coarse=num_coarse,
        fine_counts=[len(coarse_to_fines[c]) for c in coarse_names],
        scale_init=args.classifier_scale_init).to(device)
    banks = HierBanks(
        feat_dim=backbone.feat_dim, num_coarse=num_coarse,
        fine_counts=[len(coarse_to_fines[c]) for c in coarse_names],
        num_fine_flat=num_known, max_sat=args.max_sat,
        sat_budget_per_class=sat_budget_per_class).to(device)
    banks.normalize_all()

    if use_channels_last:
        backbone = backbone.to(memory_format=torch.channels_last)
        heads = heads.to(memory_format=torch.channels_last)

    if args.torch_compile:
        try:
            backbone = torch.compile(backbone, mode='max-autotune')
        except Exception as e:
            print(f'[Compile] 失败: {e}')

    global_to_coarse = torch.full((num_known,), -1, dtype=torch.long)
    global_to_local = torch.full((num_known,), -1, dtype=torch.long)
    for key, g in class_to_idx.items():
        global_to_coarse[g] = int(fine_to_coarse_idx[key])
        global_to_local[g] = int(fine_to_local_fine_idx[key])
    local_to_global = {}
    for g in range(num_known):
        cid = int(global_to_coarse[g].item())
        lid = int(global_to_local[g].item())
        if cid >= 0 and lid >= 0:
            local_to_global[(cid, lid)] = g
    global_to_coarse = global_to_coarse.to(device)
    global_to_local = global_to_local.to(device)

    train_tf = get_transforms(args.img_size, True, fast_aug=fast_aug)
    eval_tf = get_transforms(args.img_size, False)

    replay_buffer = ClassBalancedReplayBuffer(
        num_known, max_per_class=args.buffer_per_class,
        seed=args.seed) if args.buffer_per_class > 0 else None

    unk_val_ds, unk_test_ds = None, None
    if len(unknown_classes) > 0:
        unk_map = {k: -1 for k in unknown_classes}
        unk_val_ds = HierImageFolder(
            args.data_path, 'val', unknown_classes, {},
            fine_to_coarse_idx, eval_tf, unk_fine_map=unk_map,
            cache_images=cache_imgs)
        unk_test_ds = HierImageFolder(
            args.data_path, 'test', unknown_classes, {},
            fine_to_coarse_idx, eval_tf, unk_fine_map=unk_map,
            cache_images=cache_imgs)

    seen_names, seen_idx = [], []
    history = []
    tasks = [base] + inc_tasks

    ms_knn_scales = tuple(float(x.strip()) for x in args.ms_knn_scales.split(',') if x.strip())
    task_fine_global = [[class_to_idx[c] for c in t if c in class_to_idx] for t in tasks]
    task_coarse_global = []
    for t in tasks:
        cset = set()
        for c in t:
            if c in fine_to_coarse_idx:
                cset.add(int(fine_to_coarse_idx[c]))
        task_coarse_global.append(sorted(cset))

    for task_id, new_classes in enumerate(tasks):
        print('\n' + '=' * 70)
        print(f'[Task {task_id}]  new: {len(new_classes)}')

        curve_path = (os.path.join(args.save_dir, f'train_curve_task{task_id}.json')
                      if args.log_curve else None)
        curve_hist = {'A1': {'ep': [], 'total': [], 'val': []},
                      'A2': {'ep': [], 'total': [], 'val': []},
                      'B':  {'ep': [], 'total': [], 'val': []}}

        def _record_curve(phase, ep, total, val):
            h = curve_hist[phase]
            h['ep'].append(int(ep))
            h['total'].append(float(total))
            h['val'].append(None if (val is None or val != val or val == -float('inf')) else float(val))
            if curve_path:
                with open(curve_path, 'w') as f:
                    json.dump(curve_hist, f, indent=2)

        train_loader = val_loader = test_loader = None
        val_known_loader = mean_loader = analyze_loader = None
        s3_ckpt = None
        ms_knn_ref_cache = {}
        hmoe_train_feats = None
        extra_experts = {}
        four_b1 = None

        scores_pack = {}; vp_known = {}; fused_test = None
        density_gate = danger_gate = danger_comb = g_s_test = None
        matrix_norm = matrix_val = instance_w = None
        rank_cons = rank_fe = rank_sc = None
        logits_c_test = logits_f_test = None
        logits_c_val_sig = logits_f_val_sig = None
        train_density_raw = g_s_relative = None

        tear_expert = None
        best_amp = float('nan')
        cw = {}
        dw = {k: 1.0 for k in GROUP_DISTANCE}
        expert_aucs = {}
        base_weights = {}
        pseudo_label = valid = None
        val_amp_sweep = {}
        routes_hmoe = []

        train_ds = HierImageFolder(
            args.data_path, 'train', new_classes, class_to_idx,
            fine_to_coarse_idx, train_tf, cache_images=cache_imgs)
        train_loader = build_loader(
            train_ds, args.batch_size, True, args.num_workers,
            drop_last=(len(train_ds) >= args.batch_size * 2),
            seed=args.seed + task_id, prefetch_factor=args.prefetch_factor)

        heads.add_task_head(new_classes, class_to_idx,
                            fine_to_coarse_idx, fine_to_local_fine_idx,
                            device=device)
        for c in new_classes:
            seen_names.append(c); seen_idx.append(class_to_idx[c])

        val_known_ds = HierImageFolder(
            args.data_path, 'val', seen_names, class_to_idx,
            fine_to_coarse_idx, eval_tf, cache_images=cache_imgs)
        test_known_ds = HierImageFolder(
            args.data_path, 'test', seen_names, class_to_idx,
            fine_to_coarse_idx, eval_tf, cache_images=cache_imgs)

        if unk_val_ds is not None:
            val_ds = _Concat(val_known_ds, unk_val_ds)
            test_ds = _Concat(test_known_ds, unk_test_ds)
        else:
            val_ds = val_known_ds; test_ds = test_known_ds

        val_loader = build_loader(val_ds, args.eval_batch_size, False, args.num_workers,
                                   seed=args.seed + task_id, prefetch_factor=args.prefetch_factor)
        test_loader = build_loader(test_ds, args.eval_batch_size, False, args.num_workers,
                                    seed=args.seed + task_id, prefetch_factor=args.prefetch_factor)
        val_known_loader = build_loader(val_known_ds, args.eval_batch_size, False, args.num_workers,
                                         seed=args.seed + task_id, prefetch_factor=args.prefetch_factor)

        if reuse_s3_active:
            s3_path = _s3_ckpt_path(reuse_s3_dir, task_id)
            if os.path.exists(s3_path):
                print(f'\n  >>> [复用] 加载 S3 {s3_path}')
                s3_ckpt = torch.load(s3_path, map_location=device)
                _load_backbone_state_dict(backbone, s3_ckpt['backbone'])
                _load_heads_state_dict(heads, s3_ckpt['heads'])
                _load_banks_state_dict(banks, s3_ckpt['banks'])
                backbone.to(device); heads.to(device); banks.to(device)
                if use_channels_last:
                    backbone = backbone.to(memory_format=torch.channels_last)
                    heads = heads.to(memory_format=torch.channels_last)
            else:
                raise FileNotFoundError(f'[复用] 未找到 {s3_path}')

            if (args.plot_capture_stage_features and task_id == len(tasks) - 1
                    and a_cache_dir and s3_ckpt is not None):
                for _stage_id in (1, 2):
                    _stage_ckpt = os.path.join(a_cache_dir,
                        f'a{_stage_id}_seed{args.seed}_task{task_id}.pt')
                    if not os.path.isfile(_stage_ckpt):
                        continue
                    try:
                        _load_a_checkpoint(_stage_ckpt, backbone, heads, device)
                        _capture_plot_stage_features(
                            backbone, banks, val_known_loader, device, use_amp,
                            args.save_dir, task_id, _stage_id, args.seed,
                            include_prototypes=False)
                    except Exception as _stage_exc:
                        print(f'  [plot-stage][warn] reused A{_stage_id} snapshot failed: {_stage_exc}')

                _load_backbone_state_dict(backbone, s3_ckpt['backbone'])
                _load_heads_state_dict(heads, s3_ckpt['heads'])
                _load_banks_state_dict(banks, s3_ckpt['banks'])
                backbone.to(device); heads.to(device); banks.to(device)
                if use_channels_last:
                    backbone = backbone.to(memory_format=torch.channels_last)
                    heads = heads.to(memory_format=torch.channels_last)

        if s3_ckpt is None:
            a1_cache_path = (os.path.join(a_cache_dir, f'a1_seed{args.seed}_task{task_id}.pt')
                             if a_cache_dir else None)
            use_cache_a1 = (a1_cache_path is not None and os.path.exists(a1_cache_path))
            if use_cache_a1:
                print(f'\n  >>> Phase A1 [复用缓存] {a1_cache_path}')
                best_val = _load_a_checkpoint(a1_cache_path, backbone, heads, device)
                if use_channels_last:
                    backbone = backbone.to(memory_format=torch.channels_last)
                    heads = heads.to(memory_format=torch.channels_last)
            else:
                print(f'\n  >>> Phase A1 ({args.phase_a_epochs} ep)')
                _config_a1(heads, task_id)
                opt_a1 = optim.SGD([
                    {'params': [p for p in backbone.parameters() if p.requires_grad], 'lr': args.lr},
                    {'params': [p for p in heads.parameters() if p.requires_grad],
                     'lr': args.lr * args.head_lr_mult}],
                    momentum=args.momentum, weight_decay=args.weight_decay, nesterov=True)
                sched_a1 = optim.lr_scheduler.CosineAnnealingLR(
                    opt_a1, T_max=max(1, args.phase_a_epochs), eta_min=args.phase_alr_min)
                best_val = -float('inf'); best_state = None; patience = 0
                for ep in range(1, args.phase_a_epochs + 1):
                    m = train_a1_epoch(backbone, heads, train_loader, opt_a1, device, args,
                                       scaler, num_known, task_id, replay_buffer, rng, global_to_coarse)
                    sched_a1.step()
                    do_val = ((ep % args.val_every_a == 0) or ep == 1 or ep == args.phase_a_epochs)
                    if not do_val:
                        if args.log_curve: _record_curve('A1', ep, m['total'], None)
                        continue
                    v_metrics = eval_nma_only(backbone, heads, banks, val_loader, device, use_amp,
                                              seen_idx, num_known, num_coarse,
                                              global_to_coarse, global_to_local, local_to_global,
                                              use_bank=False, channels_last=use_channels_last)
                    v = v_metrics['seen_pcma']
                    if v != v: v = -float('inf')
                    if args.log_curve: _record_curve('A1', ep, m['total'], v)
                    if v > best_val:
                        best_val = v
                        best_state = {'backbone': _backbone_state_dict(backbone),
                                      'heads': _heads_state_dict(heads)}
                        patience = 0
                    else:
                        patience += 1
                        if (not is_single_openset_task and args.patience_a > 0
                                and patience >= args.patience_a):
                            break
                if best_state is not None:
                    _load_backbone_state_dict(backbone, best_state['backbone'])
                    _load_heads_state_dict(heads, best_state['heads'])
                    backbone.to(device); heads.to(device)
                    if use_channels_last:
                        backbone = backbone.to(memory_format=torch.channels_last)
                        heads = heads.to(memory_format=torch.channels_last)
                if a1_cache_path:
                    _save_a_checkpoint(a1_cache_path, backbone, heads, best_val)

        if (args.plot_capture_stage_features and task_id == len(tasks) - 1
                and s3_ckpt is None):
            _capture_plot_stage_features(backbone, banks, val_known_loader, device, use_amp,
                                         args.save_dir, task_id, 1, args.seed)

        if s3_ckpt is None:
            a2_cache_path = (os.path.join(a_cache_dir, f'a2_seed{args.seed}_task{task_id}.pt')
                             if a_cache_dir else None)
            use_cache_a2 = (a2_cache_path is not None and os.path.exists(a2_cache_path))
            if use_cache_a2:
                print(f'\n  >>> Phase A2 [复用缓存] {a2_cache_path}')
                best_val = _load_a_checkpoint(a2_cache_path, backbone, heads, device)
                if use_channels_last:
                    backbone = backbone.to(memory_format=torch.channels_last)
                    heads = heads.to(memory_format=torch.channels_last)
            else:
                print(f'\n  >>> Phase A2 ({args.phase_a_epochs} ep)')
                _config_a2(heads, task_id)
                opt_a2 = optim.SGD([
                    {'params': [p for p in backbone.parameters() if p.requires_grad], 'lr': args.lr},
                    {'params': [p for p in heads.parameters() if p.requires_grad],
                     'lr': args.lr * args.head_lr_mult}],
                    momentum=args.momentum, weight_decay=args.weight_decay, nesterov=True)
                sched_a2 = _make_scheduler(opt_a2, total_epochs=args.phase_a_epochs,
                                            warmup_epochs=args.warmup_epochs, eta_min=args.phase_alr_min)
                if sched_a2 is None:
                    sched_a2 = optim.lr_scheduler.CosineAnnealingLR(
                        opt_a2, T_max=max(1, args.phase_a_epochs), eta_min=args.phase_alr_min)
                best_val = -float('inf'); best_state = None; patience = 0
                for ep in range(1, args.phase_a_epochs + 1):
                    m = train_a2_epoch(backbone, heads, train_loader, opt_a2, device, args,
                                       scaler, num_known, task_id, replay_buffer, rng, global_to_coarse)
                    sched_a2.step()
                    do_val = ((ep % args.val_every_a == 0) or ep == 1 or ep == args.phase_a_epochs)
                    if not do_val:
                        if args.log_curve: _record_curve('A2', ep, m['total'], None)
                        continue
                    v_metrics = eval_nma_only(backbone, heads, banks, val_loader, device, use_amp,
                                              seen_idx, num_known, num_coarse,
                                              global_to_coarse, global_to_local, local_to_global,
                                              use_bank=False, channels_last=use_channels_last)
                    v = v_metrics['seen_pcma']
                    if v != v: v = -float('inf')
                    if args.log_curve: _record_curve('A2', ep, m['total'], v)
                    if v > best_val:
                        best_val = v
                        best_state = {'backbone': _backbone_state_dict(backbone),
                                      'heads': _heads_state_dict(heads)}
                        patience = 0
                    else:
                        patience += 1
                        if (not is_single_openset_task and args.patience_a > 0
                                and patience >= args.patience_a):
                            break
                if best_state is not None:
                    _load_backbone_state_dict(backbone, best_state['backbone'])
                    _load_heads_state_dict(heads, best_state['heads'])
                    backbone.to(device); heads.to(device)
                    if use_channels_last:
                        backbone = backbone.to(memory_format=torch.channels_last)
                        heads = heads.to(memory_format=torch.channels_last)
                if a2_cache_path:
                    _save_a_checkpoint(a2_cache_path, backbone, heads, best_val)

        if (args.plot_capture_stage_features and task_id == len(tasks) - 1
                and s3_ckpt is None):
            _capture_plot_stage_features(backbone, banks, val_known_loader, device, use_amp,
                                         args.save_dir, task_id, 2, args.seed)

        mean_ds = HierImageFolder(args.data_path, 'train', list(seen_names), class_to_idx,
                                   fine_to_coarse_idx, eval_tf, cache_images=cache_imgs)
        mean_loader = build_loader(mean_ds, args.eval_batch_size, False,
                                    max(2, min(args.num_workers, 4)),
                                    seed=args.seed + task_id, prefetch_factor=args.prefetch_factor)

        need_bank_init = use_phase_b and (s3_ckpt is None or retrain_b)

        if need_bank_init:
            print(f'\n  >>> Bank 初始化')
            analyze_ds = HierImageFolder(args.data_path, 'train', new_classes, class_to_idx,
                                          fine_to_coarse_idx, eval_tf, cache_images=cache_imgs)
            analyze_loader = build_loader(analyze_ds, args.batch_size, False, args.num_workers,
                                           seed=args.seed + task_id, prefetch_factor=args.prefetch_factor)
            cm, lfm, ffm = compute_hier_means(backbone, mean_loader, list(seen_names), class_to_idx,
                                              fine_to_coarse_idx, fine_to_local_fine_idx, device, use_amp)
            if use_satellites:
                sat_coarse, sat_lf, sat_ff = _discover_hier_sats(
                    backbone, analyze_loader, new_classes, class_to_idx,
                    fine_to_coarse_idx, fine_to_local_fine_idx,
                    num_coarse, device, use_amp, args)
            else:
                sat_coarse = {cid: [] for cid in range(num_coarse)}
                sat_lf = {}; sat_ff = {}
            banks.refresh_banks(
                seen_keys=list(seen_names), new_keys=new_classes,
                class_to_idx=class_to_idx, fine_to_coarse_idx=fine_to_coarse_idx,
                fine_to_local_fine_idx=fine_to_local_fine_idx,
                coarse_means=cm, local_fine_means=lfm, flat_fine_means=ffm,
                sat_coarse=sat_coarse, sat_local_fine=sat_lf,
                sat_flat_fine=sat_ff, sat_decay=args.sat_decay)

        if use_phase_b and (s3_ckpt is None or retrain_b):
            print(f'\n  >>> Phase B ({args.phase_b_epochs} ep)')
            heads.unfreeze_all()
            opt_b = optim.SGD([
                {'params': [p for p in backbone.parameters() if p.requires_grad], 'lr': args.lr},
                {'params': [p for p in heads.parameters() if p.requires_grad],
                 'lr': args.lr * args.head_lr_mult}],
                momentum=args.momentum, weight_decay=args.weight_decay, nesterov=True)
            sched_b = _make_scheduler(opt_b, total_epochs=args.phase_b_epochs,
                                       warmup_epochs=args.warmup_epochs, eta_min=args.phase_blr_min)
            if sched_b is None:
                sched_b = optim.lr_scheduler.CosineAnnealingLR(
                    opt_b, T_max=max(1, args.phase_b_epochs), eta_min=args.phase_blr_min)
            seen_idx_set = set(seen_idx)
            best_val = -float('inf'); best_state = None; patience = 0
            analyze_ds = HierImageFolder(args.data_path, 'train', new_classes, class_to_idx,
                                          fine_to_coarse_idx, eval_tf, cache_images=cache_imgs)
            analyze_loader = build_loader(analyze_ds, args.batch_size, False, args.num_workers,
                                           seed=args.seed + task_id, prefetch_factor=args.prefetch_factor)
            refresh_ctx = {'analyze_loader': analyze_loader, 'new_classes': new_classes,
                           'class_to_idx': class_to_idx, 'fine_to_coarse_idx': fine_to_coarse_idx,
                           'fine_to_local_fine_idx': fine_to_local_fine_idx, 'num_coarse': num_coarse}
            for ep in range(1, args.phase_b_epochs + 1):
                m = train_b_epoch(backbone, banks, heads, train_loader, opt_b, device, args,
                                   scaler, seen_idx_set, num_known, global_to_coarse,
                                   global_to_local, replay_buffer, rng,
                                   epoch=ep, refresh_ctx=refresh_ctx)
                sched_b.step()
                v_metrics = eval_nma_only(backbone, heads, banks, val_loader, device, use_amp,
                                          seen_idx, num_known, num_coarse,
                                          global_to_coarse, global_to_local, local_to_global,
                                          use_bank=True, channels_last=use_channels_last)
                v = v_metrics['seen_pcma']
                if v != v: v = -float('inf')
                if args.log_curve: _record_curve('B', ep, m['total'], v)
                if v > best_val:
                    best_val = v
                    best_state = {'backbone': _backbone_state_dict(backbone),
                                  'heads': _heads_state_dict(heads),
                                  'banks': _banks_state_dict(banks)}
                    patience = 0
                else:
                    patience += 1
                    if (not is_single_openset_task and args.patience_b > 0
                            and patience >= args.patience_b):
                        break
            if best_state is not None:
                _load_backbone_state_dict(backbone, best_state['backbone'])
                _load_heads_state_dict(heads, best_state['heads'])
                _load_banks_state_dict(banks, best_state['banks'])
                backbone.to(device); heads.to(device); banks.to(device)
                if use_channels_last:
                    backbone = backbone.to(memory_format=torch.channels_last)
                    heads = heads.to(memory_format=torch.channels_last)

        if args.plot_capture_stage_features and task_id == len(tasks) - 1:

            if s3_ckpt is not None and reuse_s3_dir:
                src_stage = os.path.join(reuse_s3_dir, f'stage_features_task{task_id}.npz')
                dst_stage = os.path.join(args.save_dir, f'stage_features_task{task_id}.npz')
                if os.path.isfile(src_stage) and not os.path.isfile(dst_stage):
                    try: shutil.copy2(src_stage, dst_stage)
                    except Exception as _copy_exc: print(f'  [plot-stage][warn] copy old stages failed: {_copy_exc}')
            _capture_plot_stage_features(backbone, banks, val_known_loader, device, use_amp,
                                         args.save_dir, task_id, 3, args.seed)

        phase_c_log_path = os.path.join(args.save_dir, f'phase_c_msknn_log_task{task_id}.txt')
        knn_assets_path = os.path.join(args.save_dir, f'knn_assets_task{task_id}.pth')

        if reuse_s3_active:
            reuse_knn_path = _s3_knn_assets_path(reuse_s3_dir, task_id)
            if os.path.exists(reuse_knn_path):
                knn_assets = torch.load(reuse_knn_path, map_location=device)
                if not (bool(args.no_duplicate_model_assets) and reuse_s3_active):
                    torch.save(knn_assets, knn_assets_path)
                del knn_assets
                with open(phase_c_log_path, 'w') as f:
                    f.write(f'Reused from {reuse_knn_path}\n')
            else:
                log_buf = StringIO()
                with contextlib.redirect_stdout(log_buf):
                    knn_assets = run_phase_c_knn(backbone, mean_loader, val_known_loader,
                                                  device, use_amp, args, num_coarse)
                    if knn_assets is not None and not (bool(args.no_duplicate_model_assets) and reuse_s3_active):
                        torch.save(knn_assets, knn_assets_path)
                    del knn_assets
                with open(phase_c_log_path, 'w') as f:
                    f.write(log_buf.getvalue())
        else:
            log_buf = StringIO()
            with contextlib.redirect_stdout(log_buf):
                knn_assets = run_phase_c_knn(backbone, mean_loader, val_known_loader,
                                              device, use_amp, args, num_coarse)
                if knn_assets is not None and not (bool(args.no_duplicate_model_assets) and reuse_s3_active):
                    torch.save(knn_assets, knn_assets_path)
                del knn_assets
            with open(phase_c_log_path, 'w') as f:
                f.write(log_buf.getvalue())

        eval_use_bank = use_phase_b

        if show_openset and use_hmoe_fusion:
            print(f'\n  >>> [HMOE] 提取 seen-train 特征 ...')
            hmoe_train_feats = _extract_feats_np_for_hmoe(backbone, mean_loader, device, use_amp)

        if show_openset and use_hmoe_fusion and use_scheme_s3:
            for _k, _v in initial_fine_tpe_params.items():
                setattr(args, _k, _v)
            _frozen_report = _freeze_task_validation_parameters(
                args, task_id, ab_name, seen_names, backbone, heads, banks,
                mean_loader, val_known_loader, val_loader, device, use_amp,
                seen_idx, num_known, num_coarse, global_to_coarse, global_to_local,
                local_to_global, eval_use_bank, use_channels_last, ms_knn_scales,
                ms_knn_ref_cache, feat_cache_dir, hmoe_train_feats)
            density_gate_sign = int(args.dist_gate_sign)
            danger_gate_sign = int(args.class_gate_sign)
            density_gate_coefficient = float(args.dist_gate_strength)

        print(f'\n  >>> [B1-post] 最终评估')

        if show_openset:
            if 'MS_KNN' not in exclude_experts:
                try:
                    ms_knn_test_score, _ = run_ms_knn_eval(
                        backbone, mean_loader, test_loader, device, use_amp,
                        scales=ms_knn_scales, use_hflip=bool(args.ms_knn_hflip),
                        k=int(args.ms_knn_k), verbose=False,
                        ref_cache=ms_knn_ref_cache,
                        cache_dir=feat_cache_dir)
                    if ms_knn_test_score is not None:
                        extra_experts['MS_KNN'] = ms_knn_test_score
                except Exception as e:
                    print(f'  [MS-KNN test] 失败: {e}')
            if 'KNN_k1' not in exclude_experts:
                try:
                    knn_k1_test_score, _ = run_ms_knn_eval(
                        backbone, mean_loader, test_loader, device, use_amp,
                        scales=(1.0,), use_hflip=False, k=1, verbose=False,
                        ref_cache=ms_knn_ref_cache,
                        cache_dir=feat_cache_dir)
                    if knn_k1_test_score is not None:
                        extra_experts['KNN_k1'] = knn_k1_test_score
                except Exception as e:
                    print(f'  [KNN k=1 test] 失败: {e}')

        need_scores = (show_openset and use_hmoe_fusion and hmoe_train_feats is not None)
        if show_openset and use_hmoe_fusion and use_scheme_s3 and not need_scores:
            raise RuntimeError(f'T{task_id}: HMoE requires seen-training features')
        four_b1 = eval_four_paths(
            backbone, heads, banks, test_loader, device, use_amp,
            seen_idx, num_known, num_coarse,
            global_to_coarse, global_to_local, local_to_global,
            proto_energy_T=args.proto_energy_T, use_bank=eval_use_bank,
            skip_A_fine=False, need_openset=show_openset,
            idx_to_count=idx_to_count_full, coarse_idx_to_count=coarse_idx_to_count,
            band_split=band_split_tuple, consist_T=args.consist_T,
            return_scores=(need_scores or (show_openset and bool(args.plot_export_data))), fusion_weights=None,
            extra_experts=extra_experts, channels_last=use_channels_last)

        if need_scores:
            scores_pack = four_b1.get('_scores', {})
            test_feats_hmoe = scores_pack.get('feats_np')
            routes_hmoe = [k for k in ALL_8
                           if k in scores_pack
                           and scores_pack[k] is not None
                           and k not in exclude_experts]
            candidate_keys = list(routes_hmoe)
            if use_scheme_s3 and set(routes_hmoe) != (set(ALL_8) - set(exclude_experts)):
                raise RuntimeError(f'T{task_id}: native expert pool differs from intended ablation: {routes_hmoe}')

            print(f'\n  >>> [HMOE] 提取 known val 专家评分 ...')
            val_extra_experts = {}
            if 'MS_KNN' in routes_hmoe:
                try:
                    ms_knn_val_score, _ = run_ms_knn_eval(
                        backbone, mean_loader, val_known_loader, device, use_amp,
                        scales=ms_knn_scales, use_hflip=bool(args.ms_knn_hflip),
                        k=int(args.ms_knn_k), verbose=False,
                        ref_cache=ms_knn_ref_cache,
                        cache_dir=feat_cache_dir)
                    if ms_knn_val_score is not None:
                        val_extra_experts['MS_KNN'] = ms_knn_val_score
                except Exception as e:
                    print(f'  [val MS-KNN] 失败: {e}')
            if 'KNN_k1' in routes_hmoe:
                try:
                    knn_k1_val_score, _ = run_ms_knn_eval(
                        backbone, mean_loader, val_known_loader, device, use_amp,
                        scales=(1.0,), use_hflip=False, k=1, verbose=False,
                        ref_cache=ms_knn_ref_cache,
                        cache_dir=feat_cache_dir)
                    if knn_k1_val_score is not None:
                        val_extra_experts['KNN_k1'] = knn_k1_val_score
                except Exception as e:
                    print(f'  [val KNN k1] 失败: {e}')

            four_val = eval_four_paths(
                backbone, heads, banks, val_known_loader, device, use_amp,
                seen_idx, num_known, num_coarse,
                global_to_coarse, global_to_local, local_to_global,
                proto_energy_T=args.proto_energy_T, use_bank=eval_use_bank,
                skip_A_fine=False, need_openset=True,
                idx_to_count=None, coarse_idx_to_count=None,
                consist_T=args.consist_T, return_scores=True,
                fusion_weights=None, extra_experts=val_extra_experts,
                channels_last=use_channels_last)
            vp_raw = four_val.get('_scores', {})
            labels_val = np.asarray(vp_raw.get('labels_fine', []), dtype=np.int64)
            if labels_val.size > 0:
                kv_mask = labels_val >= 0
                vp_known = {k: (np.asarray(v, dtype=np.float64)[kv_mask]
                                if isinstance(v, np.ndarray) and len(v) == len(labels_val)
                                else v) for k, v in vp_raw.items()}
                n_val_known = int(kv_mask.sum())
            else:
                vp_known = {}
                n_val_known = 0

            if use_scheme_s3:
                fused_test = None

                if fixed_class_weights == 'uniform':

                    expert_aucs = {}
                    base_weights = build_base_weights_uniform(routes_hmoe)
                    print('  [S3 ablation] pseudo-OOD and AUROC weight learning: OFF')
                elif vp_known and all(k in vp_known for k in routes_hmoe):
                    pseudo_label, valid, _ = build_pseudo_ood(
                        vp_known, low_pct=float(args.low_pct),
                        high_pct=float(args.high_pct), candidate_keys=routes_hmoe)
                    expert_aucs = {}
                    for expert_key in routes_hmoe:
                        auc_value = eval_expert_on_pseudo(
                            vp_known, expert_key, pseudo_label, valid)
                        if auc_value is not None:
                            expert_aucs[expert_key] = float(auc_value)
                    if not expert_aucs:
                        print('  [S3] 伪 OOD 专家 AUROC 计算失败，跳过融合')
                    else:
                        base_weights = build_base_weights_softmax_class(
                            routes_hmoe, expert_aucs, T=0.1)
                        print('  [S3] Expert-wise pseudo-OOD AUROC:')
                        for expert_key in routes_hmoe:
                            if expert_key in expert_aucs:
                                print(f'    {expert_key:<15}: {expert_aucs[expert_key]:.4f}')
                else:
                    expert_aucs = {}
                    print('  [S3] known validation expert scores incomplete，跳过融合')

                if base_weights:
                    print('  [S3] base_weights:')
                    for expert_key in routes_hmoe:
                        print(f'    {expert_key:<15}: {base_weights.get(expert_key, 0.0):.4f}')

                    if danger_variant != 'no_js' and 'consist_js' in scores_pack:
                        test_cons = np.asarray(scores_pack['consist_js'], dtype=np.float64)
                        rank_cons = _rank_norm(1.0 - test_cons)
                    else:
                        rank_cons = np.zeros(len(test_feats_hmoe), dtype=np.float64)

                    if disable_dynamic_gates:

                        danger_comb = np.zeros_like(rank_cons)
                    else:
                        logits_c_test, logits_f_test = _extract_hier_logits_np(
                            backbone, banks, test_loader, device, num_known, num_coarse,
                            use_amp=use_amp, channels_last=use_channels_last)
                        g2c_arr = global_to_coarse.cpu().numpy()
                        sig_test = compute_kcuf_signals(
                            logits_c_test, logits_f_test, g2c_arr, num_coarse, num_known)
                        rank_fe = _rank_norm(sig_test['f_entropy_norm'])
                        rank_sc = _rank_norm(sig_test['soft_contradiction'])

                        signal_weights = {'js': 0.5,
                                          'fine_entropy': 0.25,
                                          'soft_contradiction': 0.25}
                        signal_aucs = {}
                        if not disable_signal_learning and pseudo_label is not None and valid is not None:
                            logits_c_val_sig, logits_f_val_sig = _extract_hier_logits_np(
                                backbone, banks, val_known_loader, device, num_known, num_coarse,
                                use_amp=use_amp, channels_last=use_channels_last)
                            sig_val_for_weights = compute_kcuf_signals(
                                logits_c_val_sig, logits_f_val_sig,
                                global_to_coarse.cpu().numpy(), num_coarse, num_known)
                            val_js = _rank_norm(1.0 - np.asarray(vp_known['consist_js'], dtype=np.float64))
                            val_fe = _rank_norm(sig_val_for_weights['f_entropy_norm'])
                            val_sc = _rank_norm(sig_val_for_weights['soft_contradiction'])
                            pv = np.asarray(valid, dtype=bool)
                            py = 1 - np.asarray(pseudo_label, dtype=np.int64)[pv]
                            if pv.sum() >= 6 and np.unique(py).size == 2:
                                from sklearn.metrics import roc_auc_score
                                for key, arr in [('js', val_js), ('fine_entropy', val_fe),
                                                 ('soft_contradiction', val_sc)]:
                                    try:
                                        signal_aucs[key] = float(roc_auc_score(py, arr[pv]))
                                    except Exception:
                                        pass
                                if len(signal_aucs) == 3:
                                    av = np.asarray([signal_aucs['js'], signal_aucs['fine_entropy'],
                                                     signal_aucs['soft_contradiction']], dtype=np.float64)
                                    ex = np.exp((av - av.max()) / 0.1)
                                    pr = ex / (ex.sum() + 1e-12)
                                    signal_weights = dict(zip(
                                        ['js','fine_entropy','soft_contradiction'], pr.tolist()))
                        if danger_variant == 'no_fine_entropy':
                            coeff = np.asarray([signal_weights['js'], 0.0,
                                                signal_weights['soft_contradiction']])
                        elif danger_variant == 'no_soft_contradiction':
                            coeff = np.asarray([signal_weights['js'], signal_weights['fine_entropy'], 0.0])
                        elif danger_variant == 'no_js':
                            coeff = np.asarray([0.0, signal_weights['fine_entropy'],
                                                signal_weights['soft_contradiction']])
                        else:
                            coeff = np.asarray([signal_weights['js'], signal_weights['fine_entropy'],
                                                signal_weights['soft_contradiction']])
                        coeff = coeff / (coeff.sum() + 1e-12)
                        danger_comb = coeff[0]*rank_cons + coeff[1]*rank_fe + coeff[2]*rank_sc
                        print(f'  [S3 Danger] weights={signal_weights}; pseudo_AUROC={signal_aucs}')

                    need_density = (not disable_dynamic_gates and
                                    (density_gate_mode in ('g_s', 'min') or
                                     danger_gate_mode in ('g_s', 'min')))
                    if need_density:

                        train_density_raw = _density_gate(
                            hmoe_train_feats, hmoe_train_feats,
                            int(args.hmoe_k_neighbors), float(args.hmoe_alpha))

                        train_labels_list = []
                        for batch in mean_loader:

                            fine_label = batch[1] if len(batch) > 1 else batch[-1]
                            train_labels_list.append(fine_label.cpu().numpy())
                        train_labels = np.concatenate(train_labels_list).astype(np.int64)

                        class_density_baseline = np.zeros(num_known, dtype=np.float64)
                        for c in range(num_known):
                            class_mask = train_labels == c
                            if class_mask.sum() > 0:
                                class_density_baseline[c] = np.mean(train_density_raw[class_mask])
                            else:
                                class_density_baseline[c] = np.median(train_density_raw)

                        g_s_raw = _density_gate(
                            hmoe_train_feats, test_feats_hmoe,
                            int(args.hmoe_k_neighbors), float(args.hmoe_alpha))

                        pred_fine = scores_pack['pred_B_fine'].astype(np.int64)

                        baseline_per_sample = class_density_baseline[pred_fine]
                        g_s_relative = g_s_raw / (baseline_per_sample + 1e-8)

                        g_s_test = np.clip(g_s_relative, 0.0, 1.0)
                    else:
                        g_s_test = None

                    def _get_gate(mode):
                        if mode == 'none':
                            return np.zeros_like(danger_comb)
                        if mode == 'g_s':
                            if g_s_test is None:
                                raise RuntimeError('Density Gate requested but not computed')
                            return g_s_test
                        if mode == 'danger':
                            return danger_comb
                        if mode == 'min':
                            if g_s_test is None:
                                raise RuntimeError('Density Gate requested but not computed')
                            return np.minimum(g_s_test, danger_comb)
                        raise ValueError(f'Unknown gate mode: {mode}')

                    if disable_dynamic_gates:

                        density_gate = np.zeros_like(danger_comb)
                        danger_gate = np.zeros_like(danger_comb)
                    else:
                        density_gate = _get_gate(density_gate_mode)
                        danger_gate = _get_gate(danger_gate_mode)

                    print(f'  [S3] density_gate={density_gate_mode}, danger_gate={danger_gate_mode}; '
                          f'mean=({density_gate.mean():.3f}, {danger_gate.mean():.3f})')

                    matrix_test = np.stack(
                        [np.asarray(scores_pack[k], dtype=np.float64) for k in routes_hmoe], axis=1)
                    matrix_val = np.stack(
                        [np.asarray(vp_known[k], dtype=np.float64) for k in routes_hmoe], axis=1)
                    t_min = np.percentile(matrix_val, 5, axis=0)
                    t_max = np.percentile(matrix_val, 95, axis=0)
                    matrix_norm = np.clip(
                        (matrix_test - t_min) / (t_max - t_min + 1e-8), 0.0, 1.0)

                    instance_w = np.zeros((matrix_norm.shape[0], len(routes_hmoe)), dtype=np.float64)
                    for expert_idx, expert_key in enumerate(routes_hmoe):
                        weight = base_weights.get(expert_key, 0.0)

                        if expert_key in GROUP_DISTANCE:
                            weight *= (1.0 + density_gate_sign * density_gate_coefficient * density_gate)

                        elif expert_key in GROUP_PROTOTYPE:
                            weight *= (1.0 - danger_gate)

                        elif expert_key in GROUP_CONSISTENCY:
                            weight *= (1.0 + danger_gate_sign * danger_gate)
                        instance_w[:, expert_idx] = weight
                    instance_w /= (instance_w.sum(axis=1, keepdims=True) + 1e-8)
                    fused_test = np.sum(matrix_norm * instance_w, axis=1)

            else:
                fused_test = None
                if tear_expert is None:
                    print('  [HMOE] 权重学习失败，跳过融合')
                else:
                    print(f'  [HMOE] tear_expert = {tear_expert}')
                    use_density_gate = not disable_density_gate
                    disable_tearing = force_amp_zero

                    dw = {k: 1.0 for k in GROUP_DISTANCE}
                    amps = [float(x.strip()) for x in str(args.amp_list).split(',') if x.strip()]

                    if disable_tearing:
                        best_amp = 0.0
                        val_amp_sweep = {}
                    else:
                        best_amp, val_amp_sweep = select_amp_on_val(
                            vp_known, hmoe_train_feats, cw, dw, tear_expert,
                            pseudo_label, valid, amps,
                            k_neighbors=int(args.hmoe_k_neighbors),
                            alpha=float(args.hmoe_alpha), beta=float(args.hmoe_beta),
                            tau=float(args.hmoe_tau), gamma=float(args.hmoe_gamma),
                            tau_c=float(args.hmoe_tau_c), routes_subset=routes_hmoe,
                            use_density_gate=use_density_gate,
                            disable_tearing=False, verbose=False)

                    fused_test = hmoe_router(
                        scores_pack, vp_known, hmoe_train_feats, test_feats_hmoe,
                        routes_hmoe, dw, cw, tear_expert, best_amp,
                        k_neighbors=int(args.hmoe_k_neighbors),
                        alpha=float(args.hmoe_alpha), beta=float(args.hmoe_beta),
                        tau=float(args.hmoe_tau), gamma=float(args.hmoe_gamma),
                        tau_c=float(args.hmoe_tau_c),
                        use_density_gate=use_density_gate,
                        disable_tearing=disable_tearing)

            if use_scheme_s3 and fused_test is None:
                raise RuntimeError(f'T{task_id}: frozen HMoE fusion failed; refusing incomplete result')
            if use_scheme_s3 and ab_name == 'full':

                for _actual, _expected in ((base_weights, _frozen_report['best_expert_weights']),
                                            (signal_weights, _frozen_report['best_danger_weights'])):
                    if set(_actual) != set(_expected) or any(
                            not np.isclose(float(_actual[k]), float(_expected[k]), rtol=1e-6, atol=1e-8)
                            for k in _expected):
                        raise RuntimeError(f'T{task_id}: native Full calibration differs from frozen validation report')
            if fused_test is not None:
                fine_is_known = scores_pack['fine_is_known']
                coarse_is_known = scores_pack['coarse_is_known']
                path_b_coarse_predictions = scores_pack['pred_B_coarse']
                path_b_fine_predictions = scores_pack['pred_B_fine']
                coarse_known_np = scores_pack['labels_coarse']
                fine_np = scores_pack['labels_fine']

                auroc_c = _auroc_safe(fused_test, coarse_is_known)
                aupr_c = _aupr_in_safe(fused_test, coarse_is_known)
                oscr_c = (_au_oscr(fused_test, coarse_known_np, path_b_coarse_predictions)
                          if show_openset else float('nan'))
                fpr_c = compute_fpr_at_tpr(fused_test, coarse_is_known, target_tpr=0.95)
                four_b1['Fused_coarse_auroc'] = auroc_c
                four_b1['Fused_coarse_aupr_in'] = aupr_c
                four_b1['Fused_coarse_oscr_ap'] = oscr_c
                four_b1['Fused_coarse_fpr_at_95tpr'] = fpr_c

                auroc_f = _auroc_safe(fused_test, fine_is_known)
                aupr_f = _aupr_in_safe(fused_test, fine_is_known)
                oscr_f = (_au_oscr(fused_test, fine_np, path_b_fine_predictions)
                          if show_openset else float('nan'))
                fpr_f = compute_fpr_at_tpr(fused_test, fine_is_known, target_tpr=0.95)
                four_b1['Fused_fine_auroc'] = auroc_f
                four_b1['Fused_fine_aupr_in'] = aupr_f
                four_b1['Fused_fine_oscr_ap'] = oscr_f
                four_b1['Fused_fine_fpr_at_95tpr'] = fpr_f

                print(f'  [Fused] coarse: AUROC={auroc_c:.4f}  FPR@95={fpr_c:.4f}')
                print(f'  [Fused] fine  : AUROC={auroc_f:.4f}  FPR@95={fpr_f:.4f}')

                kc_mask = np.asarray(coarse_is_known, dtype=bool)
                fine_known_arr = np.asarray(fine_is_known, dtype=bool)
                sub_scores_fused = np.asarray(fused_test, dtype=np.float64)[kc_mask]
                sub_known_fused = fine_known_arr[kc_mask]
                if sub_known_fused.sum() > 0 and (~sub_known_fused).sum() > 0:
                    four_b1['fine_within_known_coarse_n_known'] = int(sub_known_fused.sum())
                    four_b1['fine_within_known_coarse_n_unknown'] = int((~sub_known_fused).sum())
                    four_b1['fine_within_known_coarse_auroc'] = _auroc_safe(
                        sub_scores_fused, sub_known_fused)
                    four_b1['fine_within_known_coarse_aupr_in'] = _aupr_in_safe(
                        sub_scores_fused, sub_known_fused)
                    four_b1['fine_within_known_coarse_fpr95'] = compute_fpr_at_tpr(
                        sub_scores_fused, sub_known_fused, target_tpr=0.95)
                    print(f'  [KCUF] AUROC={four_b1["fine_within_known_coarse_auroc"]:.4f}')

                _kcuf_auroc = four_b1.get('fine_within_known_coarse_auroc', float('nan'))
                route_info = {
                    'task_id': int(task_id),
                    'ablation': ab_name,
                    'routing_mode': 'dual_and_gate' if use_scheme_s3 else 'original',
                    'routes': routes_hmoe,
                    'tear_expert': tear_expert,
                    'coarse_auroc': None if auroc_c != auroc_c else float(auroc_c),
                    'fine_auroc': None if auroc_f != auroc_f else float(auroc_f),
                    'kcuf_auroc': None if _kcuf_auroc != _kcuf_auroc else float(_kcuf_auroc),
                }
                if use_scheme_s3:
                    route_info.update({
                        'dist_gate_mode': density_gate_mode,
                        'dist_gate_sign': density_gate_sign,
                        'class_gate_sign': danger_gate_sign,
                        'dist_gate_strength': float(args.dist_gate_strength),
                        'low_pct': float(args.low_pct), 'high_pct': float(args.high_pct),
                        'class_gate_mode': danger_gate_mode,
                        'danger_variant': danger_variant,
                        'signal_weights': signal_weights if 'signal_weights' in locals() else {},
                        'signal_pseudo_ood_aucs': signal_aucs if 'signal_aucs' in locals() else {},
                        'disable_signal_learning': disable_signal_learning,
                        'disable_dynamic_gates': disable_dynamic_gates,
                        'base_weights': {k: float(base_weights[k]) for k in routes_hmoe},
                        'expert_pseudo_ood_aucs': {k: float(v) for k, v in expert_aucs.items()},
                    })
                else:
                    route_info.update({
                        'best_amp': None if best_amp != best_amp else float(best_amp),
                        'class_weights': {k: float(v) for k, v in cw.items()},
                        'use_density_gate': not disable_density_gate,
                        'disable_tearing': force_amp_zero,
                    })
                with open(os.path.join(args.save_dir, f'hmoe_route_task{task_id}.json'), 'w') as f:
                    json.dump(route_info, f, indent=2)

        if bool(args.plot_export_data) and show_openset:
            _plot_scores = (scores_pack if isinstance(scores_pack, dict) and scores_pack
                            else four_b1.get('_scores', {}) if isinstance(four_b1, dict) else {})
            _plot_context = {
                'dist_gate': density_gate, 'class_gate': danger_gate, 'danger_comb': danger_comb,
                'g_s_test': g_s_test, 'matrix_norm': matrix_norm, 'matrix_val': matrix_val,
                'instance_w': instance_w, 'rank_cons': rank_cons, 'rank_fe': rank_fe,
                'rank_sc': rank_sc, 'logits_c_val_sig': logits_c_val_sig,
                'logits_f_val_sig': logits_f_val_sig, 'logits_c_test': logits_c_test,
                'logits_f_test': logits_f_test, 'global_to_coarse': global_to_coarse.detach().cpu().numpy(),
                'train_density_raw': train_density_raw, 'g_s_relative': g_s_relative,
            }
            _plot_meta_context = {
                'class_to_idx': class_to_idx, 'class_counts': class_counts,
                'num_known': num_known, 'num_coarse': num_coarse,
                'coarse_names': coarse_names, 'fine_names': fine_names, 'banks': banks, 'test_loader': test_loader,
                'route_info': route_info if 'route_info' in locals() and isinstance(route_info, dict)
                              and int(route_info.get('task_id', -1)) == int(task_id) else {},
            }
            _save_native_plot_data(args, task_id, _plot_scores, vp_known,
                                   fused_test, _plot_context, _plot_meta_context)

        four_b1.pop('_scores', None)

        history.append({
            'task': task_id,
            'B1_test': four_b1,
            'A_coarse_per_class_acc': four_b1.get('A_coarse_per_class_acc', {}),
            'A_fine_per_class_acc': four_b1.get('A_fine_per_class_acc', {}),
            'B_coarse_per_class_acc': four_b1.get('B_coarse_per_class_acc', {}),
            'B_fine_per_class_acc': four_b1.get('B_fine_per_class_acc', {}),
        })

        inc_coarse = inc_fine = None
        coarse_src = fine_src = None
        if show_incremental:
            path_a_coarse_incremental = compute_incremental_metrics(history, task_coarse_global,
                                                        pca_key='A_coarse_per_class_acc')
            path_b_coarse_incremental = compute_incremental_metrics(history, task_coarse_global,
                                                        pca_key='B_coarse_per_class_acc')
            path_a_fine_incremental = compute_incremental_metrics(history, task_fine_global,
                                                      pca_key='A_fine_per_class_acc')
            path_b_fine_incremental = compute_incremental_metrics(history, task_fine_global,
                                                      pca_key='B_fine_per_class_acc')
            inc_coarse, coarse_src = _pick_best_inc(path_a_coarse_incremental, path_b_coarse_incremental, key='avg_acc')
            inc_fine, fine_src = _pick_best_inc(path_a_fine_incremental, path_b_fine_incremental, key='avg_acc')

        best_cls = _build_best_cls(four_b1, skip_A_fine=False)
        _print_phase_metrics(best_cls, args.exp_mode, task_id, 'B1',
                              inc_coarse=inc_coarse, inc_fine=inc_fine)

        def _sf_local(x):
            if x is None:
                return None
            try:
                fv = float(x)
            except (TypeError, ValueError):
                return None
            return None if fv != fv else fv

        for g in ('coarse', 'fine'):
            m = best_cls.get(g) if best_cls else None
            if not m:
                continue
            band = m.get('band')
            if isinstance(band, dict):
                for lv in ('many', 'medium', 'few'):
                    v = _sf_local(band.get(lv))
                    if v is not None:
                        four_b1[f'best_{g}_{lv}'] = v
            f1v = _sf_local(m.get('macro_f1'))
            if f1v is not None:
                four_b1[f'best_{g}_known_f1'] = f1v
            src = m.get('src')
            if isinstance(src, str) and src:
                four_b1[f'cls_best_{g}_src'] = src

            for kk in ('acc', 'nma'):
                vv = _sf_local(m.get(kk))
                if vv is not None:
                    four_b1[f'best_{g}_{kk}'] = vv

            for kk in ('auroc', 'aupr_in', 'oscr_ap', 'fpr95'):
                vv = _sf_local(m.get(kk))
                if vv is not None:
                    four_b1[f'best_{g}_open_{kk}'] = vv
            if m.get('open_src') is not None:
                four_b1[f'cls_best_{g}_open_src'] = str(m.get('open_src'))

        if inc_coarse is not None:
            for kk in ('avg_acc', 'new_task_acc', 'fr'):
                vv = _sf_local(inc_coarse.get(kk))
                if vv is not None:
                    four_b1[f'inc_coarse_{kk}'] = vv
        if inc_fine is not None:
            for kk in ('avg_acc', 'new_task_acc', 'fr'):
                vv = _sf_local(inc_fine.get(kk))
                if vv is not None:
                    four_b1[f'inc_fine_{kk}'] = vv

        if show_incremental and len(history) <= 1 and task_id == len(tasks) - 1:
            for g in ('coarse', 'fine'):
                if four_b1.get(f'inc_{g}_new_task_acc') is not None:
                    continue
                pca = four_b1.get(f'B_{g}_per_class_acc') or {}
                if g == 'coarse':
                    targets = task_coarse_global[-1]
                else:
                    targets = [class_to_idx[c] for c in tasks[-1]
                               if c in class_to_idx]
                accs = []
                for cid in targets:
                    v = pca.get(str(cid), pca.get(cid))
                    fv = _sf_local(v)
                    if fv is not None:
                        accs.append(fv)
                if accs:
                    four_b1[f'inc_{g}_new_task_acc'] = float(np.mean(accs))
                    print(f'  [fallback] {g} new_task_acc='
                          f'{four_b1[f"inc_{g}_new_task_acc"]:.4f}'
                          f'（history 不完整，per-class 直算）')

        if show_openset:
            _print_diag_within_known_coarse(four_b1, extra_experts)

        if show_incremental:
            for tag, inc_i, src in [('coarse', inc_coarse, coarse_src),
                                     ('fine', inc_fine, fine_src)]:
                if inc_i is None or inc_i['R'] is None:
                    continue
                R = inc_i['R']
                np.save(os.path.join(args.save_dir, f'R_matrix_{tag}_task{task_id}.npy'), R)
                with open(os.path.join(args.save_dir, f'R_matrix_{tag}_task{task_id}.json'), 'w') as f:
                    json.dump({'task_id': int(task_id), 'ablation': ab_name,
                               'granularity': tag, 'src': src,
                               'tasks': [list(t) for t in tasks],
                               'R': [[None if np.isnan(x) else float(x) for x in row]
                                     for row in R.tolist()]}, f, indent=2)

        ckpt_save = {
            'task_id': task_id,
            'ablation': ab_name,
            'sspc_level': sspc_level,
            'enable_hmoe': use_hmoe_fusion,
            'routing_mode': 'dual_and_gate' if use_scheme_s3 else 'original',
            'seed': int(args.seed),
            'backbone': _backbone_state_dict(backbone),
            'heads': _heads_state_dict(heads),
            'banks': _banks_state_dict(banks),
            'seen_classes': seen_names,
            'class_to_idx': class_to_idx,
            'hmoe_routes': routes_hmoe,
            'hmoe_tear_expert': tear_expert,
            'hmoe_router_cfg': {
                'mode': 'dual_and_gate' if use_scheme_s3 else 'original',
                'dist_gate_mode': density_gate_mode if use_scheme_s3 else None,
                'dist_gate_sign': density_gate_sign if use_scheme_s3 else None,
                'class_gate_sign': danger_gate_sign if use_scheme_s3 else None,
                'dist_gate_strength': float(args.dist_gate_strength) if use_scheme_s3 else None,
                'class_gate_mode': danger_gate_mode if use_scheme_s3 else None,
                'k_neighbors': int(args.hmoe_k_neighbors),
                'alpha': float(args.hmoe_alpha),
                'T_class': float(args.T_class),
                'low_pct': float(args.low_pct),
                'high_pct': float(args.high_pct),
                'all_8': list(ALL_8),
                'group_distance': list(GROUP_DISTANCE),
            },
            'sat_budget_per_class': sat_budget_per_class,
            'metrics': {
                'B1': {k: v for k, v in four_b1.items()
                       if isinstance(v, (int, float)) and v == v},
            },
            'args': vars(args),
        }
        if use_scheme_s3 and base_weights:
            ckpt_save['hmoe_base_weights'] = {k: float(base_weights[k]) for k in routes_hmoe}
            ckpt_save['hmoe_expert_pseudo_ood_aucs'] = {
                k: float(v) for k, v in expert_aucs.items()}
        if not (bool(args.no_duplicate_model_assets) and reuse_s3_active):
            torch.save(ckpt_save, os.path.join(args.save_dir, f'task_{task_id}.pth'))
        if args.plot_export_data:
            _save_plot_bank_counts(args.save_dir, task_id, ckpt_save['banks'])

        for _name in ('train_loader', 'val_loader', 'test_loader',
                      'val_known_loader', 'mean_loader', 'analyze_loader'):
            _L = locals().get(_name)
            if _L is None: continue
            try:
                _it = getattr(_L, '_iterator', None)
                if _it is not None:
                    _it._shutdown_workers()
            except Exception:
                pass

        del train_loader, val_loader, test_loader
        del val_known_loader, mean_loader, analyze_loader
        del s3_ckpt, ms_knn_ref_cache, hmoe_train_feats
        del extra_experts, four_b1

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(os.path.join(args.save_dir, 'history.json'), 'w') as f:
        hist_serializable = []
        for h in history:
            entry = {'task': h['task'], 'seed': int(args.seed), 'ablation': ab_name}
            entry['B1_test'] = {k: v for k, v in h['B1_test'].items()
                                if isinstance(v, (int, float)) and v == v}
            for key in ('A_coarse_per_class_acc', 'A_fine_per_class_acc',
                        'B_coarse_per_class_acc', 'B_fine_per_class_acc'):
                pca = h.get(key) or {}
                entry[key] = {str(int(k)): float(v) for k, v in pca.items()}
            hist_serializable.append(entry)
        json.dump(hist_serializable, f, indent=2, default=str)

    if args.plot_export_data and ab_name == 'full':
        _save_offline_plot_resources(args, len(tasks)-1)
    print(f'\n[Done] ablation={ab_name}  saved to {args.save_dir}')

def _plot_load_task_data(root):
    out=[]
    pdir=os.path.join(root,'plot_data')
    if not os.path.isdir(pdir): return out
    for p in sorted(glob.glob(os.path.join(pdir,'task*_plot_data.npz'))):
        z=np.load(p,allow_pickle=False)
        d={k:z[k] for k in z.files}
        tid=int(os.path.basename(p).split('task')[1].split('_')[0])
        d['task_id']=tid
        meta_p=os.path.join(pdir,f'task{tid}_plot_meta.json')
        if os.path.isfile(meta_p):
            with open(meta_p,encoding='utf-8') as f: d['_meta']=json.load(f)
        out.append(d)
    return sorted(out,key=lambda x:x['task_id'])

def _plot_save_npz(path, mapping):
    clean={}
    for k,v in mapping.items():
        if v is None: continue
        try:
            if torch.is_tensor(v): v=v.detach().cpu().numpy()
            a=np.asarray(v)
            if a.dtype==object: continue
            if a.dtype.kind in 'biufcSU': clean[str(k)]=a
        except Exception: pass
    if clean:
        os.makedirs(os.path.dirname(path),exist_ok=True)
        np.savez_compressed(path,**clean)

def _plot_split_counts(data_path, split):
    (coarse_names,fine_names,fine_to_coarse,coarse_to_fines,class_counts,*_rest)=scan_hier_classes(data_path,split)
    fine={str(k):int(class_counts.get(k,0)) for k in fine_names}
    coarse={str(c):sum(int(class_counts.get(f,0)) for f in coarse_to_fines[c]) for c in coarse_names}
    return coarse,fine

def _save_plot_bank_counts(root, task, banks):
    sat=banks.get('flat_fine_bank.sat_counts'); seen=banks.get('flat_fine_bank.is_seen')
    if sat is None or seen is None: return
    if torch.is_tensor(sat): sat=sat.detach().cpu().numpy()
    if torch.is_tensor(seen): seen=seen.detach().cpu().numpy()
    sat=np.asarray(sat).ravel(); seen=np.asarray(seen).ravel().astype(bool)
    if len(sat)!=len(seen): raise ValueError('Satellite counts/seen mismatch')
    directory=os.path.join(root,'plot_data'); os.makedirs(directory,exist_ok=True)
    np.savez_compressed(os.path.join(directory,f'task{task}_bank_counts.npz'),sat=sat,seen=seen)

def _save_offline_plot_resources(args,max_task):
    """Save dataset counts and available stage and clustering resources."""
    directory=os.path.join(args.save_dir,'plot_data'); os.makedirs(directory,exist_ok=True)
    roots=_paper_csv_list(args.plot_dataset_paths or args.data_path)
    counts={}
    for path in roots:
        try:
            counts[os.path.abspath(path)]={split:_plot_split_counts(path,split) for split in ('train','val','test')}
        except Exception as exc:
            print(f'[plot-export][warn] dataset counts unavailable for {path}: {exc}')
    with open(os.path.join(directory,'dataset_split_counts.json'),'w',encoding='utf-8') as f:
        json.dump(counts,f,ensure_ascii=False,indent=2)
    _,model_dir,stage_dir,_,_=_paper_paths(args,max_task)

    for src,dst in ((os.path.join(model_dir,'dbscan_events.csv'),os.path.join(directory,'dbscan_events.csv')),
                    (os.path.join(stage_dir,f'stage_features_task{max_task}.npz'),os.path.join(args.save_dir,f'stage_features_task{max_task}.npz'))):
        if os.path.isfile(src) and os.path.abspath(src)!=os.path.abspath(dst):
            shutil.copy2(src,dst)

def _sensitivity_metrics(scores,fused):
    ck=np.asarray(scores['coarse_is_known'],bool); fk=np.asarray(scores['fine_is_known'],bool)
    yc=np.asarray(scores['labels_coarse']); yf=np.asarray(scores['labels_fine'])
    pc=np.asarray(scores['pred_B_coarse']); pf=np.asarray(scores['pred_B_fine'])
    out={'coarse_auroc':_auroc_safe(fused,ck),'fine_auroc':_auroc_safe(fused,fk),
         'coarse_oscr':_au_oscr(fused,yc,pc),'fine_oscr':_au_oscr(fused,yf,pf)}
    mask=ck
    if mask.sum() and np.unique(fk[mask]).size==2:
        out['kcuf_auroc']=_auroc_safe(np.asarray(fused)[mask],fk[mask])
        out['kcuf_oscr']=_au_oscr(np.asarray(fused)[mask],yf[mask],pf[mask])
    else: out['kcuf_auroc']=np.nan; out['kcuf_oscr']=np.nan
    return out

def _s3_fuse_saved(ctx,density_gate_sign,danger_gate_sign,density_gate_coefficient,base_weights=None,danger=None,return_details=False):
    """Apply the native dual-gate fusion rule to saved expert scores."""
    routes=ctx['routes']; mat=np.asarray(ctx['matrix_norm'],dtype=np.float64)
    bw=ctx['base_weights'] if base_weights is None else base_weights
    g_s=np.asarray(ctx.get('g_s_test',ctx.get('dist_gate')),dtype=np.float64)
    danger_arr=np.asarray(ctx.get('danger_comb',ctx.get('class_gate')) if danger is None else danger,dtype=np.float64)
    def gate(mode, fallback):
        if mode in (None,'g_s'): return g_s
        if mode=='danger': return danger_arr
        if mode=='min': return np.minimum(g_s,danger_arr)
        if mode=='none': return np.zeros_like(danger_arr)
        return np.asarray(fallback,dtype=np.float64)
    density_gate=gate(ctx.get('dist_gate_mode'),ctx.get('dist_gate'))
    danger_gate=gate(ctx.get('class_gate_mode'),ctx.get('class_gate'))
    if ctx.get('disable_dynamic_gates',False):
        density_gate=np.zeros_like(density_gate); danger_gate=np.zeros_like(danger_gate)
    inst=np.zeros((len(mat),len(routes)),dtype=np.float64)
    for j,k in enumerate(routes):
        w=float(bw.get(k,0.0))
        if k in GROUP_DISTANCE: w *= (1.0+density_gate_sign*density_gate_coefficient*density_gate)
        elif k in GROUP_PROTOTYPE: w *= (1.0-danger_gate)
        elif k in GROUP_CONSISTENCY: w *= (1.0+danger_gate_sign*danger_gate)
        inst[:,j]=w
    inst/=inst.sum(axis=1,keepdims=True)+1e-8
    fused = np.sum(mat*inst,axis=1)
    if return_details:
        return fused, inst, density_gate, danger_gate
    return fused

_TASK5_METRICS = ('coarse_auroc', 'fine_auroc', 'kcuf_auroc',
                  'coarse_oscr', 'fine_oscr', 'kcuf_oscr')
_TASK5_OBJECTIVES = ('joint', 'mean_auroc', 'mean_oscr') + _TASK5_METRICS
_TASK5_PARAM_FIELDS = ('dist_gate_sign', 'class_gate_sign',
                       'dist_gate_strength', 'low_pct', 'high_pct')

def _task5_fine_tpe_ranges(args):
    strength_min=float(args.tpe_strength_min)
    strength_max=float(args.tpe_strength_max)
    low_min=float(args.tpe_low_pct_min)
    low_max=float(args.tpe_low_pct_max)
    high_min=float(args.tpe_high_pct_min)
    high_max=float(args.tpe_high_pct_max)
    vals=(strength_min,strength_max,low_min,low_max,high_min,high_max)
    if not all(np.isfinite(v) for v in vals):
        raise ValueError('Fine-TPE ranges must be finite')

    if not (0.0 <= strength_min <= strength_max <= 6.0):
        raise ValueError('Density Gate coefficient must remain nonnegative and within [0, 6]')
    if not (5.0 <= low_min <= low_max <= 30.0):
        raise ValueError('Pseudo-OOD lower percentile range must remain within [5, 30]')
    if not (5.0 <= high_min <= high_max <= 30.0):
        raise ValueError('Pseudo-ID upper percentile range must remain within [5, 30]')
    if low_min + high_min >= 100:
        raise ValueError('Fine-TPE percentile ranges contain no legal lower/upper-tail pair')
    return strength_min,strength_max,low_min,low_max,high_min,high_max

def _task5_lattice_values(lo, hi, step, label):
    lo=float(lo); hi=float(hi); step=float(step)
    if not (np.isfinite(lo) and np.isfinite(hi) and np.isfinite(step)) or step<=0 or hi<lo:
        raise ValueError(f'Invalid Fine-TPE {label} range/step')
    intervals=(hi-lo)/step
    if not np.isclose(intervals,round(intervals),rtol=0.0,atol=1e-7):
        raise ValueError(f'Fine-TPE {label} step must divide its range exactly: [{lo}, {hi}] step={step}')
    count=int(round(intervals))
    if count>100000:
        raise ValueError(f'Fine-TPE {label} lattice is too large ({count+1} values)')
    return [_task5_number(lo+i*step) for i in range(count+1)]

def _task5_number(x):

    v = round(float(x), 10)
    return int(v) if np.isfinite(v) and v.is_integer() else v

def _task5_key(density_gate_sign, danger_gate_sign, density_gate_coefficient,
               pseudo_ood_lower_pct, pseudo_id_upper_pct):

    density_gate_coefficient = float(_task5_number(density_gate_coefficient))
    return (1 if density_gate_coefficient == 0 else int(density_gate_sign),
            int(danger_gate_sign), density_gate_coefficient,
            _task5_number(pseudo_ood_lower_pct), _task5_number(pseudo_id_upper_pct))

def _task5_params(key):
    return dict(zip(_TASK5_PARAM_FIELDS, key))

def _task5_legal(key):
    density_gate_sign, danger_gate_sign, density_gate_coefficient, pseudo_ood_lower_pct, pseudo_id_upper_pct = key
    return (density_gate_sign in (-1, 1) and danger_gate_sign in (-1, 1)
            and 0.0 <= density_gate_coefficient <= 6.0
            and (density_gate_sign > 0 or density_gate_coefficient <= 1.0)
            and 5.0 <= pseudo_ood_lower_pct <= 30.0
            and 5.0 <= pseudo_id_upper_pct <= 30.0
            and pseudo_ood_lower_pct + pseudo_id_upper_pct < 100.0)

def _task5_load_search_data(npz_path, meta_path):
    if not os.path.isfile(npz_path) or not os.path.isfile(meta_path):
        raise FileNotFoundError('Task5 saved plot_data / plot_meta missing: ' + npz_path)
    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)
    if not (meta.get('ablation') == 'full' and meta.get('routing_mode') == 'dual_and_gate'
            and meta.get('sensitivity_ready') and meta.get('dist_gate_mode') == 'g_s'
            and meta.get('class_gate_mode') == 'danger' and not meta.get('disable_dynamic_gates')
            and meta.get('danger_variant', 'full') == 'full'):
        raise ValueError('Standalone Fine-TPE requires a native Full S3 Task5 export, not an ablation variant')
    with np.load(npz_path, allow_pickle=False) as z:

        required = ('matrix_norm','dist_gate','class_gate','g_s_test','rank_cons_test',
                    'rank_fe_test','rank_sc_test','logits_c_val','logits_f_val',
                    'global_to_coarse','fused_score')
        missing = [k for k in required if k not in z]
        if missing:
            raise ValueError('Incomplete Task5 export: ' + ', '.join(missing))
        data = {k: z[k] for k in required}
        routes = list(meta['routes'])
        if len(routes) != 8 or len(set(routes)) != 8:
            raise ValueError('Full S3 search expects eight distinct experts: ' + str(routes))
        val_keys = set(routes) | {'consist_js'}

        val = {k[5:]: z[k] for k in z.files if k.startswith('val__')}
        if not val_keys.issubset(val):
            raise ValueError('Missing validation experts: ' + str(sorted(val_keys-set(val))))
        test_keys = ('coarse_is_known','fine_is_known','labels_coarse','labels_fine',
                     'pred_B_coarse','pred_B_fine')
        scores = {k: z['test__'+k] for k in test_keys}
        data['danger_comb'] = z['danger_comb'] if 'danger_comb' in z else data['class_gate']
    mat = np.asarray(data['matrix_norm'], dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] != len(routes) or not len(mat) or not np.isfinite(mat).all():
        raise ValueError('Invalid saved normalized test expert matrix')
    for k in ('dist_gate','class_gate','g_s_test','rank_cons_test','rank_fe_test','rank_sc_test','danger_comb'):
        arr = np.asarray(data[k], dtype=np.float64)
        if arr.shape != (len(mat),) or not np.isfinite(arr).all() or np.any(arr < -1e-8) or np.any(arr > 1+1e-8):
            raise ValueError('Invalid saved gate/rank array: ' + k)
        data[k] = arr
    for k,v in scores.items():
        if np.asarray(v).shape != (len(mat),):
            raise ValueError('Test label/prediction length mismatch: '+k)
    nv = len(np.asarray(val[routes[0]]))
    if nv < 6 or any(np.asarray(val[k]).shape != (nv,) for k in val_keys):
        raise ValueError('Validation expert scores are too few or misaligned')
    if len(data['logits_c_val']) != nv or len(data['logits_f_val']) != nv:
        raise ValueError('Validation logits and expert scores are misaligned')
    ctx = dict(routes=routes, matrix_norm=mat, dist_gate=data['dist_gate'],
               class_gate=data['class_gate'], g_s_test=data['g_s_test'],
               danger_comb=data['danger_comb'], base_weights=meta['base_weights'],
               dist_gate_mode=meta['dist_gate_mode'], class_gate_mode=meta['class_gate_mode'],
               disable_dynamic_gates=False)
    return meta, data, val, scores, ctx

def _task5_calibrator(meta, data, val, ctx):
    """Cache pseudo-validation calibration for candidate percentile pairs."""
    from sklearn.metrics import roc_auc_score
    routes = ctx['routes']

    sig = compute_kcuf_signals(data['logits_c_val'], data['logits_f_val'],
                               data['global_to_coarse'], int(meta['num_coarse']), int(meta['num_known']))
    val_signals = {
        'js': _rank_norm(1.0-np.asarray(val['consist_js'], dtype=np.float64)),
        'fine_entropy': _rank_norm(sig['f_entropy_norm']),
        'soft_contradiction': _rank_norm(sig['soft_contradiction']),
    }
    keys = ('js', 'fine_entropy', 'soft_contradiction')
    ranks_test = [data['rank_cons_test'], data['rank_fe_test'], data['rank_sc_test']]
    cache = {}
    def calibrate(low, high):
        pair = (_task5_number(low), _task5_number(high))
        if pair in cache:
            return cache[pair]
        pseudo, valid, confidence = build_pseudo_ood(val, low_pct=pair[0], high_pct=pair[1], candidate_keys=routes)
        if pseudo is None or valid is None:
            cache[pair] = {'error':'pseudo-OOD builder returned no partition'}
            return cache[pair]
        pseudo = np.asarray(pseudo)
        valid = np.asarray(valid, dtype=bool)
        if pseudo.shape != valid.shape or valid.shape != np.asarray(val[routes[0]]).shape:
            raise ValueError('Pseudo-OOD label/mask shape mismatch')
        if not valid.any() or np.unique(pseudo[valid]).size != 2:
            cache[pair] = {'error':'pseudo-OOD partition lacks both classes'}
            return cache[pair]
        aucs = {}
        for expert in routes:
            a = eval_expert_on_pseudo(val, expert, pseudo, valid)
            if a is not None and np.isfinite(a):
                aucs[expert] = float(a)
        if not aucs:
            cache[pair] = {'error':'no valid expert pseudo-OOD AUROC'}
            return cache[pair]
        weights = build_base_weights_softmax_class(routes, aucs, T=0.1)
        if not weights or any(not np.isfinite(weights.get(k,0.0)) or weights.get(k,0.0)<0 for k in routes):
            cache[pair] = {'error':'invalid expert weights'}
            return cache[pair]

        signal_aucs = {}
        coeff = np.asarray([.5,.25,.25], dtype=np.float64)
        py = 1-np.asarray(pseudo,dtype=np.int64)[valid]
        if valid.sum() >= 6 and np.unique(py).size == 2:
            for k in keys:
                try:
                    a = float(roc_auc_score(py, val_signals[k][valid]))
                    if np.isfinite(a): signal_aucs[k] = a
                except ValueError:
                    pass
            if len(signal_aucs) == 3:
                av = np.asarray([signal_aucs[k] for k in keys], dtype=np.float64)
                ex = np.exp((av-av.max())/0.1)
                coeff = ex/(ex.sum()+1e-12)
        signal_weights = dict(zip(keys, coeff.tolist()))
        coeff = coeff/(coeff.sum()+1e-12)
        danger = coeff[0]*ranks_test[0] + coeff[1]*ranks_test[1] + coeff[2]*ranks_test[2]
        cache[pair] = dict(weights=weights, danger=danger, pseudo=pseudo, valid=valid,
                           confidence=confidence, expert_aucs=aucs, signal_aucs=signal_aucs,
                           signal_weights=signal_weights)
        return cache[pair]
    return calibrate, cache

def _task5_add_objectives(metrics):
    m = {k: float(metrics[k]) for k in _TASK5_METRICS}
    m['mean_auroc'] = float(np.mean([m[k] for k in _TASK5_METRICS[:3]]))
    m['mean_oscr'] = float(np.mean([m[k] for k in _TASK5_METRICS[3:]]))
    m['joint'] = float(np.mean([m[k] for k in _TASK5_METRICS]))
    return m

def _task5_csv(path, rows, fields=None):
    if fields is None:
        fields = list(_TASK5_PARAM_FIELDS) + list(_TASK5_METRICS) + ['mean_auroc','mean_oscr','joint','status','source','reason']
    fields = list(fields)
    academic_fields = _academic_parameters({key: None for key in _TASK5_PARAM_FIELDS})
    fields += [key for key in academic_fields if key not in fields]
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for row in rows:
            w.writerow(dict(row, **_academic_parameters({key: row[key] for key in _TASK5_PARAM_FIELDS if key in row})))

def _task5_pareto(rows, metrics=None):
    if not rows:
        return []
    metrics = list(_TASK5_METRICS if metrics is None else metrics)
    a=np.asarray([[r[k] for k in metrics] for r in rows], dtype=float)
    keep=[]
    for i, v in enumerate(a):
        if not np.any(np.all(a >= v, axis=1) & np.any(a > v, axis=1)):
            keep.append(rows[i])
    return keep

def _validation_report_path(root, task_id):
    return os.path.join(root, 'fine_tpe', f'task{task_id}', f'task{task_id}_fine_tpe_best.json')

def _read_validation_report(root, task_id, args, seen_names=None):
    path = _validation_report_path(root, task_id)
    with open(path, encoding='utf-8') as f:
        report = json.load(f)
    if (report.get('scope') != 'real_validation_only' or report.get('method') != 'fine_tpe'
            or report.get('ablation') != 'full' or int(report.get('task_id', -1)) != task_id
            or int(report.get('seed', -1)) != int(args.seed)
            or report.get('data_path') != os.path.realpath(args.data_path)
            or report.get('fine_tpe', {}).get('warm_start') is not False
            or not report.get('trial_history')):
        raise ValueError(f'Incompatible Full validation report: {path}')
    if seen_names is not None and report.get('seen_classes') != list(seen_names):
        raise ValueError(f'Full validation report has different seen classes: {path}')
    params = report['best_parameters']
    if not _task5_legal(_task5_key(*(params[k] for k in _TASK5_PARAM_FIELDS))):
        raise ValueError(f'Illegal Full validation parameters: {path}')
    return report, path

def _freeze_task_validation_parameters(args, task_id, ab_name, seen_names, backbone, heads, banks,
        mean_loader, val_known_loader, val_loader, device, use_amp, seen_idx, num_known, num_coarse,
        global_to_coarse, global_to_local, local_to_global, eval_use_bank, use_channels_last,
        ms_knn_scales, ms_knn_ref_cache, feat_cache_dir, hmoe_train_feats):
    """Select or read task-specific validation parameters before test evaluation."""
    if ab_name != 'full' or args.full_params_dir:
        report, source_path = _read_validation_report(args.full_params_dir, task_id, args, seen_names)
        if ab_name == 'full':
            source_model = report.get('reuse_s3_dir')
            if source_model and args.reuse_s3_dir and source_model != os.path.realpath(args.reuse_s3_dir):
                raise ValueError('Full validation report was selected using a different S3 directory; run validation selection again')
            target = _validation_report_path(args.save_dir, task_id)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if os.path.abspath(source_path) != os.path.abspath(target):
                for filename in os.listdir(os.path.dirname(source_path)):
                    src = os.path.join(os.path.dirname(source_path), filename)
                    if os.path.isfile(src) and filename.endswith(('.json', '.csv')):
                        shutil.copy2(src, os.path.join(os.path.dirname(target), filename))
    else:
        if hmoe_train_feats is None or len(hmoe_train_feats) == 0:
            raise RuntimeError(f'T{task_id}: missing seen-training features for validation Fine-TPE')
        routes = list(ALL_8)
        def eval_validation(loader):
            extra = {}
            for key, scales, flip, k in [('MS_KNN', ms_knn_scales, bool(args.ms_knn_hflip), int(args.ms_knn_k)),
                                         ('KNN_k1', (1.0,), False, 1)]:
                if key in routes:
                    score, _ = run_ms_knn_eval(backbone, mean_loader, loader, device, use_amp,
                        scales=scales, use_hflip=flip, k=k, verbose=False,
                        ref_cache=ms_knn_ref_cache, cache_dir=feat_cache_dir)
                    if score is None: raise RuntimeError(f'T{task_id}: validation expert {key} unavailable')
                    extra[key] = score
            result = eval_four_paths(backbone, heads, banks, loader, device, use_amp,
                seen_idx, num_known, num_coarse, global_to_coarse, global_to_local, local_to_global,
                proto_energy_T=args.proto_energy_T, use_bank=eval_use_bank, skip_A_fine=False,
                need_openset=True, idx_to_count=None, coarse_idx_to_count=None,
                consist_T=args.consist_T, return_scores=True, fusion_weights=None,
                extra_experts=extra, channels_last=use_channels_last)
            pack = result.get('_scores', {})
            if any(pack.get(k) is None for k in routes):
                raise RuntimeError(f'T{task_id}: validation requires all eight Full experts')
            return pack
        known = eval_validation(val_known_loader)
        labels = np.asarray(known['labels_fine'], dtype=np.int64)
        mask = labels >= 0
        val = {k: (np.asarray(v, dtype=np.float64)[mask]
                   if isinstance(v, np.ndarray) and len(v) == len(labels) else v)
               for k, v in known.items()}
        if not mask.all():
            raise RuntimeError('Known validation loader unexpectedly contains unknown samples')
        scores = eval_validation(val_loader)
        g2c = global_to_coarse.cpu().numpy()
        lc, lf = _extract_hier_logits_np(backbone, banks, val_known_loader, device, num_known, num_coarse,
            use_amp=use_amp, channels_last=use_channels_last)
        lc_all, lf_all = _extract_hier_logits_np(backbone, banks, val_loader, device, num_known, num_coarse,
            use_amp=use_amp, channels_last=use_channels_last)
        signals = compute_kcuf_signals(lc_all, lf_all, g2c, num_coarse, num_known)

        train_density = _density_gate(hmoe_train_feats, hmoe_train_feats,
            int(args.hmoe_k_neighbors), float(args.hmoe_alpha))
        train_labels = np.concatenate([batch[1].cpu().numpy() for batch in mean_loader]).astype(np.int64)
        if len(train_labels) != len(train_density): raise ValueError('Training density/label length mismatch')
        baseline = np.zeros(num_known, dtype=np.float64)
        for c in range(num_known):
            m = train_labels == c
            baseline[c] = np.mean(train_density[m]) if m.any() else np.median(train_density)
        density_raw = _density_gate(hmoe_train_feats, scores['feats_np'],
            int(args.hmoe_k_neighbors), float(args.hmoe_alpha))
        g_s = np.clip(density_raw / (baseline[np.asarray(scores['pred_B_fine'], dtype=np.int64)] + 1e-8), 0., 1.)
        matrix_val = np.stack([np.asarray(val[k], dtype=np.float64) for k in routes], axis=1)
        matrix_all = np.stack([np.asarray(scores[k], dtype=np.float64) for k in routes], axis=1)
        t_min = np.percentile(matrix_val, 5, axis=0); t_max = np.percentile(matrix_val, 95, axis=0)
        mat = np.clip((matrix_all - t_min) / (t_max - t_min + 1e-8), 0., 1.)
        data = dict(logits_c_val=lc, logits_f_val=lf, global_to_coarse=g2c,
                    rank_cons_test=_rank_norm(1.0-np.asarray(scores['consist_js'], dtype=np.float64)),
                    rank_fe_test=_rank_norm(signals['f_entropy_norm']),
                    rank_sc_test=_rank_norm(signals['soft_contradiction']))
        ctx = dict(routes=routes, matrix_norm=mat, dist_gate=g_s, g_s_test=g_s,
                   class_gate=np.zeros_like(g_s), danger_comb=np.zeros_like(g_s),
                   dist_gate_mode='g_s', class_gate_mode='danger', disable_dynamic_gates=False,
                   base_weights={})
        meta = dict(task_id=int(task_id), seed=int(args.seed), num_known=num_known, num_coarse=num_coarse,
                    dist_gate_sign=int(args.dist_gate_sign), class_gate_sign=int(args.class_gate_sign),
                    dist_gate_strength=float(args.dist_gate_strength), low_pct=float(args.low_pct), high_pct=float(args.high_pct),
                    dataset=_dataset_descriptor(args.data_path), seen_classes=list(seen_names))
        target = _validation_report_path(args.save_dir, task_id)
        report = run_validation_fine_tpe(None, None,
            os.path.join(os.path.dirname(target), f'fig_task{task_id}_fine_tpe_diagnostics'), args,
            validation_input=(meta, data, val, scores, ctx))
    for k in _TASK5_PARAM_FIELDS:
        setattr(args, k, int(report['best_parameters'][k]) if k.endswith('_sign') else float(report['best_parameters'][k]))
    print(f'[T{task_id} validation freeze] {ab_name}: {report["best_parameters"]}', flush=True)
    return report

def run_validation_fine_tpe(npz_path,meta_path,out_path,args,validation_input=None):
    """Optimize the five task-specific parameters on real validation data and save search reports."""
    if validation_input is None:
        raise ValueError('Legacy test cache cannot be searched. Export new real-validation parameters using the native Full run.')
    import time
    try:
        import optuna
    except ImportError as exc:
        raise RuntimeError('Fine-TPE requires Optuna: pip install optuna') from exc

    started=time.perf_counter()
    meta,data,val,scores,ctx=validation_input
    task_id=int(meta['task_id'])
    strength_min,strength_max,low_min,low_max,high_min,high_max=_task5_fine_tpe_ranges(args)
    objective=args.search_objective
    tpe_trials=int(args.tpe_trials)
    strength_step=float(args.tpe_strength_step)
    pct_step=float(args.tpe_pct_step)
    if tpe_trials<1:
        raise ValueError('--tpe_trials must be positive')
    if strength_step<=0 or pct_step<=0:
        raise ValueError('Fine-TPE steps must be positive')

    ck = np.asarray(scores['coarse_is_known'], bool);
    fk = np.asarray(scores['fine_is_known'], bool)
    kcuf_available = (np.unique(fk[ck]).size == 2)
    if not kcuf_available:
        print(f'[T{task_id} Fine-TPE] KCUF validation view has only one class; '
              f'KCUF metrics excluded from search.', flush=True)
    required_views = [ck, fk] + ([fk[ck]] if kcuf_available else [])
    if any(np.unique(v).size != 2 for v in required_views):
        raise ValueError(f'T{task_id} validation needs both known and unknown classes '
                         f'for Coarse and Fine' + (', and KCUF' if kcuf_available else ''))

    active_metrics = [k for k in _TASK5_METRICS if kcuf_available or not k.startswith('kcuf_')]
    active_objectives = [k for k in _TASK5_OBJECTIVES if kcuf_available or not k.startswith('kcuf_')]

    if objective in ('kcuf_auroc', 'kcuf_oscr') and not kcuf_available:
        raise ValueError(f'T{task_id} has no KCUF validation samples; '
                         f'choose joint/mean/coarse/fine objective')

    def _finalize_metrics(m):
        if not kcuf_available:
            m.pop('kcuf_auroc', None)
            m.pop('kcuf_oscr', None)
            m['mean_auroc'] = (m['coarse_auroc'] + m['fine_auroc']) / 2.0
            m['mean_oscr'] = (m['coarse_oscr'] + m['fine_oscr']) / 2.0
            m['joint'] = (m['coarse_auroc'] + m['fine_auroc']
                          + m['coarse_oscr'] + m['fine_oscr']) / 4.0
        return m

    calibrate, calibration_cache = _task5_calibrator(meta, data, val, ctx)

    ref_key=(int(meta['dist_gate_sign']),int(meta['class_gate_sign']),float(meta['dist_gate_strength']),
             _task5_number(meta['low_pct']),_task5_number(meta['high_pct']))
    ref_cal=calibrate(*ref_key[3:])
    if 'error' in ref_cal:
        raise RuntimeError('Reference validation calibration failed: '+ref_cal['error'])
    ref_replay=_s3_fuse_saved(ctx,*ref_key[:3],base_weights=ref_cal['weights'],danger=ref_cal['danger'])
    reference_metrics=_finalize_metrics(_task5_add_objectives(_sensitivity_metrics(scores,ref_replay)))

    records={}
    def evaluate(raw_key,source='fine_tpe'):
        key=_task5_key(*raw_key)
        if key in records:
            return records[key]
        row=dict(_task5_params(key),status='invalid',source=source,reason='')
        if not _task5_legal(key):
            row['reason']='nonnegative-weight constraint or overlapping tails'
            return row
        cal=calibrate(*key[3:])
        if 'error' in cal:
            row['reason']=cal['error']
        else:
            fused=_s3_fuse_saved(ctx,*key[:3],base_weights=cal['weights'],danger=cal['danger'])
            if not np.isfinite(fused).all():
                row['reason']='nonfinite fusion'
            else:
                metrics = _finalize_metrics(_task5_add_objectives(_sensitivity_metrics(scores, fused)))
                if all(np.isfinite(metrics[k]) for k in active_metrics):
                    row.update(metrics, status='ok')
                else:
                    row['reason'] = 'one or more metrics undefined'
        records[key]=row
        if len(records)%50==0:
            print(f'[T{task_id} Fine-TPE] {len(records)} unique evaluations, {time.perf_counter()-started:.1f}s',flush=True)
        return row

    fine_strength_values=_task5_lattice_values(strength_min,strength_max,strength_step,'strength')
    fine_low_values=_task5_lattice_values(low_min,low_max,pct_step,'low_pct')
    fine_high_values=_task5_lattice_values(high_min,high_max,pct_step,'high_pct')
    valid_tail_pair_count=sum(1 for l in fine_low_values for h in fine_high_values if l+h<100)
    unique_strength_sign_pairs=set()
    for sign in (-1,1):
        sign_max=min(strength_max,1.0 if sign<0 else 6.0)
        if sign_max<strength_min-1e-12:
            continue
        sign_values_for_strength=_task5_lattice_values(strength_min,sign_max,strength_step,'strength/sign')
        for coefficient in sign_values_for_strength:
            effective_sign=1 if float(coefficient)==0.0 else sign
            unique_strength_sign_pairs.add((effective_sign,_task5_number(coefficient)))
    fine_lattice_candidate_count=len(unique_strength_sign_pairs)*2*valid_tail_pair_count
    if fine_lattice_candidate_count<1:
        raise ValueError('Fine-TPE has no legal candidate combinations')

    print(f'[T{task_id} Fine-TPE] standalone full-range Bayesian search; no warm start; '
          f'objective={objective}; REAL VALIDATION ONLY',flush=True)
    print(f'[T{task_id} Fine-TPE] search space:',json.dumps({
        'density_gate_coefficient_nonnegative':[strength_min,strength_max,strength_step],
        'density_gate_coefficient_by_sign':{'sign_+1':[strength_min,min(strength_max,6.0)],
                                            'sign_-1':[strength_min,min(strength_max,1.0)]},
        'pseudo_ood_lower_pct':[low_min,low_max,pct_step],
        'pseudo_id_upper_pct':[high_min,high_max,pct_step],
        'legal_unique_candidates':fine_lattice_candidate_count,
        'trials':tpe_trials,'warm_start':False},ensure_ascii=False),flush=True)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=int(args.search_seed)))

    def trial_objective(trial):
        density_sign=trial.suggest_categorical('dist_gate_sign',[-1,1])
        danger_sign=trial.suggest_categorical('class_gate_sign',[-1,1])
        coefficient_max=min(strength_max,1.0 if density_sign<0 else 6.0)
        if coefficient_max<strength_min-1e-12:
            raise optuna.TrialPruned('no legal coefficient range for selected Density Gate sign')

        coefficient_name=('density_gate_coefficient_negative' if density_sign<0
                          else 'density_gate_coefficient_positive')
        coefficient=trial.suggest_float(coefficient_name,strength_min,coefficient_max,step=strength_step)
        low=trial.suggest_float('pseudo_ood_lower_pct',low_min,low_max,step=pct_step)
        high=trial.suggest_float('pseudo_id_upper_pct',high_min,high_max,step=pct_step)
        key=_task5_key(density_sign,danger_sign,coefficient,low,high)
        if not _task5_legal(key):
            raise optuna.TrialPruned('illegal sign/strength or overlapping pseudo-tail percentages')
        row=evaluate(key,'fine_tpe')
        if row['status']!='ok':
            raise optuna.TrialPruned(row.get('reason','invalid metrics'))
        return float(row[objective])

    study.optimize(trial_objective,n_trials=tpe_trials,n_jobs=1,show_progress_bar=False)
    from optuna.trial import TrialState
    tpe_trial_summary={
        'trials_requested':int(tpe_trials),
        'trials_total':int(len(study.trials)),
        'trials_completed':int(sum(t.state==TrialState.COMPLETE for t in study.trials)),
        'trials_pruned':int(sum(t.state==TrialState.PRUNED for t in study.trials)),
        'trials_failed':int(sum(t.state==TrialState.FAIL for t in study.trials)),
        'unique_evaluated_candidates':int(len(records)),
        'legal_unique_candidates_in_lattice':int(fine_lattice_candidate_count),
    }

    def ranked():
        return sorted(((k,r) for k,r in records.items() if r['status']=='ok'),
                      key=lambda kr:(-kr[1][objective],-kr[1]['joint'],kr[0]))

    search_ranked=ranked()
    if not search_ranked:
        raise RuntimeError('Standalone Fine-TPE produced no valid candidate; inspect pruned trials and calibration')
    best_key,best=search_ranked[0]
    search_candidate_keys=[k for k,_ in search_ranked]
    search_best_key,search_best=best_key,best
    search_unique_evaluated=int(len(records))

    trial_history = []
    trial_attempts = []
    for trial in study.trials:
        item = {
            'trial_number': int(trial.number),
            'state': trial.state.name,
            'value': float(trial.value) if trial.value is not None else None,
        }
        params = dict(trial.params)
        density_sign = params.get('dist_gate_sign')
        danger_sign = params.get('class_gate_sign')
        coefficient = params.get('density_gate_coefficient_negative',
                                 params.get('density_gate_coefficient_positive'))
        low_value = params.get('pseudo_ood_lower_pct')
        high_value = params.get('pseudo_id_upper_pct')
        if None not in (density_sign, danger_sign, coefficient, low_value, high_value):
            key = _task5_key(density_sign, danger_sign, coefficient, low_value, high_value)
            item.update(_task5_params(key))
            row = records.get(key)
            if trial.state == TrialState.COMPLETE and row and row.get('status') == 'ok':
                for metric in active_metrics:
                    item[metric] = float(row[metric])
                item['mean_auroc'] = float(row['mean_auroc'])
                item['mean_oscr'] = float(row['mean_oscr'])
                item['joint'] = float(row['joint'])
                trial_history.append(item)
        trial_attempts.append(item)
    if not trial_history:
        raise RuntimeError('Fine-TPE completed no valid trial')

    result_dir=os.path.dirname(out_path) or '.'
    os.makedirs(result_dir,exist_ok=True)
    ordered=[r for _,r in ranked()]
    invalid=[r for r in records.values() if r['status']!='ok']
    _task5_csv(os.path.join(result_dir,f'task{task_id}_fine_tpe_all.csv'),ordered+invalid)
    _task5_csv(os.path.join(result_dir,f'task{task_id}_fine_tpe_top20.csv'),ordered[:20])
    pareto=_task5_pareto(ordered, metrics=active_metrics)
    _task5_csv(os.path.join(result_dir,f'task{task_id}_fine_tpe_pareto.csv'),pareto)
    trial_fields = ['trial_number', 'state', 'value'] + list(_TASK5_PARAM_FIELDS) + active_metrics + ['mean_auroc',
                                                                                                      'mean_oscr',
                                                                                                      'joint']
    with open(os.path.join(result_dir, f'task{task_id}_fine_tpe_trials.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=trial_fields, extrasaction='ignore')
        writer.writeheader()
        for row in trial_history:
            writer.writerow(row)
    cal=calibrate(*best_key[3:])
    search_stage_rows=[records[k] for k in search_candidate_keys if k in records]
    best_by_search_stage={k:max(search_stage_rows,key=lambda r:r[k]) for k in active_metrics}

    report=dict(
        task_id=task_id,seed=int(meta['seed']),scope='real_validation_only',ablation='full',
        data_path=os.path.realpath(args.data_path),seen_classes=meta['seen_classes'],
        reuse_s3_dir=os.path.realpath(args.reuse_s3_dir) if args.reuse_s3_dir else None,
        warning='Real known/unknown validation labels rank candidates; test data are not used for selection.',
        method='fine_tpe',objective=objective,requested_trials=tpe_trials,
        search_seed=int(args.search_seed),
        possible_unique_combinations=int(fine_lattice_candidate_count),
        evaluated_unique_combinations=int(len(records)),
        search_unique_evaluated_candidates=search_unique_evaluated,
        search_stage_unique_valid_evaluations=int(len(search_candidate_keys)),
        valid_evaluations=len(ordered),invalid_evaluations=len(invalid),
        calibration_pairs_computed=len(calibration_cache),pareto_count=len(pareto),
        elapsed_seconds=time.perf_counter()-started,
        original_parameters=_task5_params(ref_key),original_metrics=reference_metrics,
        best_parameters=_task5_params(best_key),
        best_metrics={k:float(best[k]) for k in active_metrics},
        search_best_parameters=_task5_params(search_best_key),
        search_best_metrics={k:float(search_best[k]) for k in active_metrics},
        search_best_candidate_count=int(len(search_candidate_keys)),
        best_by_objective=best_by_search_stage,
        best_expert_weights={k:float(v) for k,v in cal['weights'].items()},
        best_danger_weights=cal['signal_weights'],
        metric_delta_vs_original={k:float(best[k]-reference_metrics[k]) for k in active_metrics},
        fine_tpe={
            'sampler':'Optuna TPESampler','warm_start':False,
            'density_gate_coefficient_nonnegative':True,
            'density_gate_coefficient_range':[strength_min,strength_max],
            'density_gate_coefficient_step':strength_step,
            'density_gate_coefficient_by_sign':{
                'sign_+1':[strength_min,min(strength_max,6.0)],
                'sign_-1':[strength_min,min(strength_max,1.0)]},
            'pseudo_ood_lower_pct_range':[low_min,low_max],
            'pseudo_id_upper_pct_range':[high_min,high_max],
            'percentile_step':pct_step,
            'post_search_candidate_evaluations':0,
            **tpe_trial_summary,
        })
    cached_dataset=meta.get('dataset') or {}
    dataset_id=cached_dataset.get('dataset_id') or _resolve_dataset_identity(args.save_dir) or _resolve_dataset_identity(args.data_path)
    report['dataset']=_dataset_descriptor(dataset_id or args.data_path)
    report['academic_best_parameters']=_academic_parameters(report['best_parameters'])
    report['academic_original_parameters']=_academic_parameters(report['original_parameters'])
    report['academic_search_best_parameters']=_academic_parameters(report['search_best_parameters'])
    report['search_candidate_parameters']=[_task5_params(k) for k in search_candidate_keys]

    report['trial_history']=trial_history
    report['trial_attempts']=trial_attempts

    with open(os.path.join(result_dir,f'task{task_id}_fine_tpe_best.json'),'w',encoding='utf-8') as f:
        json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(f'[T{task_id} Fine-TPE] best validation parameters:',json.dumps(report['academic_best_parameters'],ensure_ascii=False),flush=True)
    print(f'[T{task_id} Fine-TPE] best validation metrics:',json.dumps(report['best_metrics'],ensure_ascii=False),flush=True)
    print(f'[T{task_id} Fine-TPE] legal fine-lattice candidates {fine_lattice_candidate_count}; '
          f'unique TPE-evaluated candidates {search_unique_evaluated}; '
          f'completed TPE trials saved {len(trial_history)}; '
          f'proposals {tpe_trials}; no Grid or post-search parameter sweep; '
          f'outputs: {result_dir}; parameters frozen before native test evaluation',flush=True)
    return report

def _paper_dataset_name(dataset_name_or_path):
    return _dataset_descriptor(dataset_name_or_path)['display_name']

def _paper_task_paths(root,task):
    return (os.path.join(root,'plot_data',f'task{task}_plot_data.npz'),
            os.path.join(root,'plot_data',f'task{task}_plot_meta.json'))

def _paper_csv_list(s):
    return [x.strip() for x in str(s or '').split(',') if x.strip()]

def _paper_calibrated_task(root,task,params):

    meta,data,val,scores,ctx=_task5_load_search_data(*_paper_task_paths(root,task))
    calibrate,_=_task5_calibrator(meta,data,val,ctx)
    ref=(int(meta['dist_gate_sign']),int(meta['class_gate_sign']),float(meta['dist_gate_strength']),
         _task5_number(meta['low_pct']),_task5_number(meta['high_pct']))
    base=_s3_fuse_saved(ctx,*ref[:3])
    if not np.allclose(base,data['fused_score'],rtol=1e-6,atol=1e-7):
        raise RuntimeError(f'T{task}: original fusion replay mismatch')
    oldcal=calibrate(*ref[3:])
    if 'error' in oldcal: raise RuntimeError(f'T{task}: native calibration failed: '+oldcal['error'])
    baseline=_s3_fuse_saved(ctx,*ref[:3],base_weights=oldcal['weights'],danger=oldcal['danger'])
    if not np.allclose(base,baseline,rtol=1e-6,atol=1e-7):
        raise RuntimeError(f'T{task}: original threshold calibration replay mismatch')
    key=(int(params['dist_gate_sign']),int(params['class_gate_sign']),float(params['dist_gate_strength']),
         _task5_number(params['low_pct']),_task5_number(params['high_pct']))
    if not _task5_legal(key): raise ValueError('Invalid selected parameter combination: '+str(key))
    cal=calibrate(*key[3:])
    if 'error' in cal: raise RuntimeError(f'T{task}: selected thresholds failed: '+cal['error'])
    fused,inst,dist,cls=_s3_fuse_saved(ctx,*key[:3],base_weights=cal['weights'],danger=cal['danger'],return_details=True)
    if not np.isfinite(fused).all() or not np.isfinite(inst).all() or (inst < -1e-10).any():
        raise RuntimeError(f'T{task}: invalid diagnostic fusion')
    updated=dict(meta,**_task5_params(key),base_weights={k:float(v) for k,v in cal['weights'].items()},
                 expert_pseudo_ood_aucs=cal['expert_aucs'],signal_weights=cal['signal_weights'],
                 signal_pseudo_ood_aucs=cal['signal_aucs'],parameter_scope='per-task validation frozen')
    return dict(meta=meta,updated=updated,ctx=ctx,calibrate=calibrate,val=val,scores=scores,
                data=data,key=key,reference_key=ref,reference=base,fused=fused,
                inst=inst,dist=dist,cls=cls,danger=cal['danger'])

def _paper_check_report(report,replay):
    if (int(report['task_id']) != int(replay['meta']['task_id'])
            or int(report['seed']) != int(replay['meta']['seed'])
            or report.get('scope') != 'real_validation_only'):
        raise ValueError('Validation report task/seed/scope differs from native cache')
    if _task5_key(*(report['best_parameters'][k] for k in _TASK5_PARAM_FIELDS)) != _task5_key(*replay['reference_key']):
        raise ValueError('Native cache was not evaluated with its frozen validation parameters')
    for actual,expected in ((replay['updated']['base_weights'],report['best_expert_weights']),
                            (replay['updated']['signal_weights'],report['best_danger_weights'])):
        if set(actual)!=set(expected) or any(not np.isclose(actual[k],expected[k],rtol=1e-6,atol=1e-8) for k in expected):
            raise ValueError('Native validation calibration differs from search report')
    if not np.allclose(replay['reference'],replay['fused'],rtol=1e-6,atol=1e-7):
        raise ValueError('Native frozen fusion replay mismatch')

def _paper_apply_best(args,current,report,out):
    rows=[]; updated=[]; errors={}; per_task={}; t5=None
    for d in current:
        t=int(d['task_id'])
        r_report,_ = _read_validation_report(args.save_dir,t,args)
        params=r_report['best_parameters']; per_task[str(t)]=params

        r=_paper_calibrated_task(args.save_dir,t,params)
        _paper_check_report(r_report,r)
        if t==5: t5=r
        updated.append(dict(d,_meta=r['updated'],fused_score=r['fused'],instance_w=r['inst'],
                            dist_gate=r['dist'],class_gate=r['cls'],danger_comb=r['danger']))
        row=dict(task=t,status='ok',**params)
        for k in _TASK5_OBJECTIVES:
            row['validation_' + k] = r_report['best_metrics'].get(k, None)
        rows.append(row)
        print(f'[plots] T{t}: verified native frozen validation parameters')
    if t5 is None: raise ValueError('T5 native plot data missing')
    _task5_csv(os.path.join(out,'selected_parameters_task_metrics.csv'),rows,
               ['task','status']+list(_TASK5_PARAM_FIELDS)+['validation_'+k for k in _TASK5_OBJECTIVES])
    with open(os.path.join(out,'selected_parameters_replay.json'),'w',encoding='utf-8') as f:
        json.dump(dict(scope='real_validation_only',parameters_by_task=per_task,seed=int(args.seed),
                       replayed_tasks=[int(d['task_id']) for d in updated],errors=errors),f,indent=2)
    return updated,t5,errors

def _paper_copy_search_artifacts(path,out):
    root=os.path.dirname(os.path.abspath(path))

    for name in ('task5_fine_tpe_best.json','task5_fine_tpe_all.csv',
                 'task5_fine_tpe_top20.csv','task5_fine_tpe_pareto.csv',
                 'task5_fine_tpe_trials.csv'):
        src=path if name=='task5_fine_tpe_best.json' else os.path.join(root,name)
        dst=os.path.join(out,name)
        if os.path.isfile(src) and os.path.abspath(src)!=os.path.abspath(dst): shutil.copy2(src,dst)

def _paper_paths(args,max_task):
    parent=os.path.dirname(os.path.abspath(args.save_dir)); leaf=os.path.basename(os.path.normpath(args.save_dir))
    import re
    m=re.search(r'seed(\d+)',leaf); seed=m.group(1) if m else str(args.seed)
    baseline_candidates=[]
    if args.plot_baseline_dir:
        baseline_candidates.append(args.plot_baseline_dir)
    baseline_candidates.extend(_paper_csv_list(args.plot_rmatrix_baseline_dirs))
    baseline_candidates.extend([os.path.join(parent,f'baseline_seed{seed}_plot_export'),
                                os.path.join(parent,f'baseline_seed{seed}_integrated_figures'),
                                os.path.join(parent,f'baseline_seed{seed}')])

    baseline=next((x for x in baseline_candidates if os.path.isdir(os.path.join(x,'plot_data'))),
                  args.plot_baseline_dir if args.plot_baseline_dir else '')
    model=args.reuse_s3_dir or next((x for x in (os.path.join(parent,f'full_seed{seed}'),args.save_dir)
                                    if os.path.isfile(os.path.join(x,'task_0.pth'))),args.save_dir)
    stage_candidates=[x for x in (args.plot_stage_dir,args.save_dir,model,args.a_cache_dir) if x]

    stage_dir=stage_candidates[0]; best_n=-1
    for x in stage_candidates:
        path=os.path.join(x,f'stage_features_task{max_task}.npz')
        if not os.path.isfile(path): continue
        try:
            with np.load(path,allow_pickle=False) as z:
                n=sum(f'stage{i}_feats' in z and f'stage{i}_labels' in z for i in (1,2,3))
            if n>best_n: stage_dir=x; best_n=n
        except Exception: continue
    bd=_paper_csv_list(args.plot_rmatrix_baseline_dirs); fd=_paper_csv_list(args.plot_rmatrix_full_dirs)
    if not bd and not fd:

        for v in ('42','123','2024'):
            b=os.path.join(parent,f'baseline_seed{v}'); f=os.path.join(parent,f'full_seed{v}')
            if v==seed:
                if baseline and os.path.isfile(os.path.join(baseline,f'R_matrix_fine_task{max_task}.npy')): b=baseline
                if os.path.isfile(os.path.join(args.save_dir,f'R_matrix_fine_task{max_task}.npy')): f=args.save_dir
            if os.path.isfile(os.path.join(b,f'R_matrix_fine_task{max_task}.npy')) and os.path.isfile(os.path.join(f,f'R_matrix_fine_task{max_task}.npy')):
                bd.append(b); fd.append(f)
    if bool(bd)!=bool(fd) or len(bd)!=len(fd):
        print('[plots][warn] R matrices require paired baseline/full paths in the same seed order')
        bd=[]; fd=[]
    return baseline,model,stage_dir,bd,fd


def _plot_table(path, rows):
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    if any(k in fields for k in _TASK5_PARAM_FIELDS):
        _task5_csv(path, rows, fields)
    else:
        with open(path,'w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def _loader_plot_ids(loader, expected):
    if loader is None: return None
    try:
        from torch.utils.data import SequentialSampler
        if not isinstance(loader.sampler, SequentialSampler) or loader.drop_last: return None
        def paths(ds):
            samples=getattr(ds,'samples',None)
            if samples is not None and len(samples)==len(ds):
                result=[]
                for v in samples:
                    x=v[0] if isinstance(v,(tuple,list)) else v
                    if not isinstance(x,(str,os.PathLike)): return None
                    result.append(os.path.realpath(x))
                return result
            parts=getattr(ds,'datasets',None)
            if parts is None: return None
            nested=[paths(x) for x in parts]
            if any(x is None for x in nested): return None
            return [x for part in nested for x in part]
        ids=paths(loader.dataset)
        if ids is not None and len(ids)==expected and len(set(ids))==expected: return np.asarray(ids,dtype=str)
    except Exception: pass
    return None

def _bank_plot_types(bank, prototypes, labels):
    try:
        p=np.asarray(prototypes); c=np.asarray(labels).ravel().astype(int); state=bank.state_dict()

        keys=[k for k in ('anchors','anchor','anchor_protos','anchor_prototypes') if k in state]
        if len(keys)!=1 or p.ndim!=2 or len(p)!=len(c) or not len(p): return None
        a=state[keys[0]].detach().cpu().numpy()
        if a.ndim!=2 or a.shape[1]!=p.shape[1] or c.min()<0 or c.max()>=len(a): return None
        def normalize(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
        pn,an=normalize(p),normalize(a)
        typ=np.full(len(p),'sub',dtype='<U6')
        for label in np.unique(c):
            ix=np.flatnonzero(c==label); match=ix[np.linalg.norm(pn[ix]-an[label],axis=1)<1e-5]
            if len(match)!=1: return None
            typ[match[0]]='anchor'
        return typ
    except Exception: return None

def _run_reuse_to_plot_pipeline(dataset_name):
    """Export Baseline and Full resources using existing checkpoints without rendering figures."""
    from pathlib import Path

    project = Path(__file__).resolve().parent
    script = Path(__file__).resolve()
    if dataset_name == 'cub128':
        model_root = Path('/root/autodl-tmp/MPC_HOSE/runs_v2/cub128')
        data_root = Path('/root/autodl-tmp/MPC_HOSE/data/CUB-Order-Family-HLT-128')
        config = project / 'cub128_lt.yaml'
        display_name = 'CUB-200-HLT'
        dataset_id = 'cub200_hlt'
    elif dataset_name == 'cifar100':
        model_root = Path('/tmp/1/cifar100')
        data_root = Path('/root/autodl-tmp/datasets/cifar100_seed42_lt_images')
        config = project / 'cifar100_lt.yaml'
        display_name = 'CIFAR-100-HLT'
        dataset_id = 'cifar100_hlt'
    else:
        raise ValueError(f'Unsupported pipeline dataset: {dataset_name}')

    seed = 42
    baseline_model = model_root / 'baseline_seed42'
    full_model = model_root / 'full_seed42'
    baseline_export = model_root / 'baseline_seed42_plot_export'
    full_export = model_root / 'full_seed42_integrated_figures_validation'
    log_path = model_root / f'{dataset_name}_reuse_to_plot.log'

    if not config.is_file():
        raise FileNotFoundError(f'Config not found: {config}')
    if not data_root.is_dir():
        raise FileNotFoundError(f'Dataset directory not found: {data_root}')
    if not script.is_file():
        raise FileNotFoundError(f'Plotting script not found: {script}')

    for label, model_dir in (('Baseline', baseline_model), ('Full', full_model)):
        missing = [str(model_dir / f'task_{task}.pth') for task in range(6)
                   if not (model_dir / f'task_{task}.pth').is_file()]
        if missing:
            raise FileNotFoundError(label + ' checkpoint(s) missing:\n  ' + '\n  '.join(missing))

    baseline_export.mkdir(parents=True, exist_ok=True)
    full_export.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = '4'
    env['MKL_NUM_THREADS'] = '4'
    env['PYTHONUNBUFFERED'] = '1'

    def run_step(log, label, command):
        print('\n' + '=' * 88, file=log, flush=True)
        print('[PIPELINE] ' + label, file=log, flush=True)
        print('[COMMAND] ' + subprocess.list2cmdline(command), file=log, flush=True)
        print('=' * 88, file=log, flush=True)
        subprocess.run(command, cwd=str(project), env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
        print('[PIPELINE] completed: ' + label, file=log, flush=True)

    def common_args():
        return ['--config', str(config), '--data_path', str(data_root),
                '--seed', str(seed), '--no_duplicate_model_assets', '1']

    def clear_native_plot_cache(export_dir):
        pdir = export_dir / 'plot_data'
        pdir.mkdir(parents=True, exist_ok=True)

        for pattern in ('task*_plot_data.npz', 'task*_plot_meta.json'):
            for path in pdir.glob(pattern):
                path.unlink()

    def native_plot_cache_valid(export_dir, expected_ablation):
        for task in range(6):
            npz = export_dir / 'plot_data' / f'task{task}_plot_data.npz'
            meta_path = export_dir / 'plot_data' / f'task{task}_plot_meta.json'
            if not npz.is_file() or npz.stat().st_size == 0:
                return False
            if not meta_path.is_file() or meta_path.stat().st_size == 0:
                return False
            try:
                meta = json.loads(meta_path.read_text(encoding='utf-8'))
                if meta.get('ablation') != expected_ablation:
                    return False
                if int(meta.get('seed', -1)) != seed:
                    return False
                if (meta.get('dataset') or {}).get('dataset_id') != dataset_id:
                    return False
            except Exception:
                return False
        return True

    def reports_valid(report_root):
        expected_model = os.path.realpath(full_model)
        expected_data = os.path.realpath(data_root)
        for task in range(6):
            path = report_root / 'fine_tpe' / f'task{task}' / f'task{task}_fine_tpe_best.json'
            if not path.is_file():
                return False
            try:
                report = json.loads(path.read_text(encoding='utf-8'))
                if report.get('scope') != 'real_validation_only': return False
                if report.get('method') != 'fine_tpe': return False
                if report.get('ablation') != 'full': return False
                if int(report.get('task_id', -1)) != task: return False
                if int(report.get('seed', -1)) != seed: return False
                if report.get('data_path') != expected_data: return False
                if report.get('fine_tpe', {}).get('warm_start') is not False: return False
                if not report.get('trial_history'): return False
                source_model = report.get('reuse_s3_dir')

                if source_model and source_model != expected_model: return False
                if not isinstance(report.get('best_parameters'), dict): return False
            except Exception:
                return False
        return True

    with open(log_path, 'w', encoding='utf-8', buffering=1) as log:
        print(f'[PIPELINE] dataset={dataset_name}', file=log, flush=True)
        print(f'[PIPELINE] script={script}', file=log, flush=True)
        print(f'[PIPELINE] existing Baseline/Full checkpoints verified; no model training will be started.', file=log, flush=True)
        print(f'[PIPELINE] log={log_path}', file=log, flush=True)

        if native_plot_cache_valid(baseline_export, 'baseline'):
            print('[PIPELINE] Baseline T0-T5 cache already valid; skipping duplicate evaluation.', file=log, flush=True)
        else:
            clear_native_plot_cache(baseline_export)
            baseline_cmd = [sys.executable, '-u', str(script), *common_args(),
                '--ablation', 'baseline',
                '--reuse_s3_dir', str(baseline_model),
                '--save_dir', str(baseline_export),
                '--plot_export_data', '1',
                '--plot_capture_stage_features', '0']
            run_step(log, '1/3 Baseline S3 reuse -> native T0-T5 plot_data', baseline_cmd)
            if not native_plot_cache_valid(baseline_export, 'baseline'):
                raise RuntimeError('Baseline export finished but T0-T5 NPZ/metadata validation failed.')
        print('[PIPELINE] Baseline T0-T5 plot resources verified.', file=log, flush=True)

        report_root = None
        if reports_valid(full_export):
            report_root = full_export
        elif reports_valid(full_model):
            report_root = full_model

        full_ready = native_plot_cache_valid(full_export, 'full') and reports_valid(full_export)
        if full_ready:
            print('[PIPELINE] Full T0-T5 cache and six Fine-TPE reports already valid; skipping duplicate evaluation/search.', file=log, flush=True)
        else:
            clear_native_plot_cache(full_export)
            full_cmd = [sys.executable, '-u', str(script), *common_args(),
                '--ablation', 'full',
                '--reuse_s3_dir', str(full_model),
                '--save_dir', str(full_export),
                '--plot_export_data', '1',
                '--plot_capture_stage_features', '1',
                '--tpe_strength_min', '0', '--tpe_strength_max', '6',
                '--tpe_low_pct_min', '5', '--tpe_low_pct_max', '30',
                '--tpe_high_pct_min', '5', '--tpe_high_pct_max', '30',
                '--tpe_trials', '2000', '--tpe_strength_step', '0.01',
                '--tpe_pct_step', '0.5', '--search_objective', 'joint',
                '--search_seed', str(seed)]

            if report_root is not None:
                full_cmd += ['--full_params_dir', str(report_root)]
                print(f'[PIPELINE] Reusing six compatible validation Fine-TPE reports from {report_root}.', file=log, flush=True)
            else:
                print('[PIPELINE] No compatible six-task Fine-TPE reports found; run 2000 validation trials per task.', file=log, flush=True)
            run_step(log, '2/3 Full S3 reuse -> native T0-T5 plot_data + frozen validation parameters', full_cmd)
            if not native_plot_cache_valid(full_export, 'full'):
                raise RuntimeError('Full export finished but T0-T5 NPZ/metadata validation failed.')
            if not reports_valid(full_export):
                raise RuntimeError('Full export finished but six validation Fine-TPE reports are incomplete/incompatible.')
        print('[PIPELINE] Full T0-T5 plot resources and validation reports verified.', file=log, flush=True)

        print('SUCCESS: Baseline and Full resources exported and verified.', file=log, flush=True)

    print(f'[PIPELINE] finished. Log: {log_path}')
    print(f'[PIPELINE] Full resources: {full_export}')

if __name__ == '__main__':
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    main()
