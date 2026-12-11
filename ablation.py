import os, sys, json, argparse, warnings
import contextlib
import gc
from io import StringIO
from collections import defaultdict

import numpy as np
import torch
import torch.optim as optim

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

def parse_args():
    """Parse command-line options for the experiment."""
    p = argparse.ArgumentParser(
        'MPC-HMoE fresh-training experiments and ablations',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    g_cfg = p.add_argument_group('Config')
    g_cfg.add_argument('--config', type=str, default='')

    g_ab = p.add_argument_group('Ablation')
    g_ab.add_argument(
        '--ablation', type=str, default='full',
        choices=sorted(ABLATION_SPECS.keys()))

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
    g_os.add_argument('--low_pct', type=float, default=20)
    g_os.add_argument('--high_pct', type=float, default=20)
    g_os.add_argument('--amp_list', type=str, default='10,20,30,50,100,200')

    g_os.add_argument('--dist_gate_sign', type=int, choices=[-1, 1], default=1)
    g_os.add_argument('--class_gate_sign', type=int, choices=[-1, 1], default=1)
    g_os.add_argument('--dist_gate_strength', type=float, default=1.0)

    g_ms = p.add_argument_group('MS-KNN')
    g_ms.add_argument('--ms_knn_scales', type=str, default='1.0,0.85,1.15')
    g_ms.add_argument('--ms_knn_hflip', type=int, default=1, choices=[0, 1])
    g_ms.add_argument('--ms_knn_k', type=int, default=20)

    p.set_defaults(task_hmoe_params=None)

    return p.parse_args()

def _apply_task_hmoe_parameters(args, task_id):
    """Load the five frozen validation-selected parameters for the current task."""
    task_params = getattr(args, 'task_hmoe_params', None)
    if not isinstance(task_params, dict):
        raise ValueError(
            'Missing openset.task_hmoe_params in the dataset YAML; '
            'expected six T0-T5 parameter arrays.')

    task_key = f'T{int(task_id)}'
    if task_key not in task_params:
        raise ValueError(f'Missing HMoE parameter array for {task_key} in the dataset YAML.')

    values = task_params[task_key]
    if not isinstance(values, (list, tuple)) or len(values) != 5:
        raise ValueError(
            f'{task_key} must contain five values in this order: '
            '[dist_gate_sign, class_gate_sign, dist_gate_strength, low_pct, high_pct].')

    try:
        dist_sign_raw = float(values[0])
        class_sign_raw = float(values[1])
        strength = float(values[2])
        low_pct = float(values[3])
        high_pct = float(values[4])
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid HMoE parameter values for {task_key}: {values}') from exc

    numeric = np.asarray(
        [dist_sign_raw, class_sign_raw, strength, low_pct, high_pct],
        dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError(f'{task_key} HMoE parameters contain NaN/Inf: {values}')
    if dist_sign_raw not in (-1.0, 1.0) or class_sign_raw not in (-1.0, 1.0):
        raise ValueError(f'{task_key} gate signs must each be exactly -1 or +1: {values}')
    dist_sign = int(dist_sign_raw)
    class_sign = int(class_sign_raw)
    if not (0.0 <= strength <= 6.0):
        raise ValueError(f'{task_key} dist_gate_strength must be in [0, 6]: {strength}')
    if not (0.0 <= low_pct <= 100.0 and 0.0 <= high_pct <= 100.0):
        raise ValueError(f'{task_key} low_pct/high_pct must be in [0, 100]: {values}')

    args.dist_gate_sign = dist_sign
    args.class_gate_sign = class_sign
    args.dist_gate_strength = strength
    args.low_pct = low_pct
    args.high_pct = high_pct

    print(
        f'[HMoE task parameters] {task_key}: '
        f'dist_sign={dist_sign:+d}, class_sign={class_sign:+d}, '
        f'strength={strength:g}, low_pct={low_pct:g}, high_pct={high_pct:g}',
        flush=True)
    return dist_sign, class_sign

def _baseline_hmoe_danger_logits(scores_pack, num_coarse, num_fine, context):
    """Construct danger-gate logits from baseline classifier scores without prototype-bank inference."""
    if not isinstance(scores_pack, dict):
        raise RuntimeError(f'{context}: missing eval_four_paths score package')

    source = scores_pack.get('danger_logits_source')
    if source != 'hierarchical_classification_heads':
        raise RuntimeError(
            f'{context}: Baseline+HMoE requires classification-head Danger logits; '
            f'got source={source!r}. MPC banks are forbidden for this ablation.')

    coarse = scores_pack.get('danger_logits_coarse')
    fine = scores_pack.get('danger_logits_fine')
    if coarse is None or fine is None:
        raise RuntimeError(f'{context}: native classification-head Danger logits are missing')

    coarse = np.asarray(coarse, dtype=np.float32)
    fine = np.asarray(fine, dtype=np.float32)

    if coarse.ndim != 2 or coarse.shape[1] != int(num_coarse):
        raise RuntimeError(
            f'{context}: coarse logits shape {coarse.shape}; '
            f'expected (N, {int(num_coarse)})')
    if fine.ndim != 2 or fine.shape[1] != int(num_fine):
        raise RuntimeError(
            f'{context}: fine logits shape {fine.shape}; '
            f'expected (N, {int(num_fine)})')
    if coarse.shape[0] != fine.shape[0]:
        raise RuntimeError(f'{context}: coarse/fine Danger-logit sample counts differ')
    if not np.isfinite(coarse).all() or not np.isfinite(fine).all():
        raise RuntimeError(f'{context}: Danger logits contain NaN/Inf')
    if np.any(np.all(coarse <= -9999.0, axis=1)):
        raise RuntimeError(f'{context}: a sample has no seen coarse-class logit')
    if np.any(np.all(fine <= -9999.0, axis=1)):
        raise RuntimeError(f'{context}: a sample has no seen fine-class logit')

    return coarse, fine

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
                cli_set.add(name)
        SECTIONS = ['ablation', 'dataset', 'model', 'runtime',
                    'schedule', 'optim', 'replay', 'banks',
                    'openset', 'ms_knn']
        applied = 0
        for sec in SECTIONS:
            sub = cfg.get(sec) or {}
            if not isinstance(sub, dict):
                continue
            for k, v in sub.items():
                if v is None: continue
                if not hasattr(args, k): continue
                if k in cli_set: continue
                if k == 'save_dir' and (v == '' or v is None): continue
                setattr(args, k, v); applied += 1
        print(f'[Config] 已加载 {args.config}，覆盖 {applied} 个参数')

    ab_name = str(args.ablation).strip()
    if ab_name not in ABLATION_SPECS:
        raise ValueError(f'未知消融: {ab_name}')
    ab_spec = ABLATION_SPECS[ab_name]
    sspc_level = int(ab_spec['sspc_level'])
    enable_hmoe = ab_spec.get('enable_hmoe', True)
    ab_desc = ab_spec['desc']

    routing_mode = ab_spec.get('routing_mode', 'original')
    dist_gate_mode = ab_spec.get('dist_gate_mode', 'danger')
    class_gate_mode = ab_spec.get('class_gate_mode', 'danger')
    if not (0.0 <= args.dist_gate_strength <= 6.0):
        raise ValueError('--dist_gate_strength must be between 0 and 6')
    dist_gate_sign = int(args.dist_gate_sign)
    class_gate_sign = int(args.class_gate_sign)
    use_scheme_s3 = (routing_mode == 'dual_and_gate')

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
    if not use_dbscan_refresh:
        args.sat_refresh_every = 0

    print('=' * 78)
    print(f'[Ablation] mode = {ab_name}  ({ab_desc})')
    print(f'[Ablation] SSPC level       = {sspc_level}')
    print(f'[Ablation] Phase B 启用     = {use_phase_b}')
    print(f'[Ablation] HMOE 8 路融合     = {use_hmoe_fusion}')
    if use_scheme_s3:
        print(f'[S3] dist_gate={dist_gate_mode}, class_gate={class_gate_mode}')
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
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    use_amp = bool(args.amp) and device.type == 'cuda'
    use_scaler = use_amp and (args.amp_dtype != 'bf16')
    scaler = make_grad_scaler(enabled=use_scaler) if use_scaler else None
    rng = np.random.RandomState(args.seed)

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

        if show_openset and use_hmoe_fusion and use_scheme_s3:
            dist_gate_sign, class_gate_sign = _apply_task_hmoe_parameters(args, task_id)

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
        ms_knn_ref_cache = {}
        hmoe_train_feats = None
        extra_experts = {}
        four_b1 = None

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

        mean_ds = HierImageFolder(args.data_path, 'train', list(seen_names), class_to_idx,
                                   fine_to_coarse_idx, eval_tf, cache_images=cache_imgs)
        mean_loader = build_loader(mean_ds, args.eval_batch_size, False,
                                    max(2, min(args.num_workers, 4)),
                                    seed=args.seed + task_id, prefetch_factor=args.prefetch_factor)

        need_bank_init = use_phase_b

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

        if use_phase_b:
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

        phase_c_log_path = os.path.join(args.save_dir, f'phase_c_msknn_log_task{task_id}.txt')
        knn_assets_path = os.path.join(args.save_dir, f'knn_assets_task{task_id}.pth')

        log_buf = StringIO()
        with contextlib.redirect_stdout(log_buf):
            knn_assets = run_phase_c_knn(backbone, mean_loader, val_known_loader,
                                          device, use_amp, args, num_coarse)
            if knn_assets is not None:
                torch.save(knn_assets, knn_assets_path)
            del knn_assets
        with open(phase_c_log_path, 'w') as f:
            f.write(log_buf.getvalue())

        eval_use_bank = use_phase_b
        if ab_name == 'baseline_hmoe' and eval_use_bank:
            raise RuntimeError(
                'baseline_hmoe invariant violated: use_bank must be False; '
                'MPC prototype-bank inference is not permitted.')

        if show_openset and use_hmoe_fusion:
            print(f'\n  >>> [HMOE] 提取 seen-train 特征 ...')
            hmoe_train_feats = _extract_feats_np_for_hmoe(backbone, mean_loader, device, use_amp)

        print(f'\n  >>> [B1-post] 最终评估')

        if show_openset:
            if 'MS_KNN' not in exclude_experts:
                try:
                    ms_knn_test_score, _ = run_ms_knn_eval(
                        backbone, mean_loader, test_loader, device, use_amp,
                        scales=ms_knn_scales, use_hflip=bool(args.ms_knn_hflip),
                        k=int(args.ms_knn_k), verbose=False,
                        ref_cache=ms_knn_ref_cache,
                        cache_dir=None)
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
                        cache_dir=None)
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
            return_scores=need_scores, fusion_weights=None,
            extra_experts=extra_experts, channels_last=use_channels_last,
            return_danger_logits=(ab_name == 'baseline_hmoe'))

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
                        cache_dir=None)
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
                        cache_dir=None)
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
                channels_last=use_channels_last,
                return_danger_logits=(ab_name == 'baseline_hmoe'))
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
                        if ab_name == 'baseline_hmoe':
                            logits_c_test, logits_f_test = _baseline_hmoe_danger_logits(
                                scores_pack, num_coarse, num_known,
                                f'T{task_id} Baseline+HMoE test')
                            print('  [Danger Gate] source=Baseline hierarchical classification heads; MPC banks=False')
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
                            if ab_name == 'baseline_hmoe':
                                logits_c_val_sig, logits_f_val_sig = _baseline_hmoe_danger_logits(
                                    vp_known, num_coarse, num_known,
                                    f'T{task_id} Baseline+HMoE known validation')
                            else:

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
                                    (dist_gate_mode in ('g_s', 'min') or
                                     class_gate_mode in ('g_s', 'min')))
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

                        dist_gate = np.zeros_like(danger_comb)
                        class_gate = np.zeros_like(danger_comb)
                    else:
                        dist_gate = _get_gate(dist_gate_mode)
                        class_gate = _get_gate(class_gate_mode)

                    print(f'  [S3] dist_gate={dist_gate_mode}, class_gate={class_gate_mode}; '
                          f'mean=({dist_gate.mean():.3f}, {class_gate.mean():.3f})')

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
                            weight *= (1.0 + dist_gate_sign * args.dist_gate_strength * dist_gate)

                        elif expert_key in GROUP_PROTOTYPE:
                            weight *= (1.0 - class_gate)

                        elif expert_key in GROUP_CONSISTENCY:
                            weight *= (1.0 + class_gate_sign * class_gate)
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
            if fused_test is not None:
                fine_is_known = scores_pack['fine_is_known']
                coarse_is_known = scores_pack['coarse_is_known']
                pred_B_coarse = scores_pack['pred_B_coarse']
                pred_B_fine = scores_pack['pred_B_fine']
                coarse_known_np = scores_pack['labels_coarse']
                fine_np = scores_pack['labels_fine']

                auroc_c = _auroc_safe(fused_test, coarse_is_known)
                aupr_c = _aupr_in_safe(fused_test, coarse_is_known)
                oscr_c = (_au_oscr(fused_test, coarse_known_np, pred_B_coarse)
                          if show_openset else float('nan'))
                fpr_c = compute_fpr_at_tpr(fused_test, coarse_is_known, target_tpr=0.95)
                four_b1['Fused_coarse_auroc'] = auroc_c
                four_b1['Fused_coarse_aupr_in'] = aupr_c
                four_b1['Fused_coarse_oscr_ap'] = oscr_c
                four_b1['Fused_coarse_fpr_at_95tpr'] = fpr_c

                auroc_f = _auroc_safe(fused_test, fine_is_known)
                aupr_f = _aupr_in_safe(fused_test, fine_is_known)
                oscr_f = (_au_oscr(fused_test, fine_np, pred_B_fine)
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
                        'dist_gate_mode': dist_gate_mode,
                        'dist_gate_sign': dist_gate_sign,
                        'class_gate_sign': class_gate_sign,
                        'dist_gate_strength': float(args.dist_gate_strength),
                        'low_pct': float(args.low_pct), 'high_pct': float(args.high_pct),
                        'class_gate_mode': class_gate_mode,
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
            inc_A_coarse = compute_incremental_metrics(history, task_coarse_global,
                                                        pca_key='A_coarse_per_class_acc')
            inc_B_coarse = compute_incremental_metrics(history, task_coarse_global,
                                                        pca_key='B_coarse_per_class_acc')
            inc_A_fine = compute_incremental_metrics(history, task_fine_global,
                                                      pca_key='A_fine_per_class_acc')
            inc_B_fine = compute_incremental_metrics(history, task_fine_global,
                                                      pca_key='B_fine_per_class_acc')
            inc_coarse, coarse_src = _pick_best_inc(inc_A_coarse, inc_B_coarse, key='avg_acc')
            inc_fine, fine_src = _pick_best_inc(inc_A_fine, inc_B_fine, key='avg_acc')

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
                'dist_gate_mode': dist_gate_mode if use_scheme_s3 else None,
                'dist_gate_sign': dist_gate_sign if use_scheme_s3 else None,
                'class_gate_sign': class_gate_sign if use_scheme_s3 else None,
                'dist_gate_strength': float(args.dist_gate_strength) if use_scheme_s3 else None,
                'class_gate_mode': class_gate_mode if use_scheme_s3 else None,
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
        torch.save(ckpt_save, os.path.join(args.save_dir, f'task_{task_id}.pth'))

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
        del ms_knn_ref_cache, hmoe_train_feats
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

    print(f'\n[Done] ablation={ab_name}  saved to {args.save_dir}')

if __name__ == '__main__':
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    main()
