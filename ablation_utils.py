import os
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score

from utils import amp_autocast

GROUP_PROTOTYPE    = ['A_coarse', 'A_fine', 'B_coarse', 'B_fine']
GROUP_CONSISTENCY  = ['consist_cos', 'consist_js']
GROUP_DISTANCE     = ['MS_KNN', 'KNN_k1']
ALL_8 = GROUP_PROTOTYPE + GROUP_CONSISTENCY + GROUP_DISTANCE

def _to_device_cl(x, device, channels_last):
    x = x.to(device, non_blocking=True)
    if channels_last and x.dim() == 4:
        x = x.contiguous(memory_format=torch.channels_last)
    return x

def _orig(m):
    return getattr(m, '_orig_mod', m)

@torch.no_grad()
def _extract_feats_np_for_hmoe(backbone, loader, device, use_amp):
    backbone.eval()
    all_f = []
    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        with amp_autocast(enabled=use_amp):
            f = backbone.get_features(images).float()
        all_f.append(F.normalize(f, dim=1).cpu().numpy())
    if not all_f:
        feat_dim = int(getattr(_orig(backbone), 'feat_dim', 1024))
        return np.zeros((0, feat_dim), dtype=np.float32)
    return np.concatenate(all_f, 0)

def _density_gate(train_feats, test_feats, k_neighbors=10, alpha=2.0):
    """Estimate local feature density from training neighbors."""
    nn = NearestNeighbors(n_neighbors=int(k_neighbors),
                          metric='cosine').fit(train_feats)
    distances, _ = nn.kneighbors(test_feats)
    density_proxy = distances.mean(axis=1)
    d_min = float(np.percentile(density_proxy, 5))
    d_max = float(np.percentile(density_proxy, 95)) + 1e-8
    if d_max <= d_min:
        d_max = d_min + 1e-8
    density_norm = np.clip((density_proxy - d_min) / (d_max - d_min),
                           0.0, 1.0)
    return 1.0 - np.exp(-alpha * (1.0 - density_norm))

def compute_expert_confidence(vp, expert_keys, pct=(5, 95)):
    conf_list = []
    for k in expert_keys:
        if vp.get(k) is None:
            continue
        s = np.asarray(vp[k], dtype=np.float64)
        p_lo, p_hi = np.percentile(s, pct)
        s_norm = np.clip((s - p_lo) / (p_hi - p_lo + 1e-8), 0, 1)
        conf_list.append(s_norm)
    if not conf_list:
        return None
    return np.mean(conf_list, axis=0)

def build_pseudo_ood(vp, low_pct=20, high_pct=20, candidate_keys=None):
    """Construct pseudo-OOD and pseudo-ID labels from known validation scores."""
    keys = list(candidate_keys) if candidate_keys else list(ALL_8)
    conf = compute_expert_confidence(vp, keys)
    lo_thr = np.percentile(conf, low_pct)
    hi_thr = np.percentile(conf, 100 - high_pct)
    unk_mask = conf <= lo_thr
    known_mask = conf >= hi_thr
    valid = unk_mask | known_mask
    pseudo_label = np.zeros(len(conf), dtype=np.int8)
    pseudo_label[known_mask] = 1
    return pseudo_label, valid, conf

def eval_expert_on_pseudo(vp, k, pseudo_label, valid):
    if vp.get(k) is None:
        return None
    s = np.asarray(vp[k], dtype=np.float64)[valid]
    lab = pseudo_label[valid].astype(int)
    if lab.sum() < 3 or (~lab.astype(bool)).sum() < 3:
        return None
    try:
        return float(roc_auc_score(lab, s))
    except Exception:
        return None

def learn_tearing_and_weights(vp, low_pct=20, high_pct=20, T_inner=0.1,
                              candidate_keys=None,
                              fixed_class_weights=None):
    """Estimate expert reliability and weights from known-validation pseudo labels."""
    keys = list(candidate_keys) if candidate_keys else list(ALL_8)
    pseudo_label, valid, _ = build_pseudo_ood(
        vp, low_pct, high_pct, candidate_keys=keys)
    expert_aucs = {}
    for k in keys:
        a = eval_expert_on_pseudo(vp, k, pseudo_label, valid)
        if a is not None:
            expert_aucs[k] = a
    if not expert_aucs:
        return None, {}, {}, None, None
    tear_expert = max(expert_aucs, key=expert_aucs.get)

    if fixed_class_weights == 'uniform':
        class_keys = [k for k in keys if k not in GROUP_DISTANCE]
        if class_keys:
            cw = {k: 1.0 / len(class_keys) for k in class_keys}
        else:
            cw = {}
    else:
        class_cands = [k for k in keys
                       if k not in GROUP_DISTANCE and k != tear_expert
                       and k in expert_aucs]
        if class_cands:
            vals = np.array([expert_aucs[k] for k in class_cands])
            x = vals / max(T_inner, 1e-6)
            e = np.exp(x - x.max())
            soft = e / e.sum()
            cw = {k: float(soft[i]) for i, k in enumerate(class_cands)}
        else:
            cw = {}
    return tear_expert, cw, expert_aucs, pseudo_label, valid

def hmoe_router(test_scores, val_scores, train_feats, test_feats,
                routes_subset, distance_w, class_w, tear_expert, amp,
                k_neighbors=10, alpha=2.0, beta=3.0, tau=0.8,
                gamma=5.0, tau_c=0.5, use_density_gate=True,
                disable_tearing=False):
    """Combine expert scores through the configured routing and gating mechanism."""
    if not routes_subset:
        return None
    N = len(test_feats)
    if N == 0:
        return None

    if use_density_gate:
        gate = np.clip(
            _density_gate(train_feats, test_feats, k_neighbors, alpha),
            0.0, 1.0)
        density_suppress = gate
    else:
        gate = np.zeros(N, dtype=np.float64)
        density_suppress = np.ones(N, dtype=np.float64)

    has_A_coarse = 'A_coarse' in routes_subset
    has_B_coarse = 'B_coarse' in routes_subset
    has_A_fine = 'A_fine' in routes_subset
    has_B_fine = 'B_fine' in routes_subset

    a_c = np.asarray(test_scores.get('A_coarse', 0), dtype=np.float64)
    b_c = np.asarray(test_scores.get('B_coarse', 0), dtype=np.float64)
    a_f = np.asarray(test_scores.get('A_fine', 0), dtype=np.float64)
    b_f = np.asarray(test_scores.get('B_fine', 0), dtype=np.float64)

    if has_A_coarse and has_B_coarse:
        c_mean = (a_c + b_c) / 2.0
    elif has_B_coarse:
        c_mean = b_c
    elif has_A_coarse:
        c_mean = a_c
    else:
        c_mean = np.zeros(N)

    if has_A_fine and has_B_fine:
        f_mean = (a_f + b_f) / 2.0
    elif has_B_fine:
        f_mean = b_f
    elif has_A_fine:
        f_mean = a_f
    else:
        f_mean = np.zeros(N)

    va_c = np.asarray(val_scores.get('A_coarse', 0), dtype=np.float64)
    vb_c = np.asarray(val_scores.get('B_coarse', 0), dtype=np.float64)
    va_f = np.asarray(val_scores.get('A_fine', 0), dtype=np.float64)
    vb_f = np.asarray(val_scores.get('B_fine', 0), dtype=np.float64)

    if has_A_coarse and has_B_coarse:
        vc = (va_c + vb_c) / 2.0
    elif has_B_coarse:
        vc = vb_c
    elif has_A_coarse:
        vc = va_c
    else:
        vc = np.zeros(1)

    if has_A_fine and has_B_fine:
        vf = (va_f + vb_f) / 2.0
    elif has_B_fine:
        vf = vb_f
    elif has_A_fine:
        vf = va_f
    else:
        vf = np.zeros(1)

    if vc.size > 0 and float(np.std(vc)) > 1e-8:
        c_norm = (c_mean - np.mean(vc)) / (np.std(vc) + 1e-8)
    else:
        c_norm = np.zeros(N)
    if vf.size > 0 and float(np.std(vf)) > 1e-8:
        f_norm = (f_mean - np.mean(vf)) / (np.std(vf) + 1e-8)
    else:
        f_norm = np.zeros(N)
    tear_signal = c_norm - f_norm

    if disable_tearing:
        final_tear_gate = np.zeros(N, dtype=np.float64)
    else:
        tear_gate = 1.0 / (1.0 + np.exp(-beta * (tear_signal - tau)))
        coarse_conf = 1.0 / (1.0 + np.exp(-gamma * (c_norm - tau_c)))
        final_tear_gate = tear_gate * coarse_conf * density_suppress
    suppress = 1.0 - final_tear_gate

    instance_w = np.zeros((N, len(routes_subset)), dtype=np.float64)
    for i, k in enumerate(routes_subset):
        if k == tear_expert and not disable_tearing:
            instance_w[:, i] = final_tear_gate * amp
        elif k in GROUP_DISTANCE:
            instance_w[:, i] = (distance_w.get(k, 0.0)
                                * (1.0 + gate) * suppress)
        else:
            instance_w[:, i] = (class_w.get(k, 0.0)
                                * (1.0 - gate) * suppress)
    if instance_w.sum() < 1e-8:
        return None
    instance_w = instance_w / (instance_w.sum(axis=1, keepdims=True) + 1e-8)

    val_matrix = np.stack(
        [np.asarray(val_scores[k], dtype=np.float64) for k in routes_subset],
        axis=1)
    t_min = np.percentile(val_matrix, 5, axis=0)
    t_max = np.percentile(val_matrix, 95, axis=0) + 1e-8
    test_matrix = np.stack(
        [np.asarray(test_scores[k], dtype=np.float64) for k in routes_subset],
        axis=1)
    test_norm = np.clip((test_matrix - t_min) / (t_max - t_min), 0.0, 1.0)

    return np.sum(test_norm * instance_w, axis=1)

def select_amp_on_val(vp_known, hmoe_train_feats, cw, dw, tear_expert,
                      pseudo_label, valid, amps,
                      k_neighbors=10, alpha=2.0, beta=3.0, tau=0.8,
                      gamma=5.0, tau_c=0.5, routes_subset=None,
                      use_density_gate=True, disable_tearing=False,
                      verbose=True):
    if routes_subset is None:
        routes_subset = [k for k in ALL_8 if k in vp_known]
    if not routes_subset or valid is None or not valid.any():
        return (float(amps[0]) if len(amps) > 0 else 10.0), {}

    lab = pseudo_label[valid].astype(int)
    val_results = {}
    best_amp, best_score = float(amps[0]), -1.0
    if verbose:
        print(f'\n  [amp 在 known val 上扫描：伪 OOD AUROC]')
        print(f'  {"amp":>8}{"val_pseudo_auroc":>22}')
        print('  ' + '-' * 30)
    for a in amps:
        vf = hmoe_router(
            vp_known, vp_known, hmoe_train_feats,
            vp_known['feats_np'],
            routes_subset, dw, cw, tear_expert, a,
            k_neighbors=k_neighbors, alpha=alpha, beta=beta,
            tau=tau, gamma=gamma, tau_c=tau_c,
            use_density_gate=use_density_gate,
            disable_tearing=disable_tearing)
        if vf is None:
            continue
        s = vf[valid]
        try:
            auroc = float(roc_auc_score(lab, s))
        except Exception:
            auroc = float('nan')
        val_results[float(a)] = auroc
        marker = ''
        if auroc == auroc and auroc > best_score:
            best_score = auroc
            best_amp = float(a)
            marker = ' ←'
        if verbose:
            print(f'  {a:>8.0f}{auroc:>22.4f}{marker}')
    return best_amp, val_results

def _backbone_state_dict(backbone):
    return {k: v.detach().cpu().clone()
            for k, v in _orig(backbone).state_dict().items()}

def _load_backbone_state_dict(backbone, sd):
    _orig(backbone).load_state_dict(sd)

def _banks_state_dict(banks):
    return {k: v.detach().cpu().clone()
            for k, v in _orig(banks).state_dict().items()}

def _load_banks_state_dict(banks, sd):
    sd = {k: v for k, v in sd.items() if not k.endswith(".class_counts")}
    _orig(banks).load_state_dict(sd, strict=True)

def _heads_state_dict(heads):
    return {k: v.detach().cpu().clone()
            for k, v in _orig(heads).state_dict().items()}

def _load_heads_state_dict(heads, sd):
    _orig(heads).load_state_dict(sd)

def _save_a_checkpoint(path, backbone, heads, best_val):
    tmp = path + f'.tmp.{os.getpid()}'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'backbone': _backbone_state_dict(backbone),
        'heads': _heads_state_dict(heads),
        'best_val': (float(best_val) if best_val == best_val else None),
    }, tmp)
    os.replace(tmp, path)

def _load_a_checkpoint(path, backbone, heads, device):
    ckpt = torch.load(path, map_location=device)
    _load_backbone_state_dict(backbone, ckpt['backbone'])
    _load_heads_state_dict(heads, ckpt['heads'])
    return ckpt.get('best_val')

def _s3_ckpt_path(reuse_s3_dir, task_id):
    return os.path.join(reuse_s3_dir, f'task_{task_id}.pth')

def _s3_knn_assets_path(reuse_s3_dir, task_id):
    return os.path.join(reuse_s3_dir, f'knn_assets_task{task_id}.pth')

def _make_scheduler(opt, total_epochs, warmup_epochs=0, eta_min=0.0):
    if total_epochs is None or total_epochs <= 0:
        return None
    warmup_epochs = max(0, int(warmup_epochs))
    eta_min = float(max(0.0, eta_min))
    cosine_epochs = max(1, int(total_epochs) - warmup_epochs)
    cosine_sched = optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cosine_epochs, eta_min=eta_min)
    if warmup_epochs <= 0:
        return cosine_sched
    warmup_sched = optim.lr_scheduler.LinearLR(
        opt, start_factor=1.0 / warmup_epochs,
        end_factor=1.0, total_iters=warmup_epochs)
    return optim.lr_scheduler.SequentialLR(
        opt, schedulers=[warmup_sched, cosine_sched],
        milestones=[warmup_epochs])

def _config_a1(heads, task_id):
    heads.unfreeze_all()
    for t in range(heads.num_tasks):
        for h in heads.fine_heads_list[t]:
            if h is not None:
                for p in h.parameters():
                    p.requires_grad_(False)
        for h in [heads.coarse_heads[t], heads.flat_fine_heads[t]]:
            for p in h.parameters():
                p.requires_grad_(t == task_id)

def _config_a2(heads, task_id):
    heads.unfreeze_all()
    for t in range(heads.num_tasks):
        for h in [heads.coarse_heads[t], heads.flat_fine_heads[t]]:
            for p in h.parameters():
                p.requires_grad_(t == task_id)
        for h in heads.fine_heads_list[t]:
            if h is not None:
                for p in h.parameters():
                    p.requires_grad_(t == task_id)

def _print_reuse_strategy(ab_name, use_phase_b, enable_hmoe,
                          inference_ablation, training_ablation,
                          a_cache_dir, reuse_s3_dir):
    print('─' * 78)
    print(f'[复用策略] ablation = {ab_name}')
    if inference_ablation:
        print(f'  A1/A2   : 完全复用 S3 检查点 {reuse_s3_dir}')
        print(f'  Bank    : 完全复用 S3 检查点')
        print(f'  Phase B : 完全跳过（不训练）')
        print(f'  融合权重: 无泄漏 HMOE（known val 伪 OOD 动态学习）')
        print(f'  评估    : 重新计算分数')
    elif use_phase_b:
        if a_cache_dir:
            print(f'  A1/A2   : 复用 {a_cache_dir}')
        else:
            print(f'  A1/A2   : 重新训练（未指定 --a_cache_dir）')
        print(f'  Bank    : 重新初始化')
        print(f'  Phase B : 重新训练')
        print(f'  融合权重: ' +
              ('无泄漏 HMOE（known val 伪 OOD 动态学习）'
               if enable_hmoe else '不启用'))
    else:
        if a_cache_dir:
            print(f'  A1/A2   : 复用 {a_cache_dir}')
        else:
            print(f'  A1/A2   : 重新训练')
        print(f'  Bank    : 跳过（无 MPC）')
        print(f'  Phase B : 跳过（无 MPC）')
        print(f'  融合权重: ' +
              ('无泄漏 HMOE' if enable_hmoe else '不启用'))
    print('─' * 78)

def _print_diag_within_known_coarse(four, extra_experts=None):
    auroc = four.get('fine_within_known_coarse_auroc', float('nan'))
    if not (auroc == auroc):
        return

    n_known = four.get('fine_within_known_coarse_n_known', 0)
    n_unk = four.get('fine_within_known_coarse_n_unknown', 0)
    aupr = four.get('fine_within_known_coarse_aupr_in', float('nan'))
    fpr95 = four.get('fine_within_known_coarse_fpr95', float('nan'))
    rej = four.get('fine_within_known_coarse_unknown_reject_rate',
                   float('nan'))

    print(f'  ┌── [诊断] 已知粗内部细类 OOD 检测 '
          f'(n_known={int(n_known)}  n_unknown={int(n_unk)})')
    print(f'  │   HMOE 融合主分数:  '
          f'AUROC={auroc:.4f}  AUPR-In={aupr:.4f}  '
          f'FPR@95TPR={fpr95:.4f}  '
          f'未知细类拒识率={rej:.4f}')

    candidates = ['B_fine', 'A_fine']
    if extra_experts:
        for _name in extra_experts.keys():
            candidates.append(_name)
    for name in candidates:
        k_auroc = four.get(
            f'fine_within_known_coarse_{name}_auroc', float('nan'))
        if k_auroc == k_auroc:
            print(f'  │   {name:<10} AUROC={k_auroc:.4f}')
    print(f'  └──')

def _pick_best_inc(inc_a, inc_b, key='avg_acc'):
    va = inc_a.get(key, float('nan')) if inc_a else float('nan')
    vb = inc_b.get(key, float('nan')) if inc_b else float('nan')
    if va != va and vb != vb:
        return inc_a, 'A'
    if va != va:
        return inc_b, 'B'
    if vb != vb:
        return inc_a, 'A'
    return (inc_a, 'A') if va >= vb else (inc_b, 'B')

def _softmax_np(x, axis=1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (e.sum(axis=axis, keepdims=True) + 1e-12)

def _rank_norm(x):
    from scipy.stats import rankdata
    return rankdata(x) / len(x)

def _minmax_norm(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-8)

def compute_kcuf_signals(logits_c, logits_f, g2c_arr, num_coarse, num_fine):
    """Compute entropy and hierarchical contradiction signals."""
    N = logits_c.shape[0]
    P_c = _softmax_np(logits_c, axis=1)
    P_f = _softmax_np(logits_f, axis=1)
    P_f_to_c = np.zeros((N, num_coarse), dtype=np.float32)
    for f_idx in range(num_fine):
        c_idx = int(g2c_arr[f_idx])
        if 0 <= c_idx < num_coarse:
            P_f_to_c[:, c_idx] += P_f[:, f_idx]
    soft_contra = 1.0 - (P_c * P_f_to_c).sum(axis=1)
    f_entropy = -(P_f * np.log(P_f + 1e-8)).sum(axis=1)
    f_entropy_norm = f_entropy / (np.log(num_fine) + 1e-8)
    return {
        'soft_contradiction': soft_contra,
        'f_entropy_norm': f_entropy_norm,
        'coarse_conf': P_c.max(axis=1),
    }

@torch.no_grad()
def _extract_hier_logits_np(backbone, banks, loader, device, num_known, num_coarse,
                             use_amp=True, channels_last=True):
    backbone.eval(); banks.eval()
    all_feats = []
    for batch in loader:
        images = batch[0]
        if channels_last:
            images = images.to(device).contiguous(memory_format=torch.channels_last)
        else:
            images = images.to(device)
        with amp_autocast(enabled=use_amp):
            f = backbone.get_features(images).float()
        all_feats.append(F.normalize(f, dim=1))
    feats = torch.cat(all_feats, 0)
    N = feats.size(0)

    logits_c_np = np.full((N, num_coarse), -1e4, dtype=np.float32)
    if banks.coarse_bank.is_seen.any():
        protos_c, cls_c = banks.coarse_bank.get_all_prototypes()
        protos_c = protos_c.to(device); cls_c = cls_c.to(device)
        sim_c = feats @ protos_c.T
        logits_c = torch.full((N, num_coarse), -1e4, device=device, dtype=sim_c.dtype)
        logits_c.scatter_reduce_(1, cls_c.unsqueeze(0).expand(N, -1), sim_c, reduce='amax')
        logits_c = logits_c.masked_fill(~banks.coarse_bank.is_seen.unsqueeze(0), -1e4)
        logits_c_np = logits_c.cpu().numpy()

    logits_f_np = np.full((N, num_known), -1e4, dtype=np.float32)
    if banks.flat_fine_bank.is_seen.any():
        protos_f, cls_f = banks.flat_fine_bank.get_all_prototypes()
        protos_f = protos_f.to(device); cls_f = cls_f.to(device)
        sim_f = feats @ protos_f.T
        logits_f = torch.full((N, num_known), -1e4, device=device, dtype=sim_f.dtype)
        logits_f.scatter_reduce_(1, cls_f.unsqueeze(0).expand(N, -1), sim_f, reduce='amax')
        logits_f = logits_f.masked_fill(~banks.flat_fine_bank.is_seen.unsqueeze(0), -1e4)
        logits_f_np = logits_f.cpu().numpy()

    return logits_c_np, logits_f_np

def build_base_weights_softmax_class(routes, expert_aucs, T=0.1):
    """Convert pseudo-validation expert reliability into base fusion weights."""
    class_keys = [k for k in routes if k not in GROUP_DISTANCE]
    dist_keys = [k for k in routes if k in GROUP_DISTANCE]
    if class_keys:
        vals = np.array([expert_aucs.get(k, 0.5) for k in class_keys])
        x = vals / T
        e = np.exp(x - x.max())
        soft = e / e.sum()
        bw = {k: float(soft[i]) for i, k in enumerate(class_keys)}
    else:
        bw = {}
    for k in dist_keys:
        bw[k] = 1.0
    return bw

def build_base_weights_uniform(routes):
    class_keys = [k for k in routes if k not in GROUP_DISTANCE]
    dist_keys = [k for k in routes if k in GROUP_DISTANCE]
    if class_keys:
        bw = {k: 1.0 / len(class_keys) for k in class_keys}
    else:
        bw = {}
    for k in dist_keys:
        bw[k] = 1.0
    return bw
