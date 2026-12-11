import math
import os
import random
import json
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import f1_score, roc_auc_score

_AMP_DTYPE = torch.float16

try:
    from torch.amp import autocast as _autocast, GradScaler as _GradScaler

    def amp_autocast(enabled=True):
        try:
            return _autocast('cuda', enabled=bool(enabled), dtype=_AMP_DTYPE)
        except TypeError:
            return _autocast('cuda', enabled=bool(enabled))

    def make_grad_scaler(enabled=True):
        return _GradScaler('cuda', enabled=bool(enabled))

except Exception:
    from torch.cuda.amp import autocast as _autocast
    from torch.cuda.amp import GradScaler as _GradScaler

    def amp_autocast(enabled=True):
        try:
            return _autocast(enabled=bool(enabled), dtype=_AMP_DTYPE)
        except TypeError:
            return _autocast(enabled=bool(enabled))

    def make_grad_scaler(enabled=True):
        return _GradScaler(enabled=bool(enabled))

def set_amp_dtype(dtype):
    global _AMP_DTYPE
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f'set_amp_dtype 只支持 float16 / bfloat16，收到 {dtype}')
    _AMP_DTYPE = dtype

def get_amp_dtype():
    return _AMP_DTYPE

def set_seed(seed=42, deterministic=True, benchmark=None):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if benchmark is None:
        benchmark = (not deterministic)
    benchmark = bool(benchmark)

    if deterministic and not benchmark:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = benchmark

    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass
    try:
        torch.set_float32_matmul_precision('high')
    except Exception:
        pass

class ClassBalancedReplayBuffer:
    def __init__(self, num_classes, max_per_class=200, seed=42):
        self.max_per_class = max_per_class
        self.data = defaultdict(list)
        self.difficulty = defaultdict(list)
        self.rng = np.random.RandomState(seed)

    def add_batch(self, images, labels, loss_per_sample=None):
        images = images.detach().cpu()
        labels_list = labels.detach().cpu().tolist()
        if loss_per_sample is None:
            losses = [0.0] * len(labels_list)
        else:
            losses = loss_per_sample.detach().cpu().tolist()
        for i, l in enumerate(labels_list):
            if l < 0:
                continue
            diff = losses[i]
            if len(self.data[l]) < self.max_per_class:
                self.data[l].append((images[i].clone(), l))
                self.difficulty[l].append(diff)
            else:
                min_idx = int(np.argmin(self.difficulty[l]))
                if diff > self.difficulty[l][min_idx]:
                    self.data[l][min_idx] = (images[i].clone(), l)
                    self.difficulty[l][min_idx] = diff

    def sample_batch(self, batch_size):
        n_classes = len(self.data)
        if n_classes == 0:
            return None, None
        per_class = max(1, batch_size // n_classes)
        items = []
        for c, lst in self.data.items():
            n_take = min(per_class, len(lst))
            idxs = self.rng.choice(len(lst), n_take, replace=False)
            for i in idxs:
                items.append(lst[i])
        if not items:
            return None, None
        if len(items) > batch_size:
            sel = self.rng.choice(len(items), batch_size, replace=False)
            items = [items[i] for i in sel]
        imgs = torch.stack([it[0] for it in items])
        lbls = torch.tensor([it[1] for it in items], dtype=torch.long)
        return imgs, lbls

    def __len__(self):
        return sum(len(v) for v in self.data.values())

def global_proto_infonce_loss_cached(features, labels, all_protos, proto_cls,
                                     tau=0.3, class_weights=None,
                                     normalize_scale=True):
    """Compute the cached multi-prototype contrastive loss."""
    features = F.normalize(features, dim=1)
    P = all_protos.size(0)
    if P == 0:
        return features.sum() * 0.0
    sim = features @ all_protos.T / max(tau, 1e-6)
    same_class = (proto_cls.unsqueeze(0) == labels.unsqueeze(1))
    has_pos = same_class.any(dim=1)
    if has_pos.sum() == 0:
        return features.sum() * 0.0
    pos_lse = torch.logsumexp(sim.masked_fill(~same_class, float('-inf')), dim=1)
    neg_lse = torch.logsumexp(sim.masked_fill(same_class, float('-inf')), dim=1)
    log_denom = torch.logsumexp(torch.stack([pos_lse, neg_lse], dim=0), dim=0)
    per_sample = log_denom - pos_lse
    if normalize_scale:
        per_sample = per_sample / math.log(P + 1)
    if class_weights is not None:
        w = class_weights.to(features.device)[labels]
        w_sel = w[has_pos]
        if w_sel.sum() < 1e-8:
            return per_sample[has_pos].mean()
        return (per_sample[has_pos] * w_sel).sum() / w_sel.sum()
    return per_sample[has_pos].mean()

def boundary_concentration_loss_cached(features, labels, all_protos, proto_cls,
                                       tau=0.3, margin=0.6):
    """Compute the cached boundary concentration loss."""
    features = F.normalize(features, dim=1)
    if all_protos.size(0) == 0:
        return features.sum() * 0.0, 0.0, None, None

    present_classes = torch.unique(labels)
    if len(present_classes) < 2:
        return features.sum() * 0.0, 0.0, None, None

    present_proto_mask = torch.isin(proto_cls, present_classes)
    sim = features @ all_protos.T / max(tau, 1e-6)
    pos_mask = (proto_cls.unsqueeze(0) == labels.unsqueeze(1))

    keep = pos_mask.any(dim=1)
    if not keep.all():
        features = features[keep]
        labels = labels[keep]
        sim = sim[keep]
        pos_mask = pos_mask[keep]
    if features.size(0) == 0:
        return features.sum() * 0.0, 0.0, None, None

    neg_mask = present_proto_mask.unsqueeze(0) & (~pos_mask)
    has_neg = neg_mask.any(dim=1)

    pos_max_sim = sim.masked_fill(~pos_mask, float('-inf')).max(dim=1)[0]
    neg_max_sim = sim.masked_fill(~neg_mask, float('-inf')).max(dim=1)[0]

    boundary_mask = ((pos_max_sim - neg_max_sim) < margin) & has_neg
    bd_ratio = boundary_mask.float().mean().item()
    if boundary_mask.sum() == 0:
        return features.sum() * 0.0, bd_ratio, None, None

    loss = F.relu(margin - (pos_max_sim[boundary_mask] - neg_max_sim[boundary_mask]))
    return (loss.mean(), bd_ratio,
            features[boundary_mask],
            labels[boundary_mask])

def compute_per_band_accuracy(metrics_dict, seen_class_indices,
                              idx_to_count, band_split=(0.33, 0.66)):
    labels = np.asarray(metrics_dict['labels'])
    preds = np.asarray(metrics_dict['preds'])
    is_known = labels >= 0
    seen_sorted = sorted([int(c) for c in seen_class_indices],
                         key=lambda c: idx_to_count.get(c, 0), reverse=True)
    if not seen_sorted:
        return {'many': float('nan'), 'medium': float('nan'), 'few': float('nan')}
    n = len(seen_sorted)
    n_many = max(1, int(round(n * band_split[0])))
    n_med = max(1, int(round(n * (band_split[1] - band_split[0]))))
    bands = {'many': seen_sorted[:n_many],
             'medium': seen_sorted[n_many:n_many + n_med],
             'few': seen_sorted[n_many + n_med:]}
    out = {}
    for name, cs in bands.items():
        if not cs:
            out[name] = float('nan')
            continue
        accs = []
        for c in cs:
            c = int(c)
            mask = (labels == c) & is_known
            if mask.sum() > 0:
                accs.append(float((preds[mask] == c).mean()))
        out[name] = float(np.mean(accs)) if accs else float('nan')
    return out

def _auroc_safe(scores, is_known):
    is_known = np.asarray(is_known).astype(bool)
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    if not finite.all():
        scores = scores[finite]
        is_known = is_known[finite]
    if is_known.sum() == 0 or (~is_known).sum() == 0:
        return float('nan')
    try:
        return float(roc_auc_score(is_known.astype(np.int32), scores))
    except Exception:
        return float('nan')

def _oscr_curve(scores, labels, preds):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    preds = np.asarray(preds)
    finite = np.isfinite(scores)
    if not finite.all():
        scores = scores[finite]
        labels = labels[finite]
        preds = preds[finite]
    is_known = labels >= 0
    n_known = int(is_known.sum())
    n_unknown = int((~is_known).sum())
    if n_known == 0 or n_unknown == 0:
        return None, None
    order = np.argsort(-scores, kind='stable')
    s_sorted = scores[order]
    correct_sorted = (labels[order] >= 0) & (preds[order] == labels[order])
    unknown_sorted = (labels[order] < 0)
    cum_correct = np.cumsum(correct_sorted)
    cum_unknown = np.cumsum(unknown_sorted)
    is_group_end = np.ones(len(s_sorted), dtype=bool)
    if len(s_sorted) > 1:
        eps = 1e-9
        diff = np.abs(s_sorted[:-1] - s_sorted[1:])
        denom = np.abs(s_sorted[:-1]) + 1e-12
        rel = diff / denom
        is_group_end[:-1] = (diff > eps) & (rel > eps)
    gei = np.where(is_group_end)[0]
    ccr = cum_correct[gei] / n_known
    fpr = cum_unknown[gei] / n_unknown
    return (np.concatenate([[0.0], ccr]), np.concatenate([[0.0], fpr]))

def _au_oscr(scores, labels, preds):
    """Compute the area under the open-set classification-rate curve."""
    ccr, fpr = _oscr_curve(scores, labels, preds)
    if ccr is None:
        return float('nan')
    if len(fpr) > 1 and np.any(np.diff(fpr) < 0):
        idx = np.argsort(fpr, kind='stable')
        fpr = fpr[idx]
        ccr = ccr[idx]
    _trapz = getattr(np, 'trapezoid', None) or np.trapz
    try:
        return float(_trapz(ccr, fpr))
    except Exception:
        return float('nan')

def _aupr_in_safe(scores, is_known):
    from sklearn.metrics import average_precision_score
    is_known = np.asarray(is_known).astype(bool)
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    if not finite.all():
        scores = scores[finite]
        is_known = is_known[finite]
    if is_known.sum() == 0 or (~is_known).sum() == 0:
        return float('nan')
    try:
        return float(average_precision_score(is_known.astype(np.int32), scores))
    except Exception:
        return float('nan')

def calibrate_threshold_evt(known_scores, target_fpr=0.05, u_quantile=0.90):
    from scipy.stats import genpareto
    scores = np.asarray(known_scores, dtype=np.float64)
    scores = scores[np.isfinite(scores)]
    if scores.size < 100:
        return float(np.quantile(scores, 1.0 - target_fpr)), {
            'u': float(np.quantile(scores, u_quantile)),
            'xi': float('nan'), 'beta': float('nan'),
            'p_u': float('nan'), 'fallback': True}
    u = float(np.quantile(scores, u_quantile))
    exceedances = scores[scores > u] - u
    if exceedances.size < 10:
        return float(np.quantile(scores, 1.0 - target_fpr)), {
            'u': u, 'xi': float('nan'), 'beta': float('nan'),
            'p_u': float('nan'), 'fallback': True}
    try:
        xi, _, beta = genpareto.fit(exceedances, floc=0)
    except Exception:
        return float(np.quantile(scores, 1.0 - target_fpr)), {
            'u': u, 'xi': float('nan'), 'beta': float('nan'),
            'p_u': float('nan'), 'fallback': True}
    p_u = exceedances.size / scores.size
    if abs(xi) < 1e-8:
        threshold = u + beta * np.log(p_u / target_fpr)
    else:
        threshold = u + (beta / xi) * ((target_fpr / p_u) ** (-xi) - 1)
    return float(threshold), {
        'u': u, 'xi': float(xi), 'beta': float(beta),
        'p_u': float(p_u), 'fallback': False}

def open_set_macro_f1(pred, labels, known_set, unknown_label=-1):
    pred = np.asarray(pred, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    N = len(labels)
    if N == 0:
        return float('nan')
    known_set_arr = np.array(sorted(list(known_set)), dtype=np.int64)
    is_known_true = np.isin(labels, known_set_arr)
    y_true = np.where(is_known_true, labels, unknown_label)
    is_pred_known = np.isin(pred, known_set_arr)
    y_pred = np.where(is_known_true & is_pred_known, pred, unknown_label)
    present = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    if len(present) < 2:
        return float('nan')
    try:
        return float(f1_score(y_true, y_pred, labels=present,
                              average='macro', zero_division=0))
    except Exception:
        return float('nan')

def compute_fpr_at_tpr(scores, is_known, target_tpr=0.95):
    scores = np.asarray(scores, dtype=np.float64)
    is_known = np.asarray(is_known, dtype=bool)
    finite = np.isfinite(scores)
    if not finite.all():
        scores = scores[finite]
        is_known = is_known[finite]
    if is_known.sum() == 0 or (~is_known).sum() == 0:
        return float('nan')
    thr = np.quantile(scores[is_known], 1.0 - target_tpr)
    fpr = float((scores[~is_known] >= thr).mean())
    return fpr

def evaluate_experts(experts_dict, fine_np, coarse_np,
                     fine_is_known, coarse_is_known,
                     pred_fine_for_oscr, pred_coarse_for_oscr,
                     need_openset=True):
    coarse_oscr_labels = np.where(coarse_is_known, coarse_np, -1).astype(np.int64)
    results = {}
    for name, score in experts_dict.items():
        if score is None:
            continue
        s = np.asarray(score, dtype=np.float64)
        if s.size != len(fine_np):
            continue
        res = {}
        for scope, labels, is_known, preds in [
            ('coarse', coarse_oscr_labels, coarse_is_known, pred_coarse_for_oscr),
            ('fine', fine_np, fine_is_known, pred_fine_for_oscr)]:
            auroc = _auroc_safe(s, is_known)
            aupr = _aupr_in_safe(s, is_known)
            oscr = _au_oscr(s, labels, preds) if need_openset else float('nan')
            fpr95 = compute_fpr_at_tpr(s, is_known, target_tpr=0.95)
            res[scope] = {
                'auroc': float(auroc),
                'aupr_in': float(aupr),
                'au_oscr': float(oscr),
                'fpr95': float(fpr95)}
        results[name] = res
    return results

def build_knn_reference(feats, labels, max_per_class=100,
                        max_total=20000, seed=42):
    rng = np.random.RandomState(seed)
    if isinstance(feats, torch.Tensor):
        feats_np = feats.detach().cpu().numpy()
    else:
        feats_np = np.asarray(feats)
    if isinstance(labels, torch.Tensor):
        labels_np = labels.detach().cpu().numpy()
    else:
        labels_np = np.asarray(labels)

    if feats_np.size == 0:
        return torch.zeros(0, 1), torch.zeros(0, dtype=torch.long)

    unique_classes = np.unique(labels_np)
    per_class = max(1, max_total // max(1, len(unique_classes)))
    per_class = min(per_class, max_per_class)

    indices = []
    for c in unique_classes:
        idx_c = np.where(labels_np == c)[0]
        if len(idx_c) <= per_class:
            indices.append(idx_c)
        else:
            indices.append(rng.choice(idx_c, per_class, replace=False))

    idx = np.concatenate(indices)
    if len(idx) > max_total:
        idx = rng.choice(idx, max_total, replace=False)

    return (torch.from_numpy(feats_np[idx]).float(),
            torch.from_numpy(labels_np[idx]).long())

@torch.no_grad()
def _knn_collect_feats(backbone, loader, device, use_amp, desc='pc-feat'):
    backbone.eval()
    feats_list, fine_list, coarse_list = [], [], []
    for images, fine_lbls, coarse_lbls in tqdm(loader, desc=f'  {desc}', leave=False):
        images = images.to(device, non_blocking=True)
        with amp_autocast(enabled=use_amp):
            f = backbone.get_features(images).float()
        feats_list.append(F.normalize(f, dim=1))
        fine_list.append(fine_lbls.to(device))
        coarse_list.append(coarse_lbls.to(device))
    if not feats_list:
        return (torch.zeros(0, 1, device=device),
                torch.zeros(0, dtype=torch.long, device=device),
                torch.zeros(0, dtype=torch.long, device=device))
    return (torch.cat(feats_list, 0),
            torch.cat(fine_list, 0),
            torch.cat(coarse_list, 0))

@torch.inference_mode()
def knn_topk_scores(query, ref, k=20, batch_size=1024):
    ref = ref.to(query.device).float()
    N = query.size(0)
    if N == 0 or ref.size(0) == 0:
        return np.zeros(N, dtype=np.float32)
    out = torch.empty(N, device=query.device, dtype=torch.float32)
    kk = min(int(k), int(ref.size(0)))
    for i in range(0, N, batch_size):
        batch = query[i:i + batch_size].float()
        sim = batch @ ref.T
        topk, _ = sim.topk(kk, dim=1)
        out[i:i + batch_size] = topk.mean(dim=1)
    return out.cpu().numpy()

@torch.no_grad()
def run_phase_c_knn(backbone, train_loader, val_known_loader, device,
                    use_amp, args, num_coarse):
    """Prepare neighborhood reference assets for the current trained model."""
    print('\n  >>> Phase C (KNN-OOD): 收集 train 特征构建参考库 ...')
    feats_tr, fine_tr, coarse_tr = _knn_collect_feats(
        backbone, train_loader, device, use_amp, 'pc-train')
    if feats_tr.size(0) == 0:
        print('  [Phase C] warning: train features 为空，跳过')
        return None

    global_ref, global_ref_labels = build_knn_reference(
        feats_tr, fine_tr,
        max_per_class=getattr(args, 'knn_max_per_class', 100),
        max_total=getattr(args, 'knn_max_total', 20000),
        seed=args.seed)
    print(f'  [Phase C] global_ref: {tuple(global_ref.shape)}  '
          f'(compressed from {feats_tr.size(0)})')

    per_coarse_ref = []
    for c in range(num_coarse):
        mask = (coarse_tr == c)
        if mask.any():
            ref_c, _ = build_knn_reference(
                feats_tr[mask], fine_tr[mask],
                max_per_class=getattr(args, 'knn_max_per_class', 100),
                max_total=max(1, getattr(args, 'knn_max_total', 20000)
                              // max(1, num_coarse)),
                seed=args.seed)
            per_coarse_ref.append(ref_c)
        else:
            per_coarse_ref.append(global_ref)
    print(f'    [per_coarse] n_ref='
          f'{[int(r.size(0)) for r in per_coarse_ref]}')

    print('  [Phase C] 收集已知验证集特征（用于 EVT 阈值校准）...')
    feats_val, _, _ = _knn_collect_feats(
        backbone, val_known_loader, device, use_amp, 'pc-val')
    if feats_val.size(0) == 0:
        print('  [Phase C] warning: val_known features 为空')
        feats_val = global_ref.clone()

    k_list = [int(x.strip()) for x in args.knn_k_list.split(',') if x.strip()]
    if len(k_list) == 0:
        return None

    thr_global = {}
    thr_global_info = {}
    thr_per_coarse = {}
    for k in k_list:
        print(f'  [Phase C] k={k}: EVT 校准阈值 ...')
        val_scores_global = knn_topk_scores(
            feats_val, global_ref, k=k, batch_size=args.knn_batch_size)
        thr, info = calibrate_threshold_evt(
            val_scores_global,
            target_fpr=args.knn_threshold_alpha,
            u_quantile=getattr(args, 'evt_u_quantile', 0.90))
        thr_global[k] = thr
        thr_global_info[k] = info

        thr_list = []
        for c in range(num_coarse):
            ref_c = per_coarse_ref[c]
            if ref_c.size(0) <= k + 1:
                thr_list.append(thr)
            else:
                val_scores_c = knn_topk_scores(
                    feats_val, ref_c, k=k, batch_size=args.knn_batch_size)
                thr_c, _ = calibrate_threshold_evt(
                    val_scores_c,
                    target_fpr=args.knn_threshold_alpha,
                    u_quantile=getattr(args, 'evt_u_quantile', 0.90))
                thr_list.append(thr_c)
        thr_per_coarse[k] = thr_list

    print(f'  [Phase C] thr_global=' +
          ', '.join(f'{kk}:{vv:.4f}' for kk, vv in thr_global.items()))
    return {
        'global_ref': global_ref.cpu(),
        'global_ref_labels': global_ref_labels.cpu(),
        'per_coarse_ref': [r.cpu() for r in per_coarse_ref],
        'k_list': k_list,
        'thr_global': thr_global,
        'thr_global_info': thr_global_info,
        'thr_per_coarse': thr_per_coarse,
        'calibration_source': 'known_val_only',
        'calibration_target_fpr': float(args.knn_threshold_alpha),
    }

def compute_incremental_metrics(history, task_global_idx_lists,
                                pca_key='B_fine_per_class_acc'):
    """Compute task-wise incremental classification metrics."""
    T = len(history)
    n_tasks = len(task_global_idx_lists)
    if T == 0 or n_tasks == 0:
        return {'avg_acc': float('nan'), 'new_task_acc': float('nan'),
                'fr': float('nan'), 'aia': float('nan'),
                'aia_all': float('nan'), 'R': None}

    R = np.full((T, n_tasks), np.nan, dtype=np.float64)
    for i, h in enumerate(history):
        pca = h.get(pca_key, {}) or {}
        for j in range(min(i + 1, n_tasks)):
            accs = []
            for g in task_global_idx_lists[j]:
                if int(g) in pca:
                    accs.append(pca[int(g)])
            if accs:
                R[i, j] = float(np.mean(accs))

    final = R[T - 1]
    valid_final = final[~np.isnan(final)]
    avg_acc = (float(valid_final.mean())
               if valid_final.size > 0 else float('nan'))

    new_col = min(T - 1, n_tasks - 1)
    new_task_acc_val = R[T - 1, new_col]
    new_task_acc = (float(new_task_acc_val)
                    if not np.isnan(new_task_acc_val) else float('nan'))

    forgetting = []
    for j in range(n_tasks - 1):
        col = R[:, j]
        valid = col[~np.isnan(col)]
        if valid.size == 0:
            continue
        final_perf = R[T - 1, j]
        if np.isnan(final_perf):
            final_perf = valid[-1]
        forgetting.append(float(np.nanmax(col) - final_perf))
    fr = float(np.mean(forgetting)) if forgetting else float('nan')

    aia = float(valid_final.mean()) if valid_final.size > 0 \
        else float('nan')
    all_valid = R[~np.isnan(R)]
    aia_all = float(all_valid.mean()) if all_valid.size > 0 else float('nan')

    return {'avg_acc': avg_acc, 'new_task_acc': new_task_acc, 'fr': fr,
            'aia': aia, 'aia_all': aia_all, 'R': R}

def _select_best_cls_metrics(four, tag_a, tag_b):
    f1a = four.get(f'{tag_a}_macro_f1', float('nan'))
    f1b = four.get(f'{tag_b}_macro_f1', float('nan'))
    if f1a != f1a and f1b != f1b:
        src = tag_a
    elif f1a != f1a:
        src = tag_b
    elif f1b != f1b:
        src = tag_a
    else:
        src = tag_a if f1a >= f1b else tag_b
    return {
        'src': src,
        'macro_f1': four.get(f'{src}_macro_f1', float('nan')),
        'acc': four.get(f'{src}_acc', float('nan')),
        'nma': four.get(f'{src}_nma', float('nan')),
        'band': four.get(f'{src}_band'),
        'open_macro_f1': four.get(f'{src}_open_macro_f1', float('nan')),
        'auroc': four.get(f'{src}_auroc', float('nan')),
        'aupr_in': four.get(f'{src}_aupr_in', float('nan')),
        'oscr_ap': four.get(f'{src}_oscr_ap', float('nan')),
        'fpr95': four.get(f'{src}_fpr_at_95tpr', float('nan')),
        'open_src': src,
    }

def _build_best_cls(four, skip_A_fine=False):
    out = {}
    for g, ta, tb in [('coarse', 'A_coarse', 'B_coarse'),
                      ('fine', 'A_fine', 'B_fine')]:
        if skip_A_fine and g == 'fine':
            continue
        m = _select_best_cls_metrics(four, ta, tb)
        fused_tag = f'Fused_{g}'
        if f'{fused_tag}_auroc' in four:
            m['auroc'] = four.get(f'{fused_tag}_auroc', float('nan'))
            m['aupr_in'] = four.get(f'{fused_tag}_aupr_in', float('nan'))
            m['oscr_ap'] = four.get(f'{fused_tag}_oscr_ap', float('nan'))
            m['fpr95'] = four.get(f'{fused_tag}_fpr_at_95tpr', float('nan'))
            m['open_src'] = 'Fused'
        out[g] = m
    return out

def _print_R_matrix(R, task_id=0):
    R = np.asarray(R, dtype=np.float64)
    if R.ndim != 2 or R.size == 0:
        return
    T, K = R.shape
    print(f'  │   R 矩阵 (行=训练至 task i, 列=评估 task j):')
    header = ['T' + str(j) for j in range(K)]
    print('  │        ' + '  '.join(f'{c:>6}' for c in header))
    for i in range(T):
        cells = []
        for j in range(K):
            v = R[i, j]
            cells.append('  --  ' if np.isnan(v) else f'{v:.3f}')
        print(f'  │   T{i}: ' + '  '.join(f'{c:>6}' for c in cells))

def _print_phase_metrics(best_cls, exp_mode, task_id, phase,
                         inc_coarse=None, inc_fine=None):
    show_openset = exp_mode in ('open_lt_cls', 'open_lt_cil')
    show_incremental = exp_mode in ('lt_cil', 'open_lt_cil')

    print(f'\n  ┌── Task {task_id} | Phase {phase} 测试指标 ──')

    print(f'  │ [分类]  (Known-Macro-F1 / Many / Medium / Few)')
    for g in ('coarse', 'fine'):
        m = best_cls.get(g) if best_cls else None
        if m is None:
            continue
        label = '粗类' if g == 'coarse' else '细类'
        band = m.get('band')
        if band is not None and band.get('many', float('nan')) \
                == band.get('many', float('nan')):
            print(f'  │   {label} (best={m["src"]}): '
                  f'Known-F1={m["macro_f1"]:.4f}  '
                  f'Many={band["many"]:.4f}  '
                  f'Medium={band["medium"]:.4f}  '
                  f'Few={band["few"]:.4f}')
        else:
            print(f'  │   {label} (best={m["src"]}): '
                  f'Known-F1={m["macro_f1"]:.4f}')

    if show_openset:
        print(f'  │ [开集]  (AUROC / AUPR-In / AU-OSCR / FPR@95TPR)')
        for g in ('coarse', 'fine'):
            m = best_cls.get(g) if best_cls else None
            if m is None:
                continue
            label = '粗类' if g == 'coarse' else '细类'
            print(f'  │   {label} ({m.get("open_src", m["src"])}):  '
                  f'AUROC={m["auroc"]:.4f}  '
                  f'AUPR-In={m["aupr_in"]:.4f}  '
                  f'AU-OSCR={m["oscr_ap"]:.4f}  '
                  f'FPR@95TPR={m["fpr95"]:.4f}')

    if show_incremental:
        if inc_coarse is not None and inc_coarse['R'] is not None:
            print(f'  │ [增量-粗类]  '
                  f'AvgAcc={inc_coarse["avg_acc"]:.4f}  '
                  f'NewTaskAcc={inc_coarse["new_task_acc"]:.4f}  '
                  f'FR={inc_coarse["fr"]:.4f}')
            _print_R_matrix(inc_coarse['R'], task_id=task_id)
        if inc_fine is not None and inc_fine['R'] is not None:
            print(f'  │ [增量-细类]  '
                  f'AvgAcc={inc_fine["avg_acc"]:.4f}  '
                  f'NewTaskAcc={inc_fine["new_task_acc"]:.4f}  '
                  f'FR={inc_fine["fr"]:.4f}')
            _print_R_matrix(inc_fine['R'], task_id=task_id)

    print(f'  └──')

def _save_hier_consistency(four, save_dir, tag):
    consist_dict = {}
    for ckey in ['consist_hard', 'consist_cos', 'consist_negkl',
                 'consist_symkl', 'consist_js']:
        if f'{ckey}_auroc' in four:
            v_auroc = four[f'{ckey}_auroc']
            consist_dict[f'{ckey}_auroc'] = (
                None if v_auroc != v_auroc else float(v_auroc))
            v_oscr = four.get(f'{ckey}_oscr_ap', float('nan'))
            consist_dict[f'{ckey}_oscr_ap'] = (
                None if v_oscr != v_oscr else float(v_oscr))
    if consist_dict:
        path = os.path.join(save_dir, f'hier_consistency_task{tag}.json')
        with open(path, 'w') as f:
            json.dump({'tag': str(tag), 'metrics': consist_dict},
                      f, indent=2, ensure_ascii=False)
        return path
    return None

def _get_plt():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['axes.unicode_minus'] = False
        return plt
    except Exception:
        return None

def analyze_and_save_score_correlation(scores_dict, save_dir,
                                       tag='test', task_id=0,
                                       title='Spearman Correlation'):
    from scipy.stats import spearmanr
    keys = [k for k, v in scores_dict.items() if v is not None]
    arrays = [np.asarray(scores_dict[k], dtype=np.float64) for k in keys]
    K = len(keys)
    corr = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        for j in range(K):
            rho, _ = spearmanr(arrays[i], arrays[j])
            corr[i, j] = 0.0 if rho != rho else float(rho)
    os.makedirs(save_dir, exist_ok=True)
    json_path = os.path.join(save_dir, f'correlation_{tag}_task{task_id}.json')
    with open(json_path, 'w') as f:
        json.dump({'tag': tag, 'task_id': int(task_id),
                   'keys': keys, 'matrix': corr.tolist()},
                  f, indent=2)
    plt = _get_plt()
    if plt is not None:
        try:
            fig, ax = plt.subplots(figsize=(max(6, 0.65 * K + 2),
                                            max(5, 0.65 * K + 1)))
            im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_xticks(np.arange(K))
            ax.set_yticks(np.arange(K))
            ax.set_xticklabels(keys, rotation=45, ha='right', fontsize=9)
            ax.set_yticklabels(keys, fontsize=9)
            for i in range(K):
                for j in range(K):
                    ax.text(j, i, f'{corr[i, j]:.2f}',
                            ha='center', va='center', fontsize=7,
                            color='white' if abs(corr[i, j]) > 0.5 else 'black')
            ax.set_title(f'{title} ({tag} task{task_id})')
            plt.tight_layout()
            plt.savefig(os.path.join(
                save_dir, f'correlation_{tag}_task{task_id}.png'),
                dpi=120, bbox_inches='tight')
            plt.close(fig)
            print(f'  [corr] 保存 {json_path}')
        except Exception as e:
            print(f'  [corr] 热力图绘制失败: {e}')
    return corr, keys

def _short_class_name(key):
    if isinstance(key, str) and '/' in key:
        return key.split('/')[-1]
    return str(key)

def _plot_confusion_matrix(y_true, y_pred, labels, save_path, title,
                           class_names=None, normalize=True):
    plt = _get_plt()
    if plt is None:
        return None
    from sklearn.metrics import confusion_matrix
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(labels)
    if len(labels) == 0 or len(y_true) == 0:
        return None
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = cm.astype(np.float64) / np.maximum(cm_sum, 1)
    try:
        np.save(save_path.replace('.png', '_raw.npy'), cm)
        np.save(save_path.replace('.png', '_norm.npy'), cm_norm)
    except Exception:
        pass
    K = len(labels)
    if K <= 40 and class_names is not None:
        tick_names = [_short_class_name(class_names.get(l, str(l))) for l in labels]
        show_tick = True
    elif K <= 40:
        tick_names = [str(l) for l in labels]
        show_tick = True
    else:
        tick_names = None
        show_tick = False
    fig_size = float(min(20.0, max(6.0, 0.28 * K + 2)))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.9))
    if normalize:
        im = ax.imshow(cm_norm, cmap='Blues', vmin=0.0, vmax=1.0, aspect='auto')
    else:
        im = ax.imshow(cm, cmap='Blues', aspect='auto')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title, fontsize=10)
    if show_tick:
        ax.set_xticks(np.arange(K))
        ax.set_yticks(np.arange(K))
        ax.set_xticklabels(tick_names, rotation=90, fontsize=6)
        ax.set_yticklabels(tick_names, fontsize=6)
    plt.tight_layout()
    try:
        plt.savefig(save_path, dpi=110, bbox_inches='tight')
    except Exception as e:
        print(f'  [cm plot] 保存失败: {e}')
    plt.close(fig)
    return cm

def _plot_r_matrix(R, save_path, title='R Matrix'):
    plt = _get_plt()
    if plt is None or R is None:
        return
    R = np.asarray(R, dtype=np.float64)
    T, K = R.shape
    fig, ax = plt.subplots(figsize=(max(5.0, 0.6 * K + 1.5),
                                    max(4.0, 0.6 * T + 1.0)))
    masked = np.ma.masked_invalid(R)
    im = ax.imshow(masked, cmap='viridis', vmin=0.0, vmax=1.0, aspect='auto')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xlabel('Task (evaluated)')
    ax.set_ylabel('After training on task')
    ax.set_title(title, fontsize=10)
    ax.set_xticks(np.arange(K))
    ax.set_yticks(np.arange(T))
    for i in range(T):
        for j in range(K):
            v = R[i, j]
            if not np.isnan(v):
                ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                        fontsize=6, color='white' if v > 0.6 else 'black')
    plt.tight_layout()
    try:
        plt.savefig(save_path, dpi=110, bbox_inches='tight')
    except Exception as e:
        print(f'  [R plot] 保存失败: {e}')
    plt.close(fig)

def _subsample_indices(labels, max_samples, seed=42):
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels)
    if len(labels) <= max_samples:
        return np.arange(len(labels))
    classes = np.unique(labels)
    per_class = max(1, max_samples // max(1, len(classes)))
    idx_list = []
    for c in classes:
        idx_c = np.where(labels == c)[0]
        if len(idx_c) <= per_class:
            idx_list.append(idx_c)
        else:
            idx_list.append(rng.choice(idx_c, per_class, replace=False))
    idx = np.concatenate(idx_list)
    if len(idx) > max_samples:
        idx = rng.choice(idx, max_samples, replace=False)
    return idx

def _plot_tsne(feats, labels, save_path, title, class_names=None,
               max_samples=2000, perplexity=30, seed=42,
               point_size=6, max_legend=30, alpha=0.7):
    plt = _get_plt()
    if plt is None:
        return None
    try:
        from sklearn.manifold import TSNE
    except Exception:
        print('  [t-SNE] sklearn 不可用，跳过')
        return None
    feats = np.asarray(feats, dtype=np.float32)
    labels = np.asarray(labels)
    if len(feats) < 5:
        return None
    idx = _subsample_indices(labels, max_samples, seed=seed)
    X = feats[idx]
    y = labels[idx]
    if len(X) < 5:
        return None
    perp = float(min(perplexity, max(5.0, (len(X) - 1) / 3.0)))
    try:
        tsne = TSNE(n_components=2, perplexity=perp, init='pca',
                    random_state=seed, learning_rate='auto')
        X2d = tsne.fit_transform(X)
    except Exception as e:
        print(f'  [t-SNE] 失败: {e}')
        return None
    fig, ax = plt.subplots(figsize=(9, 8))
    uniq = np.unique(y)
    cmap = plt.get_cmap('tab20')
    for i, c in enumerate(uniq):
        m = (y == c)
        color = cmap(i % 20)
        if class_names is not None:
            name = _short_class_name(class_names.get(int(c), str(c)))
        else:
            name = str(c)
        lbl = name if len(uniq) <= max_legend else None
        ax.scatter(X2d[m, 0], X2d[m, 1], s=point_size, c=[color],
                   label=lbl, alpha=alpha, edgecolors='none')
    ax.set_title(title, fontsize=10)
    if len(uniq) <= max_legend:
        ax.legend(loc='best', fontsize=6, markerscale=2, ncol=2, frameon=False)
    plt.tight_layout()
    try:
        plt.savefig(save_path, dpi=110, bbox_inches='tight')
    except Exception as e:
        print(f'  [t-SNE plot] 保存失败: {e}')
    plt.close(fig)
    return X2d

def _plot_satellite_assignment(feats, labels, protos, proto_cls,
                               save_path, title,
                               max_samples=1500, perplexity=30, seed=42):
    plt = _get_plt()
    if plt is None:
        return None
    try:
        from sklearn.manifold import TSNE
    except Exception:
        return None
    feats = np.asarray(feats, dtype=np.float32)
    labels = np.asarray(labels)
    protos = np.asarray(protos, dtype=np.float32)
    proto_cls = np.asarray(proto_cls)
    if protos.shape[0] == 0 or len(feats) == 0:
        return None
    idx = _subsample_indices(labels, max_samples, seed=seed)
    Xs = feats[idx]
    ys = labels[idx]
    X_all = np.concatenate([Xs, protos], axis=0)
    if len(X_all) < 5:
        return None
    perp = float(min(perplexity, max(5.0, (len(X_all) - 1) / 3.0)))
    try:
        tsne = TSNE(n_components=2, perplexity=perp, init='pca',
                    random_state=seed, learning_rate='auto')
        X2d = tsne.fit_transform(X_all)
    except Exception as e:
        print(f'  [satellite t-SNE] 失败: {e}')
        return None
    n_s = len(Xs)
    Xs_2d = X2d[:n_s]
    Xp_2d = X2d[n_s:]
    fig, ax = plt.subplots(figsize=(9, 8))
    cmap = plt.get_cmap('tab20')
    uniq = np.unique(ys)
    for i, c in enumerate(uniq):
        m = (ys == c)
        color = cmap(i % 20)
        ax.scatter(Xs_2d[m, 0], Xs_2d[m, 1], s=4, c=[color],
                   alpha=0.30, edgecolors='none')
    for i, c in enumerate(uniq):
        m = (proto_cls == c)
        if m.sum() == 0:
            continue
        color = cmap(i % 20)
        ax.scatter(Xp_2d[m, 0], Xp_2d[m, 1], s=60, c=[color],
                   marker='*', edgecolors='black', linewidths=0.5, alpha=0.95)
    ax.set_title(title, fontsize=10)
    plt.tight_layout()
    try:
        plt.savefig(save_path, dpi=110, bbox_inches='tight')
    except Exception as e:
        print(f'  [satellite plot] 保存失败: {e}')
    plt.close(fig)
    return X2d

def _find_confusing_pairs(cm, labels, class_names, save_path, top_k=15):
    cm = np.asarray(cm)
    K = cm.shape[0]
    rows = []
    zero_f1 = []
    for i in range(K):
        total_i = cm[i].sum()
        diag = cm[i, i]
        col = cm[:, i].sum()
        precision = diag / col if col > 0 else 0.0
        recall = diag / total_i if total_i > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        name_i = _short_class_name(class_names.get(labels[i], str(labels[i])))
        off = cm[i].copy()
        off[i] = 0
        if off.sum() > 0:
            j = int(np.argmax(off))
            n_wrong = int(off[j])
            name_j = _short_class_name(class_names.get(labels[j], str(labels[j])))
        else:
            j, n_wrong, name_j = -1, 0, ''
        col_off = cm[:, i].copy()
        col_off[i] = 0
        if col_off.sum() > 0:
            k = int(np.argmax(col_off))
            n_in = int(col_off[k])
            name_k = _short_class_name(class_names.get(labels[k], str(labels[k])))
        else:
            k, n_in, name_k = -1, 0, ''
        rows.append({
            'label': int(labels[i]), 'name': name_i,
            'total': int(total_i),
            'precision': float(precision), 'recall': float(recall),
            'f1': float(f1),
            'top_confused_to': {'label': int(labels[j]) if j >= 0 else -1,
                                'name': name_j, 'count': n_wrong},
            'top_confused_from': {'label': int(labels[k]) if k >= 0 else -1,
                                  'name': name_k, 'count': n_in},
        })
        if f1 == 0.0 and total_i > 0:
            zero_f1.append(rows[-1])
    rows_sorted = sorted(rows, key=lambda r: (r['f1'], -r['total']))
    out = {'num_classes': int(K), 'zero_f1_classes': zero_f1,
           'top_worst_f1': rows_sorted[:top_k]}
    try:
        with open(save_path.replace('.json', '_all.json'), 'w') as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)
    except Exception:
        pass
    try:
        with open(save_path, 'w') as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
    except Exception:
        pass
    return out

def _generate_task_plots(test_scores, banks, save_dir, task_id,
                         class_names_fine=None, class_names_coarse=None,
                         R=None, tasks=None):
    if test_scores is None:
        return
    plots_dir = os.path.join(save_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    pfx = f'task{task_id}'
    class_names_fine = class_names_fine or {}
    class_names_coarse = class_names_coarse or {}

    fine_np = test_scores.get('labels_fine')
    coarse_np = test_scores.get('labels_coarse')
    seen_fine_set = test_scores.get('seen_fine_set', []) or []
    seen_coarse_set = test_scores.get('seen_coarse_set', []) or []
    preds = {
        'A_coarse': test_scores.get('pred_A_coarse'),
        'A_fine': test_scores.get('pred_A_fine'),
        'B_coarse': test_scores.get('pred_B_coarse'),
        'B_fine': test_scores.get('pred_B_fine'),
    }

    cms = {}
    for tag in ['A_coarse', 'A_fine', 'B_coarse', 'B_fine']:
        pred = preds.get(tag)
        if pred is None:
            continue
        if tag in ('A_fine', 'B_fine'):
            labels_true = fine_np
            seen = sorted(set(int(s) for s in seen_fine_set))
            cnames = class_names_fine
        else:
            labels_true = coarse_np
            seen = sorted(set(int(s) for s in seen_coarse_set))
            cnames = class_names_coarse
        if labels_true is None or len(seen) == 0:
            continue
        valid = labels_true >= 0
        if valid.sum() == 0:
            continue
        y_true = labels_true[valid]
        y_pred = pred[valid]
        keep = np.isin(y_true, seen)
        y_true = y_true[keep]
        y_pred = y_pred[keep]
        if len(y_true) == 0:
            continue
        save_p = os.path.join(plots_dir, f'{pfx}_confusion_{tag}.png')
        cm = _plot_confusion_matrix(
            y_true, y_pred, seen, save_p,
            title=f'Task {task_id} | {tag} Confusion (norm)',
            class_names=cnames, normalize=True)
        if cm is not None:
            cms[tag] = cm

    if 'B_fine' in cms:
        seen = sorted(set(int(s) for s in seen_fine_set))
        _find_confusing_pairs(
            cms['B_fine'], seen, class_names_fine,
            save_path=os.path.join(
                plots_dir, f'{pfx}_confusing_pairs_B_fine.json'))

    if R is not None and tasks is not None:
        _plot_r_matrix(R,
                       save_path=os.path.join(plots_dir, f'{pfx}_R_matrix.png'),
                       title=f'Task {task_id} | R Matrix')

    feats = test_scores.get('feats_np')
    if feats is not None and fine_np is not None:
        valid = fine_np >= 0
        if valid.sum() > 0:
            feats_k = feats[valid]
            fine_k = fine_np[valid]
            coarse_k = coarse_np[valid] if coarse_np is not None else None
            _plot_tsne(feats_k, fine_k,
                       save_path=os.path.join(plots_dir, f'{pfx}_tsne_fine.png'),
                       title=f'Task {task_id} | t-SNE (fine)',
                       class_names=class_names_fine)
            if coarse_k is not None:
                _plot_tsne(feats_k, coarse_k,
                           save_path=os.path.join(plots_dir, f'{pfx}_tsne_coarse.png'),
                           title=f'Task {task_id} | t-SNE (coarse)',
                           class_names=class_names_coarse)

    if feats is not None and fine_np is not None and banks is not None:
        try:
            protos, cls = banks.flat_fine_bank.get_all_prototypes()
            if protos.size(0) > 0:
                protos_np = protos.detach().cpu().numpy()
                cls_np = cls.detach().cpu().numpy()
                valid = fine_np >= 0
                if valid.sum() > 0:
                    _plot_satellite_assignment(
                        feats[valid], fine_np[valid], protos_np, cls_np,
                        save_path=os.path.join(
                            plots_dir, f'{pfx}_satellite_fine.png'),
                        title=f'Task {task_id} | Satellite (flat_fine)')
        except Exception as e:
            print(f'  [sat plot] 失败: {e}')

    test_scores.pop('feats_np', None)
