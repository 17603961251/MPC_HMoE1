import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import f1_score

from utils import (amp_autocast,
                   _auroc_safe, _aupr_in_safe, _au_oscr,
                   compute_fpr_at_tpr,
                   compute_per_band_accuracy,
                   open_set_macro_f1)
from MPC_HMOE import compute_hier_consistency
from ablation_utils import _to_device_cl

@torch.no_grad()
def eval_nma_only(backbone, heads, banks, loader, device, use_amp,
                  seen_idx, num_known, num_coarse,
                  global_to_coarse, global_to_local, local_to_global,
                  use_bank=False, channels_last=False):
    """Evaluate per-class mean accuracy over seen classes."""
    backbone.eval()
    heads.eval()
    banks.eval()
    cl = bool(channels_last)

    seen_idx_list = sorted(int(s) for s in seen_idx)
    seen_arr = np.asarray(seen_idx_list, dtype=np.int64)

    if use_bank:
        protos_ff, cls_ff = banks.flat_fine_bank.get_all_prototypes()
        num_ff = banks.flat_fine_bank.num_classes
        seen_mask_ff = banks.flat_fine_bank.is_seen
    else:
        pl, clist = [], []
        for t, head in enumerate(heads.flat_fine_heads):
            w = F.normalize(head.weight.detach(), dim=1)
            for li, gi in enumerate(heads.task_fine_global[t]):
                if gi < num_known:
                    pl.append(w[li:li + 1])
                    clist.append(int(gi))
        if pl:
            protos_ff = torch.cat(pl, dim=0).to(device)
            cls_ff = torch.tensor(clist, dtype=torch.long, device=device)
        else:
            protos_ff = None
            cls_ff = None
        num_ff = num_known
        seen_mask_ff = torch.zeros(num_ff, dtype=torch.bool, device=device)
        for g in seen_idx:
            if 0 <= int(g) < num_ff:
                seen_mask_ff[int(g)] = True

    if protos_ff is None or protos_ff.size(0) == 0:
        return {'seen_pcma': float('nan'),
                'B_fine_macro_f1': float('nan'),
                'B_fine_acc': float('nan')}

    all_pred, all_true = [], []
    for images, fine_labels, _ in loader:
        images = _to_device_cl(images, device, cl)
        with amp_autocast(enabled=use_amp):
            f = F.normalize(backbone.get_features(images).float(), dim=1)
        sim = f @ protos_ff.T
        sim_agg = torch.full((f.size(0), num_ff), -1e4,
                             device=device, dtype=sim.dtype)
        sim_agg.scatter_reduce_(
            1, cls_ff.unsqueeze(0).expand(f.size(0), -1),
            sim, reduce='amax')
        sim_agg = sim_agg.masked_fill(~seen_mask_ff.unsqueeze(0), -1e4)
        pred = sim_agg.argmax(dim=1).cpu().numpy()
        all_pred.append(pred)
        all_true.append(fine_labels.numpy())

    if not all_pred:
        return {'seen_pcma': float('nan'),
                'B_fine_macro_f1': float('nan'),
                'B_fine_acc': float('nan')}

    pred = np.concatenate(all_pred)
    true = np.concatenate(all_true)
    valid = np.isin(true, seen_arr)
    if valid.sum() == 0:
        return {'seen_pcma': float('nan'),
                'B_fine_macro_f1': float('nan'),
                'B_fine_acc': float('nan')}

    per_class = []
    for c in seen_idx_list:
        m = (true == c)
        if m.sum() > 0:
            per_class.append(float((pred[m] == c).mean()))
    seen_pcma = float(np.mean(per_class)) if per_class else float('nan')
    acc = float((pred[valid] == true[valid]).mean())
    f1 = float(f1_score(true[valid], pred[valid], labels=seen_idx_list,
                        average='macro', zero_division=0))
    return {'seen_pcma': seen_pcma, 'B_fine_macro_f1': f1, 'B_fine_acc': acc}

@torch.no_grad()
def eval_four_paths(backbone, heads, banks, loader, device, use_amp,
                    seen_idx, num_known, num_coarse,
                    global_to_coarse, global_to_local, local_to_global,
                    proto_energy_T=0.3, use_bank=False, skip_A_fine=False,
                    need_openset=True, idx_to_count=None,
                    coarse_idx_to_count=None,
                    band_split=(0.33, 0.66),
                    consist_T=0.5, return_scores=False,
                    override_ood_score=None,
                    fusion_weights=None,
                    extra_experts=None,
                    channels_last=False,
                    return_danger_logits=False):
    """Evaluate hierarchical classification and open-set expert scores."""
    backbone.eval()
    heads.eval()
    banks.eval()
    cl = bool(channels_last)

    all_f, all_fine, all_coarse = [], [], []
    for images, fine_labels, coarse_labels in tqdm(
            loader, desc='  eval4', leave=False):
        images = _to_device_cl(images, device, cl)
        with amp_autocast(enabled=use_amp):
            f = backbone.get_features(images).float()
        all_f.append(F.normalize(f, dim=1))
        all_fine.append(fine_labels)
        all_coarse.append(coarse_labels)

    feats = torch.cat(all_f, 0)
    fine_np = torch.cat(all_fine, 0).numpy()
    coarse_np = (torch.cat(all_coarse, 0).numpy()
                 if len(all_coarse) > 0
                 else np.full(feats.size(0), -1, dtype=np.int64))
    N = feats.size(0)

    g2c_np = global_to_coarse.cpu().numpy()

    seen_fine_set = set(int(s) for s in seen_idx)
    seen_coarse_set = set()
    for s in seen_idx:
        if 0 <= int(s) < len(g2c_np) and g2c_np[int(s)] >= 0:
            seen_coarse_set.add(int(g2c_np[int(s)]))

    if len(seen_coarse_set) > 0:
        seen_coarse_arr = np.array(sorted(seen_coarse_set), dtype=np.int64)
        is_coarse_known_arr = np.isin(coarse_np, seen_coarse_arr)
        coarse_known_np = np.where(is_coarse_known_arr,
                                   coarse_np, -1).astype(np.int64)
    else:
        is_coarse_known_arr = np.zeros(N, dtype=bool)
        coarse_known_np = np.full(N, -1, dtype=np.int64)

    fine_is_known = fine_np >= 0
    coarse_is_known = coarse_known_np >= 0

    if use_bank:
        protos_c, cls_c = banks.coarse_bank.get_all_prototypes()
        num_c = banks.coarse_bank.num_classes
        seen_mask_c = banks.coarse_bank.is_seen
    else:
        proto_list, cls_list = [], []
        for t, head in enumerate(heads.coarse_heads):
            w = F.normalize(head.weight.detach(), dim=1)
            for li, gi in enumerate(heads.task_coarse_global[t]):
                proto_list.append(w[li:li + 1])
                cls_list.append(int(gi))
        if proto_list:
            protos_c = torch.cat(proto_list, dim=0).to(device)
            cls_c = torch.tensor(cls_list, dtype=torch.long, device=device)
        else:
            protos_c = None
            cls_c = None
        num_c = num_coarse
        seen_mask_c = torch.zeros(num_c, dtype=torch.bool, device=device)
        for g in (cls_list if proto_list else []):
            seen_mask_c[g] = True

    logits_A_coarse = np.full((N, num_c), -1e4, dtype=np.float64)
    if protos_c is not None and protos_c.size(0) > 0:
        sim_c = feats @ protos_c.T
        sim_c_agg = torch.full((N, num_c), -1e4, device=device,
                               dtype=sim_c.dtype)
        sim_c_agg.scatter_reduce_(
            1, cls_c.unsqueeze(0).expand(N, -1), sim_c, reduce='amax')
        sim_c_agg = sim_c_agg.masked_fill(~seen_mask_c.unsqueeze(0), -1e4)
        pred_A_coarse = sim_c_agg.argmax(dim=1).cpu().numpy()
        score_A_coarse = (proto_energy_T * torch.logsumexp(
            sim_c_agg / proto_energy_T, dim=1)).cpu().numpy()
        logits_A_coarse = sim_c_agg.cpu().numpy()
    else:
        pred_A_coarse = np.full(N, -1, dtype=np.int64)
        score_A_coarse = np.full(N, -1e4, dtype=np.float64)

    if skip_A_fine:
        pred_A_fine = np.full(N, -1, dtype=np.int64)
        score_A_fine = np.full(N, -1e4, dtype=np.float64)
    else:
        pred_A_fine = np.full(N, -1, dtype=np.int64)
        score_A_fine = np.full(N, -1e4, dtype=np.float64)
        for c in range(num_coarse):
            idx = np.where(pred_A_coarse == c)[0]
            if len(idx) == 0:
                continue
            feats_c = feats[torch.from_numpy(idx).to(device)]
            n_c_idx = len(idx)
            k_local = int(heads.fine_counts[c])
            local_logits = torch.full((n_c_idx, k_local), -1e4,
                                      device=device, dtype=feats_c.dtype)

            if use_bank:
                protos_f, cls_f = banks.fine_banks[c].get_all_prototypes()
                if protos_f.size(0) > 0:
                    protos_f = protos_f.to(device)
                    cls_f = cls_f.to(device)
                    sim_f = feats_c @ protos_f.T
                    sim_f_agg = torch.full((n_c_idx, k_local), -1e4,
                                           device=device,
                                           dtype=sim_f.dtype)
                    sim_f_agg.scatter_reduce_(
                        1, cls_f.unsqueeze(0).expand(n_c_idx, -1), sim_f,
                        reduce='amax')
                    sim_f_agg = sim_f_agg.masked_fill(
                        ~banks.fine_banks[c].is_seen.unsqueeze(0), -1e4)
                    local_logits = sim_f_agg
            else:
                for t in range(heads.num_tasks):
                    head = heads.fine_heads_list[t][c]
                    if head is None:
                        continue
                    logits_t = head(feats_c).float()
                    logits_t = logits_t / head.scale.clamp(min=1e-6)
                    local_map = heads.task_coarse_to_fine_local[t].get(c, {})
                    for g_fine, li in local_map.items():
                        if li >= logits_t.size(1):
                            continue
                        lid = int(global_to_local[g_fine].item())
                        if 0 <= lid < k_local:
                            local_logits[:, lid] = torch.maximum(
                                local_logits[:, lid], logits_t[:, li])
                for t in range(heads.num_tasks):
                    flat_head = heads.flat_fine_heads[t]
                    flat_logits = flat_head(feats_c).float()
                    flat_logits = flat_logits / flat_head.scale.clamp(min=1e-6)
                    full_map = heads.task_coarse_to_fine_global_full[t].get(
                        c, [])
                    for g_fine in full_map:
                        try:
                            li = heads.task_fine_global[t].index(g_fine)
                        except ValueError:
                            continue
                        if li >= flat_logits.size(1):
                            continue
                        lid = int(global_to_local[g_fine].item())
                        if 0 <= lid < k_local:
                            local_logits[:, lid] = torch.maximum(
                                local_logits[:, lid], flat_logits[:, li])
                seen_mask_local = torch.zeros(k_local, dtype=torch.bool,
                                              device=device)
                for t in range(heads.num_tasks):
                    full_map = heads.task_coarse_to_fine_global_full[t].get(
                        c, [])
                    for g_fine in full_map:
                        lid = int(global_to_local[g_fine].item())
                        if 0 <= lid < k_local:
                            seen_mask_local[lid] = True
                local_logits = local_logits.masked_fill(
                    ~seen_mask_local.unsqueeze(0), -1e4)

            local_pred = local_logits.argmax(dim=1).cpu().numpy()
            e_local = local_logits.max(dim=1).values.cpu().numpy()
            score_A_fine[idx] = e_local
            for j, lid in enumerate(local_pred):
                g = local_to_global.get((c, int(lid)), None)
                pred_A_fine[int(idx[j])] = g if g is not None else -1

    if use_bank:
        protos_ff, cls_ff = banks.flat_fine_bank.get_all_prototypes()
        num_ff = banks.flat_fine_bank.num_classes
        seen_mask_ff = banks.flat_fine_bank.is_seen
    else:
        proto_list, cls_list = [], []
        for t, head in enumerate(heads.flat_fine_heads):
            w = F.normalize(head.weight.detach(), dim=1)
            for li, gi in enumerate(heads.task_fine_global[t]):
                if gi < num_known:
                    proto_list.append(w[li:li + 1])
                    cls_list.append(int(gi))
        if proto_list:
            protos_ff = torch.cat(proto_list, dim=0).to(device)
            cls_ff = torch.tensor(cls_list, dtype=torch.long, device=device)
        else:
            protos_ff = None
            cls_ff = None
        num_ff = num_known
        seen_mask_ff = torch.zeros(num_ff, dtype=torch.bool, device=device)
        for g in seen_idx:
            if 0 <= int(g) < num_ff:
                seen_mask_ff[int(g)] = True

    sim_ff_agg = None
    if protos_ff is not None and protos_ff.size(0) > 0:
        sim_ff = feats @ protos_ff.T
        sim_ff_agg = torch.full((N, num_ff), -1e4, device=device,
                                dtype=sim_ff.dtype)
        sim_ff_agg.scatter_reduce_(
            1, cls_ff.unsqueeze(0).expand(N, -1), sim_ff, reduce='amax')
        sim_ff_agg = sim_ff_agg.masked_fill(
            ~seen_mask_ff.unsqueeze(0), -1e4)
        pred_B_fine = sim_ff_agg.argmax(dim=1).cpu().numpy()
        score_B_fine = (proto_energy_T * torch.logsumexp(
            sim_ff_agg / proto_energy_T, dim=1)).cpu().numpy()
    else:
        pred_B_fine = np.full(N, -1, dtype=np.int64)
        score_B_fine = np.full(N, -1e4, dtype=np.float64)

    g2c = g2c_np
    if pred_B_fine is not None and len(pred_B_fine) == N:
        pred_B_coarse = np.where(
            (pred_B_fine >= 0) & (pred_B_fine < len(g2c)),
            g2c[np.clip(pred_B_fine, 0, len(g2c) - 1)], -1)
    else:
        pred_B_coarse = np.full(N, -1, dtype=np.int64)

    logits_B_coarse = np.full((N, num_coarse), -1e4, dtype=np.float64)
    score_B_coarse = np.full(N, -1e4, dtype=np.float64)
    if protos_ff is not None and protos_ff.size(0) > 0:
        sim_ff_np = sim_ff_agg.cpu().numpy()
        for c in range(num_coarse):
            mask_c = (g2c == c)
            if not mask_c.any():
                continue
            sub = sim_ff_np[:, mask_c]
            score_B_coarse = np.maximum(score_B_coarse, sub.max(axis=1))
            m = sub.max(axis=1, keepdims=True)
            lse = m + np.log(np.exp(sub - m).sum(axis=1, keepdims=True)
                             + 1e-12)
            logits_B_coarse[:, c] = lse.squeeze(1)
    else:
        score_B_coarse = score_B_fine.copy()

    consist_scores = {}
    if logits_A_coarse is not None:
        consist_scores = compute_hier_consistency(
            logits_A_coarse, logits_B_coarse, T=consist_T)

    fused = None
    if fusion_weights is not None:
        score_dict = {
            'A_coarse': score_A_coarse,
            'A_fine': score_A_fine,
            'B_coarse': score_B_coarse,
            'B_fine': score_B_fine,
        }
        if consist_scores:
            for ckey in ['cos', 'negkl', 'symkl', 'js']:
                v = consist_scores.get(ckey)
                if v is not None and len(v) == N:
                    score_dict[f'consist_{ckey}'] = v
        if extra_experts:
            for name, score in extra_experts.items():
                if score is not None and len(score) == N:
                    score_dict[name] = score

        ns = {}
        for k, v in score_dict.items():
            if v is None:
                continue
            s = np.asarray(v, dtype=np.float64)
            s = s[np.isfinite(s)]
            if s.size < 10:
                ns[k] = (0.0, 1.0)
            else:
                ns[k] = (float(np.quantile(s, 0.05)),
                         float(np.quantile(s, 0.95)))
        from MPC_HMOE import apply_fusion_weights_stable as _apply
        fused = _apply(score_dict, fusion_weights, ns)
        if fused is not None:
            score_A_coarse = fused
            score_A_fine = fused
            score_B_coarse = fused
            score_B_fine = fused

    if override_ood_score is not None:
        ood_arr = np.asarray(override_ood_score, dtype=np.float64)
        if ood_arr.shape[0] != N:
            raise ValueError(
                f'override_ood_score 长度 {ood_arr.shape[0]} '
                f'与样本数 {N} 不一致')
        score_A_coarse = ood_arr
        score_A_fine = ood_arr
        score_B_coarse = ood_arr
        score_B_fine = ood_arr

    def _cls(pred, labels, cset):
        cset_list = list(cset)
        valid = (labels >= 0) & np.isin(labels, cset_list)
        pca = {}
        for c in cset_list:
            m = (labels == c) & valid
            if m.sum() > 0:
                pca[int(c)] = float((pred[m] == c).mean())
        if valid.sum() > 0 and pca:
            acc = float((pred[valid] == labels[valid]).mean())
            present = sorted(pca.keys())
            f1 = float(f1_score(labels[valid], pred[valid],
                                labels=present, average='macro',
                                zero_division=0))
        else:
            acc = float('nan')
            f1 = float('nan')
        nma = float(np.mean(list(pca.values()))) if pca else float('nan')
        return acc, f1, nma, pca

    def _open(scores, preds, labels_for_oscr, is_known_mask):
        if not need_openset:
            return (float('nan'), float('nan'),
                    float('nan'), float('nan'))
        auroc = _auroc_safe(scores, is_known_mask)
        aupr = _aupr_in_safe(scores, is_known_mask)
        oscr = _au_oscr(scores, labels_for_oscr, preds)
        fpr95 = compute_fpr_at_tpr(scores, is_known_mask, target_tpr=0.95)
        return auroc, aupr, oscr, fpr95

    out = {}
    tag_specs = [
        ('A_coarse', pred_A_coarse, score_A_coarse, coarse_known_np,
         seen_coarse_set, coarse_known_np, coarse_is_known),
        ('A_fine', pred_A_fine, score_A_fine, fine_np,
         seen_fine_set, fine_np, fine_is_known),
        ('B_coarse', pred_B_coarse, score_B_coarse, coarse_known_np,
         seen_coarse_set, coarse_known_np, coarse_is_known),
        ('B_fine', pred_B_fine, score_B_fine, fine_np,
         seen_fine_set, fine_np, fine_is_known),
    ]
    for tag, pred, score, labels, cset, labels_oscr, is_known_mask in tag_specs:
        if tag == 'A_fine' and skip_A_fine:
            out[f'{tag}_acc'] = float('nan')
            out[f'{tag}_macro_f1'] = float('nan')
            out[f'{tag}_open_macro_f1'] = float('nan')
            out[f'{tag}_nma'] = float('nan')
            out[f'{tag}_per_class_acc'] = {}
            out[f'{tag}_auroc'] = float('nan')
            out[f'{tag}_aupr_in'] = float('nan')
            out[f'{tag}_oscr_ap'] = float('nan')
            out[f'{tag}_fpr_at_95tpr'] = float('nan')
            continue
        acc, f1, nma, pca = _cls(pred, labels, cset)
        out[f'{tag}_acc'] = acc
        out[f'{tag}_macro_f1'] = f1
        out[f'{tag}_nma'] = nma
        out[f'{tag}_per_class_acc'] = pca
        out[f'{tag}_open_macro_f1'] = open_set_macro_f1(
            pred, labels_oscr, cset, unknown_label=-1)
        auroc, aupr, oscr, fpr95 = _open(
            score, pred, labels_oscr, is_known_mask)
        out[f'{tag}_auroc'] = auroc
        out[f'{tag}_aupr_in'] = aupr
        out[f'{tag}_oscr_ap'] = oscr
        out[f'{tag}_fpr_at_95tpr'] = fpr95

    if fusion_weights is not None and fused is not None:
        acc_c, f1_c, nma_c, _ = _cls(pred_B_coarse, coarse_known_np,
                                     seen_coarse_set)
        out['Fused_coarse_acc'] = acc_c
        out['Fused_coarse_macro_f1'] = f1_c
        out['Fused_coarse_nma'] = nma_c
        out['Fused_coarse_open_macro_f1'] = open_set_macro_f1(
            pred_B_coarse, coarse_known_np, seen_coarse_set, unknown_label=-1)
        auroc_c, aupr_c, oscr_c, fpr_c = _open(
            score_A_coarse, pred_B_coarse, coarse_known_np, coarse_is_known)
        out['Fused_coarse_auroc'] = auroc_c
        out['Fused_coarse_aupr_in'] = aupr_c
        out['Fused_coarse_oscr_ap'] = oscr_c
        out['Fused_coarse_fpr_at_95tpr'] = fpr_c

        acc_f, f1_f, nma_f, _ = _cls(pred_B_fine, fine_np, seen_fine_set)
        out['Fused_fine_acc'] = acc_f
        out['Fused_fine_macro_f1'] = f1_f
        out['Fused_fine_nma'] = nma_f
        out['Fused_fine_open_macro_f1'] = open_set_macro_f1(
            pred_B_fine, fine_np, seen_fine_set, unknown_label=-1)
        auroc_f, aupr_f, oscr_f, fpr_f = _open(
            score_A_fine, pred_B_fine, fine_np, fine_is_known)
        out['Fused_fine_auroc'] = auroc_f
        out['Fused_fine_aupr_in'] = aupr_f
        out['Fused_fine_oscr_ap'] = oscr_f
        out['Fused_fine_fpr_at_95tpr'] = fpr_f

    if consist_scores:
        for ckey in ['consist_hard', 'consist_cos', 'consist_negkl',
                     'consist_symkl', 'consist_js']:
            metric = ckey.replace('consist_', '')
            score = consist_scores.get(metric)
            if score is None:
                continue
            auroc = _auroc_safe(score, coarse_is_known)
            aupr = _aupr_in_safe(score, coarse_is_known)
            oscr = (_au_oscr(score, coarse_np, pred_B_coarse)
                    if need_openset else float('nan'))
            out[f'{ckey}_auroc'] = auroc
            out[f'{ckey}_aupr_in'] = aupr
            out[f'{ckey}_oscr_ap'] = oscr

    known_coarse_mask = is_coarse_known_arr.astype(bool)
    fine_known_in_kc = known_coarse_mask & fine_is_known
    fine_unknown_in_kc = known_coarse_mask & (~fine_is_known)

    _diag_keys_default = [
        'fine_within_known_coarse_auroc',
        'fine_within_known_coarse_aupr_in',
        'fine_within_known_coarse_fpr95',
        'fine_within_known_coarse_unknown_reject_rate',
        'fine_within_known_coarse_n_known',
        'fine_within_known_coarse_n_unknown',
        'fine_within_known_coarse_B_fine_auroc',
        'fine_within_known_coarse_B_fine_aupr_in',
        'fine_within_known_coarse_A_fine_auroc',
    ]
    if extra_experts:
        for _name in extra_experts.keys():
            _diag_keys_default.append(
                f'fine_within_known_coarse_{_name}_auroc')
    for _k in _diag_keys_default:
        out.setdefault(_k, float('nan'))

    if fine_known_in_kc.sum() > 0 and fine_unknown_in_kc.sum() > 0:
        sub_mask = known_coarse_mask
        sub_known = fine_is_known[sub_mask].astype(bool)
        out['fine_within_known_coarse_n_known'] = int(sub_known.sum())
        out['fine_within_known_coarse_n_unknown'] = int((~sub_known).sum())

        try:
            sub_scores_Bf = np.asarray(
                score_B_fine, dtype=np.float64)[sub_mask]
            out['fine_within_known_coarse_B_fine_auroc'] = _auroc_safe(
                sub_scores_Bf, sub_known)
            out['fine_within_known_coarse_B_fine_aupr_in'] = _aupr_in_safe(
                sub_scores_Bf, sub_known)

            out['fine_within_known_coarse_auroc'] = _auroc_safe(
                sub_scores_Bf, sub_known)
            out['fine_within_known_coarse_aupr_in'] = _aupr_in_safe(
                sub_scores_Bf, sub_known)
            out['fine_within_known_coarse_fpr95'] = compute_fpr_at_tpr(
                sub_scores_Bf, sub_known, target_tpr=0.95)

            s_known = sub_scores_Bf[sub_known]
            s_known = s_known[np.isfinite(s_known)]
            if s_known.size > 0:
                thr = float(np.quantile(s_known, 0.05))
                s_unk = sub_scores_Bf[~sub_known]
                s_unk = s_unk[np.isfinite(s_unk)]
                if s_unk.size > 0:
                    out['fine_within_known_coarse_unknown_reject_rate'] = \
                        float((s_unk < thr).mean())
        except Exception as _e:
            print(f'  [diag] B_fine 诊断失败: {_e}')

        if not skip_A_fine:
            try:
                sub_scores_Af = np.asarray(
                    score_A_fine, dtype=np.float64)[sub_mask]
                out['fine_within_known_coarse_A_fine_auroc'] = _auroc_safe(
                    sub_scores_Af, sub_known)
            except Exception:
                pass

        if extra_experts:
            for _name, _sc in extra_experts.items():
                try:
                    s = np.asarray(_sc, dtype=np.float64)
                    if s.size != N:
                        continue
                    s = s[sub_mask]
                    out[f'fine_within_known_coarse_{_name}_auroc'] = \
                        _auroc_safe(s, sub_known)
                except Exception:
                    pass

    out['A_coarse_band'] = None
    out['A_fine_band'] = None
    out['B_coarse_band'] = None
    out['B_fine_band'] = None

    if coarse_idx_to_count is not None and len(seen_coarse_set) > 0:
        out['A_coarse_band'] = compute_per_band_accuracy(
            {'labels': coarse_known_np, 'preds': pred_A_coarse},
            sorted(seen_coarse_set), coarse_idx_to_count,
            band_split=band_split)
        out['B_coarse_band'] = compute_per_band_accuracy(
            {'labels': coarse_known_np, 'preds': pred_B_coarse},
            sorted(seen_coarse_set), coarse_idx_to_count,
            band_split=band_split)

    if idx_to_count is not None and len(seen_fine_set) > 0:
        if not skip_A_fine:
            out['A_fine_band'] = compute_per_band_accuracy(
                {'labels': fine_np, 'preds': pred_A_fine},
                sorted(seen_fine_set), idx_to_count,
                band_split=band_split)
        out['B_fine_band'] = compute_per_band_accuracy(
            {'labels': fine_np, 'preds': pred_B_fine},
            sorted(seen_fine_set), idx_to_count,
            band_split=band_split)

    if return_scores:
        scores_pack = {
            'A_coarse': score_A_coarse,
            'A_fine': score_A_fine,
            'B_coarse': score_B_coarse,
            'B_fine': score_B_fine,
            'consist_hard': consist_scores.get('hard'),
            'consist_cos': consist_scores.get('cos'),
            'consist_negkl': consist_scores.get('negkl'),
            'consist_symkl': consist_scores.get('symkl'),
            'consist_js': consist_scores.get('js'),
            'fine_np': fine_np,
            'coarse_np': coarse_np,
            'pred_B_fine': pred_B_fine,
            'pred_A_coarse': pred_A_coarse,
            'pred_A_fine': pred_A_fine,
            'pred_B_coarse': pred_B_coarse,
            'labels_fine': fine_np,
            'labels_coarse': coarse_known_np,
            'feats_np': feats.detach().cpu().numpy(),
            'seen_fine_set': sorted(int(s) for s in seen_fine_set),
            'seen_coarse_set': sorted(int(s) for s in seen_coarse_set),
            'fine_is_known': fine_is_known,
            'coarse_is_known': coarse_is_known,
        }
        if return_danger_logits:
            scores_pack['danger_logits_coarse'] = np.asarray(
                logits_A_coarse, dtype=np.float32)
            scores_pack['danger_logits_fine'] = (
                sim_ff_agg.detach().cpu().numpy().astype(np.float32, copy=False)
                if sim_ff_agg is not None else None
            )
            scores_pack['danger_logits_source'] = (
                'mpc_prototype_banks' if use_bank
                else 'hierarchical_classification_heads'
            )
        if extra_experts:
            for name, score in extra_experts.items():
                if score is not None and len(score) == N:
                    scores_pack[name] = score
        out['_scores'] = scores_pack
    return out
