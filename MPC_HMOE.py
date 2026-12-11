import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import CosineClassifier, AdaptiveStarPrototypes
from utils import amp_autocast

def compute_sat_budget(fine_names, class_counts, max_sat=12,
                       head_ratio=0.33, tail_ratio=0.33,
                       head_budget=2, medium_budget=None):
    """Allocate prototype capacity according to class frequency."""
    if medium_budget is None:
        medium_budget = max(head_budget + 1, max_sat // 2)
    head_budget = max(2, int(head_budget))
    medium_budget = max(head_budget + 1, int(medium_budget))
    max_sat = max(medium_budget, int(max_sat))

    sorted_keys = sorted(fine_names, key=lambda c: -int(class_counts.get(c, 0)))
    n = len(sorted_keys)
    n_head = max(1, int(round(n * head_ratio)))
    n_tail = max(1, int(round(n * tail_ratio)))

    budget = {}
    for i, key in enumerate(sorted_keys):
        if i < n_head:
            budget[key] = head_budget
        elif i < n - n_tail:
            budget[key] = medium_budget
        else:
            budget[key] = max_sat
    return budget

class MultiTaskHierarchicalHeads(nn.Module):
    def __init__(self, feat_dim, num_coarse, fine_counts, scale_init=16.0):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.num_coarse = int(num_coarse)
        if isinstance(fine_counts, int):
            fine_counts = [int(fine_counts)] * self.num_coarse
        self.fine_counts = [int(x) for x in fine_counts]
        self.scale_init = float(scale_init)

        self.coarse_heads = nn.ModuleList()
        self.flat_fine_heads = nn.ModuleList()
        self.fine_heads_list = nn.ModuleList()

        self.task_coarse_global = []
        self.task_fine_global = []
        self.task_coarse_to_fine_local = []
        self.task_coarse_to_fine_global_full = []

        self.num_tasks = 0

    def add_task_head(self, new_fine_classes, class_to_idx,
                      fine_to_coarse_idx, fine_to_local_fine_idx,
                      device=None):
        task_id = self.num_tasks
        if device is None:
            device = torch.device('cpu')
        else:
            device = torch.device(device)

        coarse_set = set()
        for c in new_fine_classes:
            coarse_set.add(int(fine_to_coarse_idx[c]))
        task_coarse_global = sorted(coarse_set)
        task_fine_global = [int(class_to_idx[c]) for c in new_fine_classes]

        coarse_to_fine_global_full = {}
        for c in new_fine_classes:
            cid = int(fine_to_coarse_idx[c])
            g = int(class_to_idx[c])
            coarse_to_fine_global_full.setdefault(cid, []).append(g)

        coarse_to_fine_global = {
            cid: fl for cid, fl in coarse_to_fine_global_full.items()
            if len(fl) >= 2
        }
        skipped = [cid for cid in coarse_to_fine_global_full
                   if cid not in coarse_to_fine_global]
        if skipped:
            print(f'  [head] task{task_id}: 跳过退化粗类 fine_head '
                  f'(细类<2): {skipped}')

        coarse_to_fine_local = {}
        for cid, fl in coarse_to_fine_global.items():
            coarse_to_fine_local[cid] = {g: i for i, g in enumerate(fl)}

        coarse_head = CosineClassifier(
            self.feat_dim, len(task_coarse_global),
            self.scale_init).to(device)
        flat_fine_head = CosineClassifier(
            self.feat_dim, len(task_fine_global),
            self.scale_init).to(device)

        fine_heads = nn.ModuleList()
        for c_global in range(self.num_coarse):
            if c_global in coarse_to_fine_global:
                n = len(coarse_to_fine_global[c_global])
                fine_heads.append(CosineClassifier(
                    self.feat_dim, n, self.scale_init).to(device))
            else:
                fine_heads.append(None)

        self.coarse_heads.append(coarse_head)
        self.flat_fine_heads.append(flat_fine_head)
        self.fine_heads_list.append(fine_heads)

        self.task_coarse_global.append(task_coarse_global)
        self.task_fine_global.append(task_fine_global)
        self.task_coarse_to_fine_local.append(coarse_to_fine_local)
        self.task_coarse_to_fine_global_full.append(coarse_to_fine_global_full)

        self.num_tasks += 1
        return task_id

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad_(True)

    def forward_coarse_task(self, feats, task_id):
        return self.coarse_heads[task_id](feats)

    def forward_flat_fine_task(self, feats, task_id):
        return self.flat_fine_heads[task_id](feats)

    def all_coarse_logits(self, feats):
        B = feats.size(0)
        device = feats.device
        acc = [None] * self.num_coarse
        for t, head in enumerate(self.coarse_heads):
            logits_t = head(feats)
            for li, gi in enumerate(self.task_coarse_global[t]):
                if acc[gi] is None:
                    acc[gi] = [logits_t[:, li]]
                else:
                    acc[gi].append(logits_t[:, li])
        outs = []
        for i in range(self.num_coarse):
            if acc[i] is None:
                outs.append(torch.full((B,), -1e4, device=device))
            else:
                outs.append(torch.stack(acc[i], dim=0).mean(dim=0))
        return torch.stack(outs, dim=1)

    def all_flat_fine_logits(self, feats, num_known):
        B = feats.size(0)
        device = feats.device
        outs = [None] * num_known
        for t, head in enumerate(self.flat_fine_heads):
            logits_t = head(feats)
            for li, gi in enumerate(self.task_fine_global[t]):
                if gi < num_known:
                    outs[gi] = logits_t[:, li]
        for i in range(num_known):
            if outs[i] is None:
                outs[i] = torch.full((B,), -1e4, device=device)
        return torch.stack(outs, dim=1)

class HierBanks(nn.Module):
    def __init__(self, feat_dim, num_coarse, fine_counts, num_fine_flat,
                 max_sat=12, sat_budget_per_class=None):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.num_coarse = int(num_coarse)
        if isinstance(fine_counts, int):
            fine_counts = [int(fine_counts)] * self.num_coarse
        self.fine_counts = [int(x) for x in fine_counts]
        self.num_fine_flat = int(num_fine_flat)
        self.max_sat = int(max_sat)

        self.sat_budget_per_class = dict(sat_budget_per_class or {})

        self.coarse_bank = AdaptiveStarPrototypes(
            self.num_coarse, feat_dim, max_sat=max_sat)
        self.fine_banks = nn.ModuleList([
            AdaptiveStarPrototypes(self.fine_counts[c], feat_dim,
                                    max_sat=max_sat)
            for c in range(self.num_coarse)
        ])
        self.flat_fine_bank = AdaptiveStarPrototypes(
            self.num_fine_flat, feat_dim, max_sat=max_sat)

    def _budget(self, g):
        if g in self.sat_budget_per_class:
            return int(self.sat_budget_per_class[g])
        return max(4, self.max_sat // 2)

    @torch.no_grad()
    def normalize_all(self):
        self.coarse_bank.normalize()
        for b in self.fine_banks:
            b.normalize()
        self.flat_fine_bank.normalize()

    @torch.no_grad()
    def set_seen_from_classes(self, seen_keys, class_to_idx,
                              fine_to_coarse_idx, fine_to_local_fine_idx):
        for key in seen_keys:
            cid = int(fine_to_coarse_idx[key])
            lid = int(fine_to_local_fine_idx[key])
            g = int(class_to_idx[key])
            if 0 <= cid < self.num_coarse:
                self.coarse_bank.is_seen[cid] = True
                if 0 <= lid < self.fine_counts[cid]:
                    self.fine_banks[cid].is_seen[lid] = True
            if 0 <= g < self.num_fine_flat:
                self.flat_fine_bank.is_seen[g] = True

    @torch.no_grad()
    def refresh_banks(self, seen_keys, new_keys, class_to_idx,
                       fine_to_coarse_idx, fine_to_local_fine_idx,
                       coarse_means, local_fine_means, flat_fine_means,
                       sat_coarse=None, sat_local_fine=None,
                       sat_flat_fine=None, sat_decay=0.9):
        dev = self.coarse_bank.stars.device
        sat_coarse = sat_coarse or {}
        sat_local_fine = sat_local_fine or {}
        sat_flat_fine = sat_flat_fine or {}

        for key in seen_keys:
            cid = int(fine_to_coarse_idx[key])
            lid = int(fine_to_local_fine_idx[key])
            g = int(class_to_idx[key])

            if cid in coarse_means and 0 <= cid < self.num_coarse:
                self.coarse_bank.stars[cid] = F.normalize(
                    coarse_means[cid].to(dev), dim=0)
            if (cid, lid) in local_fine_means and \
                    0 <= cid < self.num_coarse and \
                    0 <= lid < self.fine_counts[cid]:
                self.fine_banks[cid].stars[lid] = F.normalize(
                    local_fine_means[(cid, lid)].to(dev), dim=0)
            if g in flat_fine_means and 0 <= g < self.num_fine_flat:
                self.flat_fine_bank.stars[g] = F.normalize(
                    flat_fine_means[g].to(dev), dim=0)

        for key in new_keys:
            cid = int(fine_to_coarse_idx[key])
            lid = int(fine_to_local_fine_idx[key])
            g = int(class_to_idx[key])

            sats_c = sat_coarse.get(cid, [])
            if sats_c and 0 <= cid < self.num_coarse:
                c_budget = max(
                    [self._budget(int(class_to_idx[k]))
                     for k in new_keys
                     if int(fine_to_coarse_idx[k]) == cid] or
                    [max(4, self.max_sat // 2)])
                self.coarse_bank.add_satellites_merged(
                    cid, sats_c, budget=min(c_budget, self.max_sat),
                    decay=sat_decay)

            sats_lf = sat_local_fine.get((cid, lid), [])
            if sats_lf and 0 <= cid < self.num_coarse and \
                    0 <= lid < self.fine_counts[cid]:
                budget_lf = min(self._budget(g), self.max_sat)
                self.fine_banks[cid].add_satellites_merged(
                    lid, sats_lf, budget=budget_lf, decay=sat_decay)

            sats_ff = sat_flat_fine.get(g, [])
            if sats_ff and 0 <= g < self.num_fine_flat:
                budget_ff = min(self._budget(g), self.max_sat)
                self.flat_fine_bank.add_satellites_merged(
                    g, sats_ff, budget=budget_ff, decay=sat_decay)

        self.set_seen_from_classes(seen_keys, class_to_idx,
                                    fine_to_coarse_idx,
                                    fine_to_local_fine_idx)
        self.normalize_all()

    @torch.no_grad()
    def merge_discovered_satellites(self, sat_coarse, sat_local_fine,
                                      sat_flat_fine, sat_decay=0.9):
        for cid, sats in sat_coarse.items():
            if sats and 0 <= cid < self.num_coarse:
                c_budget = max(4, self.max_sat // 2)
                self.coarse_bank.add_satellites_merged(
                    cid, sats, budget=min(c_budget, self.max_sat),
                    decay=sat_decay)
        for (cid, lid), sats in sat_local_fine.items():
            if (0 <= cid < self.num_coarse and
                    0 <= lid < self.fine_counts[cid]):
                budget = max(4, self.max_sat // 2)
                self.fine_banks[cid].add_satellites_merged(
                    lid, sats, budget=budget, decay=sat_decay)
        for g, sats in sat_flat_fine.items():
            if 0 <= g < self.num_fine_flat:
                budget = min(self._budget(int(g)), self.max_sat)
                self.flat_fine_bank.add_satellites_merged(
                    g, sats, budget=budget, decay=sat_decay)
        self.normalize_all()

def _softmax_np(x, T=1.0):
    x = np.asarray(x, dtype=np.float64) / max(T, 1e-6)
    m = x.max(axis=1, keepdims=True)
    e = np.exp(x - m)
    return e / (e.sum(axis=1, keepdims=True) + 1e-12)

def compute_hier_consistency(logits_A_coarse, logits_B_coarse, T=0.5):
    """Compute hierarchical consistency scores."""
    P_A = _softmax_np(logits_A_coarse, T)
    P_B = _softmax_np(logits_B_coarse, T)

    aA = logits_A_coarse.argmax(axis=1)
    aB = logits_B_coarse.argmax(axis=1)
    hard = (aA == aB).astype(np.float64)
    cos = (P_A * P_B).sum(axis=1)

    log_PA = np.log(P_A + 1e-12)
    log_PB = np.log(P_B + 1e-12)
    kl_AB = (P_A * (log_PA - log_PB)).sum(axis=1)
    kl_BA = (P_B * (log_PB - log_PA)).sum(axis=1)
    negkl = -kl_AB
    symkl = -0.5 * (kl_AB + kl_BA)

    M = 0.5 * (P_A + P_B)
    log_M = np.log(M + 1e-12)
    js_dist = 0.5 * (P_A * (log_PA - log_M)).sum(axis=1) + \
              0.5 * (P_B * (log_PB - log_M)).sum(axis=1)
    js = -js_dist

    return {'hard': hard, 'cos': cos, 'negkl': negkl,
            'symkl': symkl, 'js': js}

def apply_fusion_weights_stable(scores_dict, weights, norm_stats):
    keys = [k for k in weights if scores_dict.get(k) is not None]
    if len(keys) == 0:
        return None
    valid_keys = [k for k in keys if k in norm_stats]
    if len(valid_keys) == 0:
        return None

    N = len(scores_dict[valid_keys[0]])
    fused = np.zeros(N, dtype=np.float64)
    w_sum = 0.0
    for k in valid_keys:
        s = np.asarray(scores_dict[k], dtype=np.float64)
        p5, p95 = norm_stats[k]
        finite = np.isfinite(s)
        if not finite.all():
            s = np.where(finite, s, p5)
        s_norm = np.clip((s - p5) / (p95 - p5 + 1e-8), 0.0, 1.0)
        fused += weights[k] * s_norm
        w_sum += weights[k]
    if w_sum > 1e-8:
        fused = fused / w_sum
    return fused

def _loader_signature(loader):
    import hashlib
    if hasattr(loader.dataset, 'samples'):
        paths = [s[0] for s in loader.dataset.samples]
    elif hasattr(loader.dataset, 'a') and hasattr(loader.dataset, 'b'):
        paths = []
        for sub in [loader.dataset.a, loader.dataset.b]:
            if hasattr(sub, 'samples'):
                paths.extend([s[0] for s in sub.samples])
    else:
        return 'unknown'
    h = hashlib.md5('|'.join(paths).encode()).hexdigest()[:12]
    return h

@torch.inference_mode()
def _extract_feats_for_knn(backbone, loader, device, use_amp,
                            scale=1.0, hflip=False,
                            cache_dir=None, cache_tag='feat'):
    backbone.eval()

    cache_path = None
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        sig = _loader_signature(loader)
        fname = f'{cache_tag}_s{scale}_hf{int(hflip)}_{sig}.pt'
        cache_path = os.path.join(cache_dir, fname)
        if os.path.exists(cache_path):
            try:
                obj = torch.load(cache_path, map_location='cpu')
                return obj['feats'], obj['labels']
            except Exception as e:
                print(f'  [feat_cache] 读失败 {cache_path}: {e}，重新提取')
                cache_path = None

    feats_list, fine_list = [], []
    for images, fine_labels, _ in loader:
        images = images.to(device, non_blocking=True)
        if abs(scale - 1.0) > 1e-6:
            ns = max(8, int(images.size(-1) * scale))
            images = F.interpolate(images, size=(ns, ns),
                                    mode='bilinear', align_corners=False)
        if hflip:
            images = torch.flip(images, dims=[3])
        with amp_autocast(enabled=use_amp):
            f = backbone.get_features(images).float()
        feats_list.append(F.normalize(f, dim=1).cpu())
        fine_list.append(fine_labels)

    feats = torch.cat(feats_list, 0)
    labels = torch.cat(fine_list, 0)

    if cache_path is not None:
        try:
            torch.save({'feats': feats, 'labels': labels}, cache_path)
        except Exception as e:
            print(f'  [feat_cache] 写失败 {cache_path}: {e}')

    return feats, labels

@torch.no_grad()
def run_ms_knn_eval(backbone, ref_loader, query_loader, device, use_amp,
                     scales=(1.0, 0.85, 1.15), use_hflip=True, k=20,
                     verbose=True, ref_cache=None, cache_dir=None):
    """Compute neighborhood-based expert scores using multi-scale features."""
    backbone.eval()
    specs = [(s, False) for s in scales]
    if use_hflip:
        specs += [(s, True) for s in scales]

    score_list = []
    query_labels = None
    from utils import knn_topk_scores
    for vi, (s, hf) in enumerate(specs):
        if verbose:
            print(f'    [MS-KNN view {vi+1}/{len(specs)}] '
                  f'scale={s} hflip={hf}')

        if ref_cache is not None and (s, hf) in ref_cache:
            tr_f = ref_cache[(s, hf)]
        else:
            tr_f, _ = _extract_feats_for_knn(
                backbone, ref_loader, device, use_amp, s, hf,
                cache_dir=cache_dir, cache_tag='ref')
            if ref_cache is not None:
                ref_cache[(s, hf)] = tr_f

        te_f, te_y = _extract_feats_for_knn(
            backbone, query_loader, device, use_amp, s, hf,
            cache_dir=cache_dir, cache_tag='query')

        tr_f = tr_f.to(device); te_f = te_f.to(device)
        s_knn = knn_topk_scores(te_f, tr_f, k=k)
        score_list.append(s_knn)
        query_labels = te_y.numpy()

    score_final = np.mean(np.stack(score_list, 0), axis=0)
    return score_final, query_labels

@torch.no_grad()
def compute_hier_means(backbone, loader, class_names, class_to_idx,
                       fine_to_coarse_idx, fine_to_local_fine_idx,
                       device, use_amp):
    """Compute hierarchical feature means for prototype initialization."""
    from collections import defaultdict
    backbone.eval()
    g2cid, g2lid = {}, {}
    for key in class_names:
        g = int(class_to_idx[key])
        g2cid[g] = int(fine_to_coarse_idx[key])
        g2lid[g] = int(fine_to_local_fine_idx[key])

    coarse_sum = defaultdict(lambda: torch.zeros(backbone.feat_dim))
    coarse_cnt = defaultdict(int)
    local_sum = defaultdict(lambda: torch.zeros(backbone.feat_dim))
    local_cnt = defaultdict(int)
    flat_sum = defaultdict(lambda: torch.zeros(backbone.feat_dim))
    flat_cnt = defaultdict(int)

    from tqdm import tqdm
    for images, fine_labels, _ in tqdm(loader, desc='  means', leave=False):
        images = images.to(device, non_blocking=True)
        with amp_autocast(enabled=use_amp):
            f = backbone.get_features(images).float()
        f = F.normalize(f, dim=1).cpu()
        for i in range(images.size(0)):
            g = int(fine_labels[i].item())
            if g not in g2cid:
                continue
            cid = g2cid[g]; lid = g2lid[g]
            coarse_sum[cid] += f[i]; coarse_cnt[cid] += 1
            local_sum[(cid, lid)] += f[i]; local_cnt[(cid, lid)] += 1
            flat_sum[g] += f[i]; flat_cnt[g] += 1

    coarse_means = {c: F.normalize(coarse_sum[c] / coarse_cnt[c], dim=0)
                    for c in coarse_sum if coarse_cnt[c] > 0}
    local_means = {k: F.normalize(local_sum[k] / local_cnt[k], dim=0)
                   for k in local_sum if local_cnt[k] > 0}
    flat_means = {g: F.normalize(flat_sum[g] / flat_cnt[g], dim=0)
                  for g in flat_sum if flat_cnt[g] > 0}
    return coarse_means, local_means, flat_means

def _adaptive_eps(feats_np, base_eps):
    from sklearn.metrics import pairwise_distances
    n = feats_np.shape[0]
    if n < 10:
        return base_eps
    sample = feats_np[:min(200, n)]
    dists = pairwise_distances(sample, metric='cosine')
    k = min(5, sample.shape[0] - 1)
    knn_dists = np.sort(dists, axis=1)[:, k]
    med = float(np.median(knn_dists))
    return float(np.clip(med, base_eps * 0.5, base_eps * 2.0))

@torch.no_grad()
def _discover_hier_sats(backbone, loader, new_classes, class_to_idx,
                        fine_to_coarse_idx, fine_to_local_fine_idx,
                        num_coarse, device, use_amp, args):
    """Discover density-supported satellite prototypes for new classes."""
    from sklearn.cluster import DBSCAN
    from collections import defaultdict
    backbone.eval()
    feats_by_class = defaultdict(list)
    for batch in loader:
        if len(batch) < 3:
            continue
        imgs, fine_g, _ = batch
        imgs = imgs.to(device, non_blocking=True)
        with amp_autocast(enabled=use_amp):
            f = backbone.get_features(imgs).float()
        f = F.normalize(f, dim=1).cpu()
        for i in range(imgs.size(0)):
            feats_by_class[int(fine_g[i].item())].append(f[i])

    sat_coarse = {cid: [] for cid in range(num_coarse)}
    sat_lf, sat_ff = {}, {}

    for key in new_classes:
        g = int(class_to_idx[key])
        cid = int(fine_to_coarse_idx[key])
        lid = int(fine_to_local_fine_idx[key])
        feats = feats_by_class.get(g, [])
        n = len(feats)

        if n < 2:
            sat_ff[g] = []
            sat_lf[(cid, lid)] = []
            continue

        feats_np = torch.stack(feats).numpy()
        local_mcs = min(int(args.min_cluster_size), max(2, n // 3))

        eps = _adaptive_eps(feats_np, args.cluster_eps)
        try:
            db = DBSCAN(eps=eps, min_samples=local_mcs,
                        metric='cosine').fit_predict(feats_np)
        except Exception:
            db = np.full(n, -1)

        cluster_sizes = [(int(lbl), int((db == lbl).sum()))
                         for lbl in set(db.tolist()) if lbl != -1]
        cluster_sizes.sort(key=lambda x: -x[1])

        centers = []
        for lbl, sz in cluster_sizes:
            if sz < local_mcs:
                continue
            m = (db == lbl)
            c = feats_np[m].mean(axis=0)
            nrm = np.linalg.norm(c)
            if nrm < 1e-8:
                continue
            centers.append(c / nrm)
            if len(centers) >= args.max_sat:
                break

        if len(centers) == 0:
            star = feats_np.mean(axis=0)
            nrm = np.linalg.norm(star)
            if nrm < 1e-8:
                star = feats_np[0]
                nrm = max(np.linalg.norm(star), 1e-8)
            star = star / nrm
            sims = feats_np @ star
            k_sat = min(2, max(1, n // 3))
            idx_sat = np.argsort(sims)[:k_sat]
            for i in idx_sat:
                v = feats_np[i]
                nv = np.linalg.norm(v)
                if nv > 1e-8:
                    centers.append(v / nv)

        sat_ff[g] = [torch.from_numpy(c).float() for c in centers]
        sat_lf[(cid, lid)] = [torch.from_numpy(c).float() for c in centers]

    for cid in range(num_coarse):
        all_sats = []
        for key in new_classes:
            if int(fine_to_coarse_idx[key]) == cid:
                g = int(class_to_idx[key])
                all_sats.extend(sat_ff.get(g, []))
        sat_coarse[cid] = all_sats

    n_total = sum(len(v) for v in sat_ff.values())
    print(f'  [sat] total={n_total}  '
          f'coarse={sum(len(v) for v in sat_coarse.values())}  '
          f'local={sum(len(v) for v in sat_lf.values())}')
    return sat_coarse, sat_lf, sat_ff
