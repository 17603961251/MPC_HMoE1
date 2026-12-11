from collections import defaultdict

import torch
import torch.nn.functional as F
from tqdm import tqdm

from utils import (amp_autocast,
                   global_proto_infonce_loss_cached,
                   boundary_concentration_loss_cached)
from MPC_HMOE import _discover_hier_sats
from ablation_utils import _to_device_cl

def train_a1_epoch(backbone, heads, loader, opt, device, args, scaler,
                   num_known, task_id, replay_buffer, rng, global_to_coarse):
    """Train the global hierarchical heads for one epoch."""
    backbone.train(); heads.train()
    running = defaultdict(float); n_total = 0

    local_coarse = heads.task_coarse_global[task_id]
    coarse_to_local_map = torch.zeros(heads.num_coarse, dtype=torch.long,
                                      device=device)
    for i, g in enumerate(local_coarse):
        coarse_to_local_map[g] = i
    local_fine = heads.task_fine_global[task_id]
    fine_to_local_map = torch.full((num_known,), 0, dtype=torch.long,
                                   device=device)
    for i, g in enumerate(local_fine):
        if 0 <= g < num_known:
            fine_to_local_map[g] = i

    cl = bool(args.channels_last)

    for images, fine_labels, coarse_labels in tqdm(loader, desc='  A1',
                                                   leave=False):
        images = _to_device_cl(images, device, cl)
        fine_labels = fine_labels.to(device, non_blocking=True)
        coarse_labels = coarse_labels.to(device, non_blocking=True)
        B = images.size(0)
        if B == 0:
            continue
        lc = coarse_to_local_map[coarse_labels]
        lf = fine_to_local_map[fine_labels]

        rep_imgs, rep_lbls = None, None
        if replay_buffer is not None and len(replay_buffer) > 0:
            n_rep = int(round(B * args.replay_ratio))
            if n_rep > 0:
                r_imgs, r_lbls = replay_buffer.sample_batch(n_rep)
                if r_imgs is not None:
                    r_imgs = _to_device_cl(r_imgs, device, cl)
                    r_lbls = r_lbls.to(device, non_blocking=True)
                    if rng.random() < 0.5:
                        r_imgs = torch.flip(r_imgs, dims=[3])
                    rep_imgs, rep_lbls = r_imgs, r_lbls

        opt.zero_grad(set_to_none=True)
        with amp_autocast(enabled=args.amp):
            feats = backbone.get_features(images).float()
            logits_c = heads.forward_coarse_task(feats, task_id).float()
            logits_f = heads.forward_flat_fine_task(feats, task_id).float()
            loss_c = F.cross_entropy(logits_c, lc) * args.coarse_loss_w
            loss_f = F.cross_entropy(logits_f, lf)
            loss_rep = torch.zeros((), device=device)
            if rep_imgs is not None:
                feats_r = backbone.get_features(rep_imgs).float()
                lc_r = heads.all_coarse_logits(feats_r).float()
                lf_r = heads.all_flat_fine_logits(feats_r, num_known).float()
                rep_coarse = global_to_coarse[
                    rep_lbls.clamp(0, num_known - 1)]
                loss_rep = F.cross_entropy(lc_r, rep_coarse) + \
                           F.cross_entropy(lf_r, rep_lbls)
            loss = loss_c + loss_f + loss_rep

        if not torch.isfinite(loss) or not loss.requires_grad:
            continue
        if scaler is not None and args.amp:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if args.grad_clip > 0:
                ps = [p for p in list(backbone.parameters())
                      + list(heads.parameters())
                      if p.requires_grad and p.grad is not None]
                if ps:
                    torch.nn.utils.clip_grad_norm_(ps, args.grad_clip)
            scaler.step(opt); scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                ps = [p for p in list(backbone.parameters())
                      + list(heads.parameters())
                      if p.requires_grad and p.grad is not None]
                if ps:
                    torch.nn.utils.clip_grad_norm_(ps, args.grad_clip)
            opt.step()

        with torch.no_grad():
            if replay_buffer is not None:
                per_sample = F.cross_entropy(logits_f, lf, reduction='none')
                replay_buffer.add_batch(images, fine_labels, per_sample)

        running['c'] += loss_c.item() * B
        running['f'] += loss_f.item() * B
        running['rep'] += loss_rep.item() * B
        running['total'] += loss.item() * B
        n_total += B

    if n_total == 0:
        return {'c': 0.0, 'f': 0.0, 'rep': 0.0, 'total': 0.0}
    return {k: v / n_total for k, v in running.items()}

def train_a2_epoch(backbone, heads, loader, opt, device, args, scaler,
                   num_known, task_id, replay_buffer, rng, global_to_coarse):
    """Train the local hierarchical heads for one epoch."""
    backbone.train(); heads.train()
    running = defaultdict(float); n_total = 0

    local_coarse = heads.task_coarse_global[task_id]
    coarse_to_local_map = torch.zeros(heads.num_coarse, dtype=torch.long,
                                      device=device)
    for i, g in enumerate(local_coarse):
        coarse_to_local_map[g] = i
    local_fine = heads.task_fine_global[task_id]
    fine_to_local_map = torch.full((num_known,), 0, dtype=torch.long,
                                   device=device)
    for i, g in enumerate(local_fine):
        if 0 <= g < num_known:
            fine_to_local_map[g] = i

    cl = bool(args.channels_last)

    for images, fine_labels, coarse_labels in tqdm(loader, desc='  A2',
                                                   leave=False):
        images = _to_device_cl(images, device, cl)
        fine_labels = fine_labels.to(device, non_blocking=True)
        coarse_labels = coarse_labels.to(device, non_blocking=True)
        B = images.size(0)
        if B == 0:
            continue
        lc = coarse_to_local_map[coarse_labels]
        lf = fine_to_local_map[fine_labels]

        rep_imgs, rep_lbls = None, None
        if replay_buffer is not None and len(replay_buffer) > 0:
            n_rep = int(round(B * args.replay_ratio))
            if n_rep > 0:
                r_imgs, r_lbls = replay_buffer.sample_batch(n_rep)
                if r_imgs is not None:
                    r_imgs = _to_device_cl(r_imgs, device, cl)
                    r_lbls = r_lbls.to(device, non_blocking=True)
                    if rng.random() < 0.5:
                        r_imgs = torch.flip(r_imgs, dims=[3])
                    rep_imgs, rep_lbls = r_imgs, r_lbls

        opt.zero_grad(set_to_none=True)
        with amp_autocast(enabled=args.amp):
            feats = backbone.get_features(images).float()
            logits_c = heads.forward_coarse_task(feats, task_id).float()
            logits_f = heads.forward_flat_fine_task(feats, task_id).float()
            loss_c = F.cross_entropy(logits_c, lc) * args.coarse_loss_w
            loss_f = F.cross_entropy(logits_f, lf)

            loss_pf = torch.zeros((), device=device)
            n_pf = 0
            for c_global in range(heads.num_coarse):
                head = heads.fine_heads_list[task_id][c_global]
                if head is None:
                    continue
                m = (coarse_labels == c_global)
                if not m.any():
                    continue
                local_map = heads.task_coarse_to_fine_local[task_id].get(
                    c_global, {})
                if not local_map:
                    continue
                g_fine_c = fine_labels[m]
                lid = torch.tensor(
                    [local_map.get(int(g), -1) for g in g_fine_c],
                    device=device, dtype=torch.long)
                valid = lid >= 0
                if not valid.any():
                    continue
                logits_pf = head(feats[m][valid]).float()
                loss_pf = loss_pf + F.cross_entropy(logits_pf, lid[valid])
                n_pf += 1
            if n_pf > 0:
                loss_pf = loss_pf / n_pf

            loss_rep = torch.zeros((), device=device)
            if rep_imgs is not None:
                feats_r = backbone.get_features(rep_imgs).float()
                lc_r = heads.all_coarse_logits(feats_r).float()
                lf_r = heads.all_flat_fine_logits(feats_r, num_known).float()
                rep_coarse = global_to_coarse[
                    rep_lbls.clamp(0, num_known - 1)]
                loss_rep = F.cross_entropy(lc_r, rep_coarse) + \
                           F.cross_entropy(lf_r, rep_lbls)
            loss = loss_c + loss_f + loss_pf + loss_rep

        if not torch.isfinite(loss) or not loss.requires_grad:
            continue
        if scaler is not None and args.amp:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if args.grad_clip > 0:
                ps = [p for p in list(backbone.parameters())
                      + list(heads.parameters())
                      if p.requires_grad and p.grad is not None]
                if ps:
                    torch.nn.utils.clip_grad_norm_(ps, args.grad_clip)
            scaler.step(opt); scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                ps = [p for p in list(backbone.parameters())
                      + list(heads.parameters())
                      if p.requires_grad and p.grad is not None]
                if ps:
                    torch.nn.utils.clip_grad_norm_(ps, args.grad_clip)
            opt.step()

        running['c'] += loss_c.item() * B
        running['f'] += loss_f.item() * B
        running['pf'] += loss_pf.item() * B
        running['rep'] += loss_rep.item() * B
        running['total'] += loss.item() * B
        n_total += B

    if n_total == 0:
        return {'c': 0.0, 'f': 0.0, 'pf': 0.0, 'rep': 0.0, 'total': 0.0}
    return {k: v / n_total for k, v in running.items()}

def train_b_epoch(backbone, banks, heads, loader, opt, device, args, scaler,
                  seen_idx_set, num_known,
                  global_to_coarse, global_to_local,
                  replay_buffer, rng,
                  epoch=0, refresh_ctx=None):
    """Train the prototype-based refinement stage for one epoch."""
    backbone.train()
    running = defaultdict(float); n_total = 0

    sums = {
        'coarse': (
            torch.zeros(banks.num_coarse, banks.feat_dim,
                        device=device, dtype=torch.float64),
            torch.zeros(banks.num_coarse,
                        device=device, dtype=torch.float64)),
        'flat_fine': (
            torch.zeros(banks.num_fine_flat, banks.feat_dim,
                        device=device, dtype=torch.float64),
            torch.zeros(banks.num_fine_flat,
                        device=device, dtype=torch.float64)),

        'local_fine': {
            c: (torch.zeros(banks.fine_counts[c], banks.feat_dim,
                            device=device, dtype=torch.float64),
                torch.zeros(banks.fine_counts[c],
                            device=device, dtype=torch.float64))
            for c in range(banks.num_coarse)
        },

    }

    seen_idx_list = sorted(list(seen_idx_set))
    seen_idx_t = torch.tensor(seen_idx_list, dtype=torch.long, device=device)
    seen_coarse_t = global_to_coarse[seen_idx_t.clamp(0, num_known - 1)]
    seen_coarse_set = set(seen_coarse_t.cpu().tolist())
    seen_flat_set = set(seen_idx_list)

    nce_normalize = bool(args.proto_infonce_normalize_scale)
    cl = bool(args.channels_last)

    for images, fine_labels, coarse_labels in tqdm(loader, desc='  B',
                                                   leave=False):
        images = _to_device_cl(images, device, cl)
        fine_labels = fine_labels.to(device, non_blocking=True)
        coarse_labels = coarse_labels.to(device, non_blocking=True)
        B = images.size(0)
        if B == 0:
            continue

        rep_imgs, rep_lbls = None, None
        if replay_buffer is not None and len(replay_buffer) > 0:
            n_rep = int(round(B * args.replay_ratio))
            if n_rep > 0:
                r_imgs, r_lbls = replay_buffer.sample_batch(n_rep)
                if r_imgs is not None:
                    r_imgs = _to_device_cl(r_imgs, device, cl)
                    r_lbls = r_lbls.to(device, non_blocking=True)
                    if rng.random() < 0.5:
                        r_imgs = torch.flip(r_imgs, dims=[3])
                    rep_imgs, rep_lbls = r_imgs, r_lbls

        opt.zero_grad(set_to_none=True)
        with amp_autocast(enabled=args.amp):
            feats = F.normalize(backbone.get_features(images).float(), dim=1)
            if rep_imgs is not None:
                feats_r = F.normalize(
                    backbone.get_features(rep_imgs).float(), dim=1)
                feats_all = torch.cat([feats, feats_r], dim=0)
                fine_all = torch.cat([fine_labels, rep_lbls], dim=0)
                coarse_r = global_to_coarse[
                    rep_lbls.clamp(0, num_known - 1)]
                coarse_all = torch.cat([coarse_labels, coarse_r], dim=0)
            else:
                feats_all = feats
                fine_all = fine_labels
                coarse_all = coarse_labels

            protos_c, cls_c = banks.coarse_bank.get_all_prototypes()
            if protos_c.size(0) > 0:
                loss_nce_c = global_proto_infonce_loss_cached(
                    feats_all, coarse_all, protos_c, cls_c,
                    tau=args.tau, normalize_scale=nce_normalize)
                loss_bd_c, _, _, _ = \
                    boundary_concentration_loss_cached(
                        feats_all, coarse_all, protos_c, cls_c,
                        tau=args.tau, margin=args.boundary_margin)
            else:
                loss_nce_c = torch.zeros((), device=device)
                loss_bd_c = torch.zeros((), device=device)

            protos_ff, cls_ff = banks.flat_fine_bank.get_all_prototypes()
            if protos_ff.size(0) > 0:
                loss_nce_ff = global_proto_infonce_loss_cached(
                    feats_all, fine_all, protos_ff, cls_ff,
                    tau=args.tau, normalize_scale=nce_normalize)
                loss_bd_ff, _, _, _ = \
                    boundary_concentration_loss_cached(
                        feats_all, fine_all, protos_ff, cls_ff,
                        tau=args.tau, margin=args.boundary_margin)
            else:
                loss_nce_ff = torch.zeros((), device=device)
                loss_bd_ff = torch.zeros((), device=device)

            loss = (loss_nce_c + loss_nce_ff
                    + args.lambda_boundary * (loss_bd_c + loss_bd_ff))

        if not torch.isfinite(loss) or not loss.requires_grad:
            continue
        if scaler is not None and args.amp:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if args.grad_clip > 0:
                ps = [p for p in backbone.parameters()
                      if p.requires_grad and p.grad is not None]
                if ps:
                    torch.nn.utils.clip_grad_norm_(ps, args.grad_clip)
                hp = [p for p in heads.parameters()
                      if p.requires_grad and p.grad is not None]
                if hp:
                    torch.nn.utils.clip_grad_norm_(hp, args.grad_clip)
            scaler.step(opt); scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                ps = [p for p in backbone.parameters()
                      if p.requires_grad and p.grad is not None]
                if ps:
                    torch.nn.utils.clip_grad_norm_(ps, args.grad_clip)
                hp = [p for p in heads.parameters()
                      if p.requires_grad and p.grad is not None]
                if hp:
                    torch.nn.utils.clip_grad_norm_(hp, args.grad_clip)
            opt.step()

        with torch.no_grad():
            ones_all = torch.ones(feats_all.size(0),
                                  device=device, dtype=torch.float64)
            sums['coarse'][0].index_add_(0, coarse_all,
                                         feats_all.detach().double())
            sums['coarse'][1].index_add_(0, coarse_all, ones_all)
            sums['flat_fine'][0].index_add_(0, fine_all,
                                            feats_all.detach().double())
            sums['flat_fine'][1].index_add_(0, fine_all, ones_all)

            local_idx_all = global_to_local[fine_all.clamp(0, num_known - 1)]
            for cid in range(banks.num_coarse):
                m = (coarse_all == cid)
                if not m.any():
                    continue
                lf = local_idx_all[m]
                valid = (lf >= 0) & (lf < banks.fine_counts[cid])
                if not valid.any():
                    continue
                lf_v = lf[valid]
                sums['local_fine'][cid][0].index_add_(
                    0, lf_v, feats_all[m][valid].detach().double())
                sums['local_fine'][cid][1].index_add_(
                    0, lf_v, torch.ones(lf_v.size(0),
                                        device=device, dtype=torch.float64))

        running['nce_c'] += loss_nce_c.item() * B
        running['nce_ff'] += loss_nce_ff.item() * B
        running['total'] += loss.item() * B
        n_total += B

    sat_refresh_count = 0

    if (refresh_ctx is not None
            and args.sat_refresh_every > 0
            and epoch > 0
            and epoch % args.sat_refresh_every == 0):
        try:
            was_training = backbone.training
            backbone.eval()
            sat_c, sat_lf, sat_ff = _discover_hier_sats(
                backbone,
                refresh_ctx['analyze_loader'],
                refresh_ctx['new_classes'],
                refresh_ctx['class_to_idx'],
                refresh_ctx['fine_to_coarse_idx'],
                refresh_ctx['fine_to_local_fine_idx'],
                refresh_ctx['num_coarse'],
                device, args.amp, args)
            merge_kwargs = dict(
                sat_coarse=sat_c,
                sat_local_fine=sat_lf,
                sat_flat_fine=sat_ff,
                sat_decay=args.sat_decay)
            banks.merge_discovered_satellites(**merge_kwargs)
            sat_refresh_count = sum(len(v) for v in sat_ff.values())
            if was_training:
                backbone.train()
        except Exception as e:
            print(f'  [sat-refresh] 失败: {e}')

    n_star_c = n_star_ff = 0
    n_star_local = 0
    with torch.no_grad():
        n_star_c = banks.coarse_bank.ema_update_stars(
            sums['coarse'][0].float(), sums['coarse'][1].float(),
            seen_coarse_set,
            momentum=args.star_ema_momentum, min_count=args.star_min_count)
        n_star_ff = banks.flat_fine_bank.ema_update_stars(
            sums['flat_fine'][0].float(), sums['flat_fine'][1].float(),
            seen_flat_set,
            momentum=args.star_ema_momentum, min_count=args.star_min_count)

        for cid in range(banks.num_coarse):
            seen_local_c = set()
            for g in seen_idx_list:
                if int(global_to_coarse[g].item()) == cid:
                    lid = int(global_to_local[g].item())
                    if 0 <= lid < banks.fine_counts[cid]:
                        seen_local_c.add(lid)
            if not seen_local_c:
                continue
            n_star_local += banks.fine_banks[cid].ema_update_stars(
                sums['local_fine'][cid][0].float(),
                sums['local_fine'][cid][1].float(),
                seen_local_c,
                momentum=args.star_ema_momentum,
                min_count=args.star_min_count)

        banks.normalize_all()

    if n_total == 0:
        ret = {k: 0.0 for k in ('nce_c', 'nce_ff', 'total')}
        ret.update({'n_star_c': 0, 'n_star_ff': 0,
                    'n_star_local': 0,
                    'sat_refresh': sat_refresh_count})
        return ret
    ret = {k: v / n_total for k, v in running.items()}
    ret['n_star_c'] = n_star_c
    ret['n_star_ff'] = n_star_ff
    ret['n_star_local'] = n_star_local
    ret['sat_refresh'] = sat_refresh_count
    return ret
