import os, sys, json, argparse, warnings, contextlib, glob, csv, shutil, re
from collections import defaultdict
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, roc_auc_score
from data import scan_hier_classes
from utils import _auroc_safe, _aupr_in_safe, _au_oscr, compute_fpr_at_tpr
from ablation_utils import (build_pseudo_ood, eval_expert_on_pseudo,
    build_base_weights_softmax_class, build_base_weights_uniform, _rank_norm,
    compute_kcuf_signals, GROUP_DISTANCE, GROUP_PROTOTYPE, GROUP_CONSISTENCY, ALL_8,
    _softmax_np, learn_tearing_and_weights)

matplotlib.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42,
    'ps.fonttype': 42, 'axes.linewidth': 0.8, 'grid.linewidth': 0.5,
    'lines.linewidth': 1.0,
})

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

PLOT_COLORS = {'blue':'#4C72B0','orange':'#DD8452','red':'#C44E52',
               'green':'#55A868','gray':'#8C8C8C','black':'#000000',
               'purple':'#8172B2','cyan':'#64B5CD','olive':'#8C9440'}

PLOT_PALETTE = plt.get_cmap('tab20')

PAPER_EXPERT_NAMES = {
    'consistency_cosine': 'Consist-IP Expert',
    'cep_coarse': 'CEP-Co Expert',
    'cep_fine': 'CEP-Fi Expert',
    'pep_coarse': 'PEP-Co Expert',
    'pep_fine': 'PEP-Fi Expert',
    'consistency_js': 'Consist-JS Expert',
    'ms_knn': 'MS-KNN Expert',
    'knn_k1': 'KNN-K1 Expert',
}

PAPER_EXPERT_ORDER = tuple(PAPER_EXPERT_NAMES)

def _expert_cache_keys():

    cep_path, pep_path = ('A', 'B') if _PAPER_EXPERT_AB_ORDER == 'cep_pep' else ('B', 'A')
    return {
        'consistency_cosine': 'consist_cos',
        'cep_coarse': f'{cep_path}_coarse', 'cep_fine': f'{cep_path}_fine',
        'pep_coarse': f'{pep_path}_coarse', 'pep_fine': f'{pep_path}_fine',
        'consistency_js': 'consist_js', 'ms_knn': 'MS_KNN', 'knn_k1': 'KNN_k1',
    }

def _paper_expert_routes():
    mapping = _expert_cache_keys()
    return [mapping[expert_id] for expert_id in PAPER_EXPERT_ORDER]

_PAPER_WRITTEN = set()

_PAPER_EXPERT_AB_ORDER = "cep_pep"

def _plot_save(fig, path):
    root, ext = os.path.splitext(path)
    if ext.lower() not in ('.pdf','.png'): root=path
    os.makedirs(os.path.dirname(root) or '.', exist_ok=True)

    if not getattr(fig,'_paper_layout_done',False): fig.tight_layout()
    fig.savefig(root+'.pdf', bbox_inches='tight', pad_inches=.06)
    fig.savefig(root+'.png', dpi=300, bbox_inches='tight', pad_inches=.06)
    plt.close(fig)
    _PAPER_WRITTEN.add(os.path.abspath(root))
    print(f'  [fig] {root}.pdf / {root}.png')

def _plot_load_task_data(root):
    out=[]
    pdir=os.path.join(root,'plot_data')
    if not os.path.isdir(pdir): return out
    for p in sorted(glob.glob(os.path.join(pdir,'task*_plot_data.npz'))):
        with np.load(p,allow_pickle=False) as z:
            d={k:z[k] for k in z.files}
        tid=int(os.path.basename(p).split('task')[1].split('_')[0])
        d['task_id']=tid
        meta_p=os.path.join(pdir,f'task{tid}_plot_meta.json')
        if os.path.isfile(meta_p):
            with open(meta_p,encoding='utf-8') as f: d['_meta']=json.load(f)
        out.append(d)
    return sorted(out,key=lambda x:x['task_id'])

def _plot_split_counts(data_path, split):
    (coarse_names,fine_names,fine_to_coarse,coarse_to_fines,class_counts,*_rest)=scan_hier_classes(data_path,split)
    fine={str(k):int(class_counts.get(k,0)) for k in fine_names}
    coarse={str(c):sum(int(class_counts.get(f,0)) for f in coarse_to_fines[c]) for c in coarse_names}
    return coarse,fine

def fig_dataset_longtail_multi(data_paths,dataset_names,out_path,offline_counts=None):
    from matplotlib.lines import Line2D
    paths=list(data_paths or []); names=list(dataset_names or [])
    if not paths: raise ValueError('No dataset roots supplied')
    fig,axes=plt.subplots(len(paths),2,figsize=(12,max(3.2*len(paths),3.8)),squeeze=False)
    styles={'train':('#4C72B0','o','Training'),'val':('#DD8452','s','Validation'),'test':('#55A868','^','Test')}; rows=[]
    for i,path in enumerate(paths):
        name=_paper_dataset_name(names[i] if i<len(names) else path)
        counts=(offline_counts or {}).get(os.path.abspath(path))
        if counts is None:
            counts={s:_plot_split_counts(path,s) for s in styles if os.path.isdir(os.path.join(path,s))}
        if len(counts)!=3: raise FileNotFoundError(f'{name}: train/val/test required: {path}')
        for j,(ax,level) in enumerate(zip(axes[i],('Coarse','Fine'))):
            keys=set().union(*(set(v[j]) for v in counts.values()))
            order=sorted(keys,key=lambda k:(-counts['train'][j].get(k,0),k))
            if not order: raise ValueError(f'{name}: no {level} classes')
            tr=np.array([counts['train'][j].get(k,0) for k in order]); positive=tr[tr>0]
            ratio=float(positive.max()/positive.min()) if len(positive) else np.nan
            for split,(col,mk,label) in styles.items():
                y=np.asarray([counts[split][j].get(k,0) for k in order]); x=np.arange(1,len(order)+1); mask=y>0
                ax.scatter(x[mask],y[mask],color=col,marker=mk,s=12 if len(order)<100 else 8,alpha=.72,linewidths=0)
                for rank,(cl,n) in enumerate(zip(order,y),1): rows.append(dict(dataset=name,level=level,split=split,class_rank=rank,class_name=cl,count=int(n),train_if=ratio,train_empty_classes=int((tr==0).sum())))
            ax.set(title=f'{name} | {level}-level',xlabel='Class Rank (Training Frequency)',ylabel='Samples per Class',yscale='log'); ax.grid(alpha=.15)
            ax.text(.98,.96,f'Train IF = {ratio:.1f}\nZero train counts = {(tr==0).sum()}',transform=ax.transAxes,ha='right',va='top',fontsize=7)
    _shared_legend(fig,[Line2D([],[],marker=m,color=c,ls='none') for c,m,l in styles.values()],[l for c,m,l in styles.values()])
    _plot_save(fig,out_path); _plot_table(out_path+'.csv',rows)

def fig_rmatrix_compare_multi_seed(baseline_dirs,full_dirs,task_id,out_dir,matrix_cache=None):
    import re
    def keyed(paths):
        out={}
        for p in paths:
            m=re.search(r'seed[_-]?(\d+)',os.path.basename(os.path.normpath(p)),re.I)
            if not m: raise ValueError('Cannot determine seed ID: '+p)
            k=int(m.group(1))
            if k in out: raise ValueError('Duplicate seed path: '+p)
            out[k]=p
        return out
    bm=keyed(baseline_dirs); fm=keyed(full_dirs)
    for tag in ('fine','coarse'):
        name=f'fig_rmatrix_{tag}_compare'; mats=[]; rows=[]
        for seed in sorted(set(bm)&set(fm)):
            ps=[os.path.join(x[seed],f'R_matrix_{tag}_task{task_id}.npy') for x in (bm,fm)]
            if not all(os.path.isfile(p) for p in ps): _plot_note(name,f'Seed {seed}: matrix missing'); continue
            rb,rf=[np.asarray(matrix_cache[p][0] if matrix_cache is not None else np.load(p),float) for p in ps]
            if rb.shape!=rf.shape or rb.ndim!=2: raise ValueError('R shape mismatch')
            future=np.arange(rb.shape[1])[None,:]>np.arange(rb.shape[0])[:,None]
            past=np.arange(rb.shape[1])[None,:]<np.arange(rb.shape[0])[:,None]
            has_upper=any(np.any(np.isfinite(v[future]) & (v[future]!=0)) for v in (rb,rf))
            has_lower=any(np.any(np.isfinite(v[past]) & (v[past]!=0)) for v in (rb,rf))
            if has_upper and not has_lower:
                rb,rf=rb.T,rf.T; future=np.arange(rb.shape[1])[None,:]>np.arange(rb.shape[0])[:,None]; has_upper=False
            if not has_upper:
                rb=np.where(future,np.nan,rb); rf=np.where(future,np.nan,rf)
            else:
                _plot_note(name,f'Seed {seed}: both triangles populated; preserve native values, verify matrix orientation.')
            delta=rf-rb
            src=[]
            for p in ps:
                jp=os.path.splitext(p)[0]+'.json'
                src.append(matrix_cache[p][1] if matrix_cache is not None else (json.load(open(jp)).get('src','unrecorded') if os.path.isfile(jp) else 'unrecorded'))
            if src[0]!=src[1]: _plot_note(name,f'Seed {seed}: classification paths differ: {src}')
            mats.append((seed,rb,rf,delta,src))
            for i,j in np.ndindex(rb.shape):
                rows.append(dict(seed=seed,training_task=i,evaluation_task=j,baseline=rb[i,j],full=rf[i,j],difference=delta[i,j],baseline_path=src[0],full_path=src[1]))
        if not mats:
            _plot_note(name,'No paired matrices'); continue
        if set(bm)!=set(fm): _plot_note(name,'Unmatched seeds excluded: '+str(sorted(set(bm)^set(fm))))
        fig,axes=plt.subplots(len(mats),3,figsize=(10.8,max(3.0*len(mats),3.5)),squeeze=False,layout='constrained')
        cap=max(.01,max((float(np.nanmax(np.abs(d))) if np.isfinite(d).any() else 0) for _,_,_,d,_ in mats))
        cm=plt.get_cmap('viridis').copy(); cm.set_bad('#eaeaea')
        dm=plt.get_cmap('RdBu_r').copy(); dm.set_bad('#eaeaea')
        col_titles=[_panel_title('a','Baseline'),_panel_title('b','MPC-HMoE'),_panel_title('c','Difference')]
        for i,(seed,rb,rf,delta,src) in enumerate(mats):
            for j,(ax,R,title) in enumerate(zip(axes[i],[rb,rf,delta],col_titles)):
                im=ax.imshow(np.ma.masked_invalid(R),cmap=dm if j==2 else cm,
                             vmin=-cap if j==2 else 0,vmax=cap if j==2 else 1,aspect='equal')
                if i==0: ax.set_title(title)
                if i==len(mats)-1: ax.set_xlabel('Evaluation Task')
                else: ax.set_xlabel('')
                ax.set_ylabel(f'Seed {seed}\nTraining Task' if j==0 else '')
                ax.set_xticks(range(R.shape[1]),[f'T{k}' for k in range(R.shape[1])])
                ax.set_yticks(range(R.shape[0]),[f'T{k}' for k in range(R.shape[0])] if j==0 else ['']*R.shape[0])
                if j==1: acc_im=im
                if j==2: diff_im=im
        fig.colorbar(acc_im,ax=axes[:,:2].ravel().tolist(),shrink=.76,label='Task Accuracy')
        fig.colorbar(diff_im,ax=axes[:,2].tolist(),shrink=.76,label='Accuracy Difference (MPC-HMoE − Baseline)')
        fig._paper_layout_done=True
        path=os.path.join(out_dir,name)
        _plot_save(fig,path); _plot_table(path+'.csv',rows)

def _collect_dbscan_occupancy_data(exp_dir, max_tasks=6, offline_dir=None, occupancy_only=False):
    event_file=os.path.join(offline_dir or exp_dir,'dbscan_events.csv')
    if not os.path.isfile(event_file):
        event_file=os.path.join(exp_dir,'dbscan_events.csv')
    if not occupancy_only and os.path.isfile(event_file):
        with open(event_file,newline='') as f:
            events=list(csv.DictReader(f))
        if not events or any(r.get('outcome') not in ('success','fallback') for r in events):
            raise ValueError('Invalid DBSCAN event log schema')
        ts=sorted({int(r['task']) for r in events})
        counts={t:[sum(int(r['task'])==t and r['outcome']==k for r in events)
                   for k in ('success','fallback')] for t in ts}
        rows=[dict(task=t,success=v[0],fallback=v[1]) for t,v in counts.items()]
        return dict(kind='events',counts=counts,tasks=ts,rows=rows)

    per={}; rows=[]
    for t in range(max_tasks):
        cached=os.path.join(offline_dir or exp_dir,f'task{t}_bank_counts.npz')
        sat=seen=None
        if os.path.isfile(cached):
            with np.load(cached,allow_pickle=False) as z:
                sat=z['sat']; seen=z['seen']
        else:
            ckpt_path=os.path.join(exp_dir,f'task_{t}.pth')
            if not os.path.isfile(ckpt_path):
                continue
            try:
                ck=torch.load(ckpt_path,map_location='cpu',weights_only=False)
            except TypeError:
                ck=torch.load(ckpt_path,map_location='cpu')
            banks=ck.get('banks',{})
            sat=banks.get('flat_fine_bank.sat_counts')
            seen=banks.get('flat_fine_bank.is_seen')
        if sat is None or seen is None:
            continue
        sat=np.asarray(sat).ravel()
        seen=np.asarray(seen).ravel().astype(bool)
        if len(sat)!=len(seen):
            raise ValueError('Satellite counts/seen mismatch')
        cnt=sat[seen].astype(int)
        if len(cnt):
            per[t]=cnt
        for c in np.flatnonzero(seen):
            rows.append(dict(task=t,class_id=int(c),sub_prototypes=int(sat[c])))
    if not per:
        raise ValueError('No real DBSCAN events or checkpoint counts')
    return dict(kind='occupancy',per=per,tasks=sorted(per),rows=rows)

def fig_feature_prototype_coverage_with_occupancy(
        exp_dir, task_id, out_dir, seed=42, final_data=None,
        model_dir=None, max_tasks=6, offline_dir=None, stage_data=None, occupancy_data=None):
    name = 'fig_feature_tsne_three_stages'
    p = os.path.join(exp_dir, f'stage_features_task{task_id}.npz')
    d = stage_data if stage_data is not None else {}
    if stage_data is None and os.path.isfile(p):
        with np.load(p, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}

    required = ('stage3_feats', 'stage3_labels', 'stage3_protos', 'stage3_proto_cls')
    if (not all(k in d for k in required) or not len(d.get('stage3_protos', []))) and final_data is not None:
        f = final_data
        m = np.asarray(f['fine_is_known'], bool)
        d = dict(
            stage3_feats=np.asarray(f['feats_np'])[m],
            stage3_labels=np.asarray(f['labels_fine'])[m],
            stage3_protos=f['fine_protos'],
            stage3_proto_cls=f['fine_proto_cls'],
            stage3_proto_type=f.get('fine_proto_type'))
        _plot_note(name, 'Final test features used for post-hoc prototype coverage because the final validation snapshot is unavailable.')

    if not all(k in d for k in required):
        raise ValueError('Final feature/prototype arrays are unavailable')

    F, L, P, C = (d[k] for k in required)
    F = np.asarray(F)
    P = np.asarray(P)
    C = np.asarray(C).ravel()
    L = np.asarray(L).ravel()
    if P.ndim != 2 or not len(P) or len(P) != len(C) or F.ndim != 2 or F.shape[1] != P.shape[1]:
        raise ValueError('Final labelled prototype bank unavailable')

    kinds = d.get('stage3_proto_type')
    typed = (kinds is not None and len(kinds) == len(P)
             and set(np.unique(kinds)) <= {'anchor', 'sub'}
             and np.any(kinds == 'anchor'))
    classes = [int(c) for c in sorted(set(L[L >= 0]) & set(C)) if (L == c).sum() >= 3]
    if not classes:
        raise ValueError('No shared sample/prototype classes')
    classes = sorted(classes, key=lambda c: (-(C == c).sum(), c))[:5]
    ix = _balanced_indices(L, classes, seed, 100)
    pm = np.isin(C, classes)
    X, y = F[ix], L[ix]
    pp, cc = P[pm], C[pm]
    typ = np.asarray(kinds)[pm] if typed else np.full(len(pp), 'untyped')
    Z = _paper_tsne(np.vstack([X, pp]), seed)
    zz, zp = Z[:len(X)], Z[len(X):]

    from matplotlib.ticker import PercentFormatter, MaxNLocator

    class_palette = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#B58A00']
    class_colors = dict(zip(classes, class_palette))

    fig = plt.figure(figsize=(7.2, 5.65))
    gs = fig.add_gridspec(
        2, 3, width_ratios=[1.0, 1.0, .88], height_ratios=[1.12, .92],
        left=.075, right=.985, bottom=.19, top=.865, wspace=.34, hspace=.48)
    axes_top = [fig.add_subplot(gs[0, j]) for j in range(3)]
    panels = [
        (_panel_title('a', 'Features and Primary Prototypes' if typed else 'Feature Embedding'),
         typ == 'anchor' if typed else np.zeros(len(pp), dtype=bool)),
        (_panel_title('b', 'Features and Prototypes'), np.ones(len(pp), dtype=bool)),
    ]

    span = np.maximum(np.ptp(Z, axis=0), 1e-8)
    center = (Z.min(axis=0) + Z.max(axis=0)) / 2
    radius = max(span) * .57
    for ax, (title, show) in zip(axes_top[:2], panels):
        for c in classes:
            col = class_colors[c]
            ax.scatter(*zz[y == c].T, color=col, s=12, alpha=.66,
                       linewidths=0, rasterized=True)
            for kind, marker in [('anchor', '*'), ('sub', 'D'), ('untyped', '^')]:
                mask = (cc == c) & show & (typ == kind)
                if mask.any():
                    ax.scatter(*zp[mask].T, marker=marker, c=[col],
                               s=88 if kind == 'anchor' else 46,
                               edgecolors='#202020', linewidths=.65, zorder=4)
        ax.set_title(title, pad=6, fontsize=8.2, fontweight='semibold')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_aspect('equal', adjustable='box')
        for spine in ax.spines.values():
            spine.set_color('#B9C2CA')
            spine.set_linewidth(.65)

    handles = [
        Line2D([], [], ls='none', marker='o', markersize=4.5,
               color=class_colors[c], label=f'Class {c}')
        for c in classes
    ]
    if typed:
        handles.append(Line2D([], [], ls='none', marker='*', markersize=8.5,
                              markerfacecolor='white', markeredgecolor='#202020',
                              label='Primary Prototype'))
        if np.any(typ == 'sub'):
            handles.append(Line2D([], [], ls='none', marker='D', markersize=5.5,
                                  markerfacecolor='white', markeredgecolor='#202020',
                                  label='Sub-prototype'))
    else:
        handles.append(Line2D([], [], ls='none', marker='^', markersize=6.5,
                              markerfacecolor='white', markeredgecolor='#202020',
                              label='Prototype'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .985),
               ncol=4, frameon=False, fontsize=7.0,
               columnspacing=1.15, handletextpad=.45)

    def norm(a):
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)

    coverage_rows = []
    for c in classes:
        f = norm(X[y == c])
        pcls = norm(pp[cc == c])
        ds = 1 - np.max(f @ pcls.T, axis=1)
        aa = pp[(cc == c) & (typ == 'anchor')]
        da = 1 - np.max(f @ norm(aa).T, axis=1) if len(aa) else np.full(len(f), np.nan)
        for av, bv in zip(da, ds):
            coverage_rows.append(dict(
                class_id=c, anchor_distance=av, all_prototype_distance=bv))

    ax = axes_top[2]
    v = np.array([r['all_prototype_distance'] for r in coverage_rows])
    a = np.array([r['anchor_distance'] for r in coverage_rows])
    if typed and np.isfinite(a).any():
        ok = np.isfinite(a)
        series = [a[ok], v[ok]]
        labels = ['Primary only', 'All prototypes']
        colors = ['#A8B8C5', '#0072B2']
    else:
        series = [v]
        labels = ['All prototypes']
        colors = ['#0072B2']
        _plot_note(name, 'Prototype types are absent; only overall prototype coverage is shown.')

    bp = ax.boxplot(
        series, patch_artist=True, widths=.42, showfliers=True,
        medianprops=dict(color='#172C3D', linewidth=1.25),
        whiskerprops=dict(color='#566674', linewidth=.75),
        capprops=dict(color='#566674', linewidth=.75),
        boxprops=dict(edgecolor='#566674', linewidth=.75),
        flierprops=dict(marker='o', markersize=2.4, markeredgecolor='#657786',
                        markerfacecolor='none', alpha=.55))
    ax.set_xticks(range(1, len(labels) + 1), labels)
    for patch, col in zip(bp['boxes'], colors):
        patch.set(facecolor=col, alpha=.65, edgecolor='#566674')
    ax.set_title(_panel_title('c', 'Prototype Coverage'), pad=6,
                 fontsize=8.2, fontweight='semibold')
    ax.set_ylabel('Nearest Same-Class Cosine Distance', fontsize=7.2, labelpad=3)
    ax.tick_params(axis='both', labelsize=6.8, length=2.5, pad=2)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.20, linewidth=.45)
    ax.spines[['top', 'right']].set_visible(False)

    ax_occ = fig.add_subplot(gs[1, :2])
    ax_final = fig.add_subplot(gs[1, 2])
    occupancy_rows = []
    try:
        occ = occupancy_data if occupancy_data is not None else _collect_dbscan_occupancy_data(model_dir or exp_dir, max_tasks, offline_dir)
        occupancy_rows = occ['rows']
        final_task = max_tasks - 1
        ts = [t for t in occ['tasks'] if 0 <= t < max_tasks]
        if not ts:
            raise ValueError('No occupancy tasks in requested range')

        if occ['kind'] == 'events':
            counts = occ['counts']
            categories = ['Success', 'Fallback']
            colors = {'Success': '#0072B2', 'Fallback': '#D55E00'}
            fractions = {k: np.array([counts[t][i] for t in ts], float)
                         for i, k in enumerate(categories)}
            final_counts = dict(zip(categories, counts[final_task])) if final_task in counts else None
            ax_occ.set_ylabel('Observed Events', fontsize=7.2)
            ax_occ.set_title(_panel_title('d', 'DBSCAN Outcomes'),
                             fontsize=8.2, fontweight='semibold', pad=6)
            ax_final.set_title(_panel_title('e', f'T{final_task} Outcomes'),
                               fontsize=8.2, fontweight='semibold', pad=6)
            ax_occ.yaxis.set_major_locator(MaxNLocator(integer=True))
        else:
            per = occ['per']
            categories = sorted({int(n) for t in ts for n in np.unique(per[t])})
            base = {0: '#B9C2CA', 1: '#0072B2', 2: '#E69F00',
                    3: '#D55E00', 4: '#CC79A7', 5: '#937860', 6: '#009E73'}
            cmap = plt.get_cmap('tab20')
            colors = {k: base.get(k, cmap(k % 20)) for k in categories}
            fractions = {k: np.array([np.mean(per[t] == k) for t in ts], float)
                         for k in categories}
            final_counts = ({k: int(np.sum(per[final_task] == k)) for k in categories}
                            if final_task in per else None)
            ax_occ.set_ylabel('Fraction of Seen Classes', fontsize=7.2)
            ax_occ.set_ylim(0, 1.04)
            ax_occ.set_yticks(np.linspace(0, 1, 5))
            ax_occ.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax_occ.set_title(_panel_title('d', 'Sub-prototype Occupancy'),
                             fontsize=8.2, fontweight='semibold', pad=6)
            ax_final.set_title(_panel_title('e', f'T{final_task} Occupancy Distribution'),
                               fontsize=8.2, fontweight='semibold', pad=6)

        bottom = np.zeros(len(ts))
        for k in categories:
            values = fractions[k]
            ax_occ.bar(ts, values, bottom=bottom, width=.66, color=colors[k],
                       edgecolor='white', linewidth=.4, label=str(k))
            bottom += values

        ax_occ.set(
            xticks=range(max_tasks),
            xticklabels=[f'T{i}' for i in range(max_tasks)],
            xlim=(-.55, max_tasks - .45),
            xlabel='Incremental Task')
        ax_occ.tick_params(axis='both', labelsize=6.8, length=2.5, pad=2)
        ax_occ.set_xlabel('Incremental Task', fontsize=7.2, labelpad=3)
        ax_occ.set_axisbelow(True)
        ax_occ.grid(axis='y', alpha=.18, linewidth=.45)
        ax_occ.spines[['top', 'right']].set_visible(False)
        ax_occ.legend(
            title='Sub-prototypes per Class' if occ['kind'] == 'occupancy' else None,
            loc='upper center', bbox_to_anchor=(.5, -.24), frameon=False,
            ncol=min(4, len(categories)), fontsize=6.4, title_fontsize=6.5,
            columnspacing=.9, handlelength=1.0, handletextpad=.35)

        if final_counts is not None and sum(final_counts.values()) > 0:
            active = [k for k in categories if final_counts[k] > 0]
            shares = np.array([final_counts[k] for k in active], float) / sum(final_counts.values())
            ypos = np.arange(len(active))
            ax_final.barh(ypos, shares, color=[colors[k] for k in active], height=.58)
            ax_final.set_yticks(ypos, [str(k) for k in active])
            ax_final.invert_yaxis()
            for yy, share in zip(ypos, shares):
                ax_final.text(min(share + .025, 1.08), yy, f'{share:.1%}',
                              va='center', fontsize=6.7)
            ax_final.set_xlim(0, 1.20)
            ax_final.set_xticks([0, .25, .5, .75, 1.0])
            ax_final.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax_final.set_xlabel(
                'Fraction of Seen Classes' if occ['kind'] == 'occupancy'
                else 'Fraction of Events', fontsize=6.8, labelpad=3)
            ax_final.tick_params(axis='both', labelsize=6.5, length=2, pad=2)
            ax_final.set_axisbelow(True)
            ax_final.grid(axis='x', alpha=.18, linewidth=.45)
            ax_final.spines[['top', 'right', 'left']].set_visible(False)
            ax_final.tick_params(axis='y', length=0)
        else:
            raise ValueError('Final-task occupancy unavailable')
    except Exception as exc:
        plt.close(fig)
        raise RuntimeError('Figure 2 occupancy panels cannot be completed: '+str(exc)) from exc

    fig._paper_layout_done = True
    path = os.path.join(out_dir, name)
    _plot_save(fig, path)
    _plot_table(path + '_coverage.csv', coverage_rows)
    _plot_table(path + '_occupancy.csv', occupancy_rows)

def _display_expert(expert_score_key):
    key_to_id = {cache_key: expert_id for expert_id, cache_key in _expert_cache_keys().items()}
    expert_id = key_to_id.get(expert_score_key, expert_score_key)
    return PAPER_EXPERT_NAMES.get(expert_id, str(expert_score_key))

def fig_expert_standalone_vs_full(all_data,out_path):
    name='fig_expert_standalone_vs_full'
    routes=_paper_expert_routes()
    tasks=list(range(6)); mp={int(d['task_id']):d for d in all_data}
    if len(all_data)!=6 or set(mp)!=set(tasks):
        raise ValueError('Standalone experts vs Full requires exactly T0-T5 Full caches')
    metrics=[('coarse_auroc','Coarse AUROC'),('fine_auroc','Fine AUROC'),
             ('kcuf_auroc','Within-known coarse AUROC'),('coarse_oscr','Coarse OSCR AP'),
             ('fine_oscr','Fine OSCR AP')]
    rows=[]; values=np.empty((len(metrics),len(routes)+1,len(tasks)),float)
    reference_meta=mp[0].get('_meta',{})
    for t in tasks:
        d=mp[t]; meta=d.get('_meta',{})
        if (meta.get('ablation')!='full' or meta.get('routing_mode')!='dual_and_gate'
                or set(meta.get('routes',[]))!=set(routes) or len(meta.get('routes',[]))!=8
                or meta.get('parameter_scope')!='per-task validation frozen'):
            raise ValueError(f'T{t}: expected verified Full cache with eight experts and frozen validation parameters')
        if (meta.get('seed')!=reference_meta.get('seed') or meta.get('dataset')!=reference_meta.get('dataset')):
            raise ValueError(f'T{t}: dataset/seed differs from T0')
        groups=_sample_groups(d)
        ck=np.asarray(d['coarse_is_known'],bool); fk=np.asarray(d['fine_is_known'],bool)
        n=len(ck)
        if ck.shape!=(n,) or fk.shape!=(n,) or not all(groups[k].any() for k in ('KCKF','KCUF','UCUF')):
            raise ValueError(f'T{t}: missing or invalid hierarchical test populations; no artificial AUROC values')
        for key in ('labels_coarse','labels_fine','pred_B_coarse','pred_B_fine'):
            if np.asarray(d[key]).shape!=(n,): raise ValueError(f'T{t}: misaligned {key}')
        for j,k in enumerate(routes+['Full']):
            cache_key='fused_score' if k=='Full' else 'test__'+k
            if cache_key not in d:
                raise ValueError(f'T{t}: missing original cached score {cache_key}; refusing normalized substitution')
            score=np.asarray(d[cache_key],dtype=np.float64)
            if score.shape!=(n,) or not np.isfinite(score).all():
                raise ValueError(f'T{t}: invalid or misaligned {cache_key}')

            m=_sensitivity_metrics(d,score)
            row=dict(task=t,seed=meta['seed'],expert='MPC-HMoE' if k=='Full' else _display_expert(k),
                     cache_key=cache_key,score_source='frozen Full fusion' if k=='Full' else 'raw standalone knownness',
                     n_test=n,n_kckf=int(groups['KCKF'].sum()),n_kcuf=int(groups['KCUF'].sum()),
                     n_ucuf=int(groups['UCUF'].sum()))
            for i,(metric,_) in enumerate(metrics):
                val=float(m[metric])
                if not np.isfinite(val) or not -1e-8<=val<=1+1e-8:
                    raise ValueError(f'T{t}: undefined or out-of-range {metric} for {k}')
                values[i,j,t]=val; row[metric]=val
            rows.append(row)
    for row in rows:
        t=row['task']
        for i,(metric,_) in enumerate(metrics):
            row['full_minus_'+metric]=float(values[i,-1,t]-row[metric])
    fig,axs=plt.subplots(2,3,figsize=(12.5,6.45))
    fig.subplots_adjust(left=.075,right=.975,bottom=.095,top=.93,wspace=.30,hspace=.48)
    markers=['o','s','^','v','D','P','X','h']; styles=['-','--',':','-.','-','--',':','-.']
    handles=[]
    for i,(metric,label) in enumerate(metrics):
        ax=axs.flat[i]
        for j,k in enumerate(routes):
            h,=ax.plot(tasks,values[i,j],color=_expert_color(k),marker=markers[j],
                       ls=styles[j],lw=1.12,ms=3.5,alpha=.87,zorder=2,
                       label=_display_expert(k))
            if i==0: handles.append(h)
        h,=ax.plot(tasks,values[i,-1],color='#141414',marker='o',lw=2.45,ms=5,
                   markerfacecolor='white',markeredgewidth=1.4,zorder=5,label='MPC-HMoE')
        if i==0: handles.insert(0,h)
        if metric.endswith('auroc'):
            ax.axhline(.5,color='#9BA5AE',lw=.8,ls=':',zorder=0)
        lo=float(values[i].min()); hi=float(values[i].max())
        if metric.endswith('auroc'): lo=min(lo,.5); hi=max(hi,.5)
        ylo=max(0,np.floor((lo-.025)*10)/10); yhi=min(1,np.ceil((hi+.025)*10)/10)
        if yhi-ylo<.10: ylo=max(0,yhi-.10)
        ax.set_ylim(ylo,yhi)
        ax.set(xticks=tasks,xticklabels=[f'T{t}' for t in tasks],xlim=(-.15,5.15))
        ax.set_title(_panel_title('abcde'[i],label),fontsize=10,fontweight='semibold',pad=8)
        ax.set_xlabel('Incremental Task'); ax.set_ylabel('AUROC' if metric.endswith('auroc') else 'OSCR AP')
        ax.set_axisbelow(True); ax.grid(axis='y',alpha=.20)
        ax.spines[['top','right']].set_visible(False)

    dataset_meta=reference_meta.get('dataset')
    if isinstance(dataset_meta,dict):
        dataset_name=dataset_meta.get('display_name') or dataset_meta.get('dataset_id') or 'Dataset not recorded'
    else:
        dataset_name=str(dataset_meta) if dataset_meta else 'Dataset not recorded'
    seed_label=reference_meta.get('seed')
    legend_title=f'{dataset_name} | Seed {seed_label if seed_label is not None else "not recorded"}\nTest Split · Score Source'
    legend_ax=axs.flat[5]; legend_ax.axis('off')
    legend_ax.legend(handles=handles,loc='center',ncol=2,frameon=False,fontsize=8,
                     handlelength=1.6,columnspacing=.85,labelspacing=.85,title=legend_title,title_fontsize=8)
    fig._paper_layout_done=True
    _plot_save(fig,out_path)
    _plot_table(out_path+'.csv',rows)
    _plot_note(name,'Standalone raw knownness vs verified frozen Full fusion; identical Full representation, test samples and fixed Path B predictions. OSCR is score-level, not each expert’s own classifier. No test-set tuning.')

def fig_expert_routing_evolution(all_data, out_path):
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator

    routes = _paper_expert_routes()
    ts = list(range(6))
    rows = []
    mp = {int(d['task_id']): d for d in all_data}
    heat = np.full((3, len(routes), 6), np.nan)
    base = np.full((len(routes), 6), np.nan)

    for t, d in mp.items():
        if t not in ts:
            continue
        meta = d.get('_meta', {})
        order = meta.get('routes', [])
        w = d.get('instance_w')
        bw = meta.get('base_weights', {})
        for j, k in enumerate(routes):
            if k in bw:
                base[j, t] = float(bw[k])
        if w is None:
            _plot_note('fig_expert_routing_evolution',
                       f'T{t}: no instance weights')
            continue
        w = np.asarray(w, float)
        groups = _sample_groups(d)
        n_samples = len(next(iter(groups.values())))
        if w.shape != (n_samples, len(order)):
            raise ValueError('Instance weights / route order mismatch')
        for i, (group, mask) in enumerate(groups.items()):
            for j, key in enumerate(routes):
                if key not in order or not mask.any():
                    continue
                values = w[mask, order.index(key)]
                heat[i, j, t] = values.mean()
                rows.append(dict(
                    task=t, sample_group=group, expert=_display_expert(key),
                    samples=len(values), base_weight=base[j, t],
                    instance_mean=values.mean(), instance_std=values.std(),
                    delta=values.mean() - base[j, t]))

    if not np.isfinite(heat).any():
        raise ValueError('Actual instance-level weights unavailable')

    mapping = _expert_cache_keys()
    ms_key, k1_key = mapping['ms_knn'], mapping['knn_k1']
    fig = plt.figure(figsize=(7.2, 5.95))
    gs = fig.add_gridspec(
        2, 3, height_ratios=[.78, 1.34],
        left=.155, right=.935, bottom=.105, top=.855,
        wspace=.27, hspace=.50)
    ax = fig.add_subplot(gs[0, :])
    handles = []
    for j, key in enumerate(routes):
        label = _display_expert(key)
        if key == ms_key:
            style = dict(ls='-', linewidth=2.4, marker='o', markersize=5.5,
                         markerfacecolor='white', markeredgewidth=1.15,
                         markevery=(0, 2), zorder=4)
        elif key == k1_key:
            style = dict(ls=(0, (4, 2.5)), linewidth=1.15, marker='D',
                         markersize=4.6, markerfacecolor='white', markeredgewidth=1.05,
                         markevery=(1, 2), zorder=5)
        else:
            style = dict(ls='-', marker='o', markersize=3.3, linewidth=1.25)
        line, = ax.plot(ts, base[j], color=_expert_color(key), label=label, **style)
        handles.append(line)

    ax.set_title(_panel_title('a', 'Base Expert Weights'),
                 fontsize=8.3, fontweight='semibold', pad=5)
    finite_base = base[np.isfinite(base)]
    highest = float(finite_base.max()) if finite_base.size else 1.0
    lowest = float(finite_base.min()) if finite_base.size else 0.0
    ax.set_ylim(min(0.0, lowest - .04 if lowest < 0 else 0.0), max(1.08, highest + .08))
    if lowest >= 0 and highest <= 1.0 + 1e-8:
        ax.set_yticks(np.linspace(0, 1, 6))
    else:
        ticks = MaxNLocator(nbins=6).tick_values(min(0.0, lowest), max(1.0, highest))
        lo, hi = ax.get_ylim()
        ax.set_yticks(sorted(set([1.0] + [float(v) for v in ticks if lo <= v <= hi])))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

    ms_values = base[routes.index(ms_key)]
    k1_values = base[routes.index(k1_key)]
    if (np.isfinite(ms_values).all() and np.isfinite(k1_values).all()
            and np.array_equal(ms_values, np.ones(len(ts)))
            and np.array_equal(k1_values, np.ones(len(ts)))):
        ax.text(.5, .84, 'MS-KNN and KNN-K1 coincide at 1.0',
                transform=ax.transAxes, ha='center', va='top',
                fontsize=6.8, color='#333333')

    ax.set_xticks(ts, [f'T{t}' for t in ts])
    ax.set_xlabel('Incremental Task', fontsize=7.2, labelpad=3)
    ax.set_ylabel('Base Expert Coefficient', fontsize=7.2, labelpad=3)
    ax.tick_params(axis='both', labelsize=6.8, length=2.5, pad=2)
    ax.set_axisbelow(True)
    ax.grid(axis='both', alpha=.18, linewidth=.45)
    ax.spines[['top', 'right']].set_visible(False)

    if handles:
        fig.legend(
            handles, [h.get_label() for h in handles],
            loc='upper center', bbox_to_anchor=(.5, .985),
            ncol=4, frameon=False, fontsize=6.8,
            columnspacing=.85, handlelength=2.5, handletextpad=.45)

    axs = [fig.add_subplot(gs[1, i]) for i in range(3)]
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#E7EAED')
    finite_heat = heat[np.isfinite(heat)]
    vmax = max(.01, float(np.nanmax(finite_heat))) if len(finite_heat) else 1.0

    heat_labels = [
        _display_expert(k).replace(' Expert', '\nExpert')
        for k in routes
    ]
    im = None
    for i, (heat_ax, group) in enumerate(zip(axs, ['KCKF', 'KCUF', 'UCUF'])):
        im = heat_ax.imshow(
            np.ma.masked_invalid(heat[i]),
            aspect='auto', interpolation='nearest',
            vmin=0, vmax=vmax, cmap=cmap)
        heat_ax.set_title(_panel_title('bcd'[i], group),
                          fontsize=8.0, fontweight='semibold', pad=5)
        heat_ax.set_xticks(ts, [f'T{t}' for t in ts])
        if i == 0:
            heat_ax.set_yticks(range(len(routes)), heat_labels)
            heat_ax.set_ylabel('Expert', fontsize=7.0, labelpad=3)
            heat_ax.tick_params(axis='y', labelsize=6.3, pad=2)
        else:
            heat_ax.set_yticks(range(len(routes)), [''] * len(routes))
        heat_ax.tick_params(axis='x', labelsize=6.6, length=2.5, pad=2)
        heat_ax.set_xlabel('Incremental Task', fontsize=6.9, labelpad=3)
        for spine in heat_ax.spines.values():
            spine.set_linewidth(.55)
            spine.set_color('#AEB8C1')

    if im is not None:
        cbar = fig.colorbar(im, ax=axs, fraction=.035, pad=.025, shrink=.88)
        cbar.set_label('Mean Instance-Level Normalized Weight',
                       fontsize=6.8, labelpad=4)
        cbar.ax.tick_params(labelsize=6.3, length=2)

    fig._paper_layout_done = True
    _plot_save(fig, out_path)
    _plot_table(out_path + '.csv', rows)

def fig_gate_routing_evolution(all_data, out_path):
    from matplotlib.patches import Patch
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    mp = {
        int(d['task_id']): d for d in all_data
        if 'dist_gate' in d and 'class_gate' in d
    }
    rows = []
    pairs = []
    if not mp:
        raise ValueError('No actual gate arrays')

    colors = [PLOT_COLORS['blue'], PLOT_COLORS['orange']]
    names = ['Density Gate', 'Danger Gate']
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.65), sharey=True)
    fig.subplots_adjust(left=.105, right=.99, bottom=.14, top=.82,
                        wspace=.20, hspace=.43)

    for t, ax in enumerate(axes.flat):
        if t not in mp:
            ax.axis('off')
            continue
        d = mp[t]
        groups = _sample_groups(d)
        signals = [
            np.asarray(d[k], float).ravel()
            for k in ('dist_gate', 'class_gate')
        ]
        for j, (gate_name, signal, col) in enumerate(zip(names, signals, colors)):
            if len(signal) != len(groups['KCKF']) or not np.isfinite(signal).all():
                raise ValueError('Gate array misalignment')
            for i, (group, mask) in enumerate(groups.items()):
                values = signal[mask]
                if not len(values):
                    continue
                pos = i + (-.17 if j == 0 else .17)
                bp = ax.boxplot(
                    [values], positions=[pos], widths=.29,
                    patch_artist=True, showfliers=False,
                    medianprops=dict(color='#202020', linewidth=1.0),
                    whiskerprops=dict(color=col, linewidth=.75),
                    capprops=dict(color=col, linewidth=.75),
                    boxprops=dict(edgecolor=col, linewidth=.8))
                bp['boxes'][0].set_facecolor(col)
                bp['boxes'][0].set_alpha(.34)

                q = np.percentile(values, [25, 50, 75])
                rows.append(dict(
                    task=t, gate=gate_name, sample_group=group,
                    samples=len(values), median=q[1], iqr=q[2] - q[0],
                    saturation_rate=np.mean(values >= 1 - 1e-6),
                    zero_rate=np.mean(values <= 1e-6),
                    spearman_with_other=(
                        float(spearmanr(signals[0][mask], signals[1][mask]).statistic)
                        if len(values) > 1
                        and all(np.ptp(s[mask]) > 0 for s in signals)
                        else np.nan)))

            for g1, g2 in [('KCKF', 'KCUF'), ('KCKF', 'UCUF'), ('KCUF', 'UCUF')]:
                combined = groups[g1] | groups[g2]
                if groups[g1].any() and groups[g2].any():
                    pairs.append(dict(
                        task=t, gate=gate_name,
                        positive_group=g1, negative_group=g2,
                        auroc=roc_auc_score(groups[g1][combined], signal[combined])))

        ax.set_title(_panel_title('abcdef'[t], f'T{t}'),
                     fontsize=8.2, fontweight='semibold', pad=5)
        ax.set_xticks(range(3), ['KCKF', 'KCUF', 'UCUF'])
        ax.set_ylim(-.02, 1.02)
        ax.set_yticks([0, .25, .50, .75, 1.0])
        ax.tick_params(axis='both', labelsize=6.7, length=2.5, pad=2)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.18, linewidth=.45)
        ax.spines[['top', 'right']].set_visible(False)

    fig.text(.018, .48, 'Gate Response', rotation='vertical',
             ha='center', va='center', fontsize=7.8)
    fig.legend(
        [Patch(facecolor=c, edgecolor=c, alpha=.34) for c in colors],
        names, loc='upper center', bbox_to_anchor=(.5, .985),
        ncol=2, frameon=False, fontsize=7.4,
        columnspacing=1.8, handlelength=1.5)

    fig._paper_layout_done = True
    _plot_save(fig, out_path)
    _plot_table(out_path + '.csv', rows)
    _plot_table(out_path + '_pairwise_auroc.csv', pairs)

def fig_tsne_compare_saved_combined(base_data,full_data,out_path,seed=123):
    name=os.path.basename(out_path)
    bm={int(d['task_id']):d for d in base_data}
    fm={int(d['task_id']):d for d in full_data}
    fig,axes=plt.subplots(4,6,figsize=(18.8,12.8))
    rows=[]; paired_by_level={'Fine':True,'Coarse':True}
    levels=[('Fine',False),('Coarse',True)]
    row_labels=['Fine-level / Baseline','Fine-level / MPC-HMoE','Coarse-level / Baseline','Coarse-level / MPC-HMoE']
    for level_index,(level,is_coarse) in enumerate(levels):
        for t in range(6):
            if level_index==0:
                axes[0,t].set_title(_panel_title(chr(ord('a')+t), f'T{t}'))
            if t not in bm or t not in fm:
                for r in (level_index*2,level_index*2+1):
                    axes[r,t].axis('off')
                _plot_note(name,f'T{t}: paired Baseline/Full run missing for {level}')
                continue
            b,f=bm[t],fm[t]
            classes,ib,iff,paired=_comparison_samples(b,f,is_coarse,seed,100)
            paired_by_level[level] &= paired
            for model_row,(d,ix,model) in enumerate(((b,ib,'Baseline'),(f,iff,'Full'))):
                row_index=level_index*2+model_row
                ax=axes[row_index,t]
                X=np.asarray(d['feats_np'])[ix]
                y=np.asarray(d['labels_coarse' if is_coarse else 'labels_fine'])[ix]
                P=np.asarray(d.get('coarse_protos' if is_coarse else 'fine_protos',[]))
                C=np.asarray(d.get('coarse_proto_cls' if is_coarse else 'fine_proto_cls',[])).ravel()
                types=d.get('coarse_proto_type' if is_coarse else 'fine_proto_type')
                if len(X)<3:
                    ax.axis('off')
                    _plot_note(name,f'T{t}: insufficient {level.lower()} feature samples')
                    continue
                if P.ndim==2 and P.shape[1]==X.shape[1] and len(P)==len(C):
                    pm=np.isin(C,classes)
                    P,C=P[pm],C[pm]
                    types=np.asarray(types)[pm] if types is not None and len(types)==len(pm) else np.full(len(P),'untyped')
                else:
                    P=np.empty((0,X.shape[1])); C=np.array([]); types=np.array([])
                Z=_paper_tsne(np.vstack([X,P]),seed)
                zz,zp=Z[:len(X)],Z[len(X):]
                for c in classes:
                    color=PLOT_PALETTE(int(c)%20)
                    ax.scatter(*zz[y==c].T,color=color,s=6,alpha=.68,linewidths=0,rasterized=True)
                    for kind,mk in [('anchor','*'),('sub','D'),('untyped','^')]:
                        m=(C==c)&(types==kind)
                        if m.any():
                            ax.scatter(*zp[m].T,c=[color],marker=mk,s=34,edgecolors='black',linewidths=.45)
                ax.set_xticks([]); ax.set_yticks([])
                rows.append(dict(level=level,task=t,model=model,paired_samples=paired,
                                 class_ids=';'.join(map(str,classes)),
                                 feature_source='feats_np',**_feature_stats(X,y)))
    if not rows:
        raise ValueError('No comparable feature panels')
    if not all(paired_by_level.values()):
        _plot_note(name,'Legacy cache lacks verified common sample IDs; panels use matched classes and balanced counts, not paired individual samples.')
    for r,label in enumerate(row_labels):
        axes[r,0].set_ylabel(label,fontweight='bold')
    fig.text(.5,.008,'Independent t-SNE embeddings',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.02,1,1))
    fig._paper_layout_done=True
    _plot_save(fig,out_path)
    _plot_table(out_path+'.csv',rows)

def fig_pseudo_ood_validation(exp_dir, out_dir, all_data=None):
    if not all_data:
        raise ValueError('Calibration cache unavailable')
    last = max(all_data, key=lambda d: int(d['task_id']))
    m = last.get('_meta', {})
    t = int(last['task_id'])
    routes = _paper_expert_routes()
    signals = ['js', 'fine_entropy', 'soft_contradiction']
    siglabels = [
        'Posterior disagreement (JS)',
        'Fine-class entropy',
        'Soft coarse–fine contradiction'
    ]
    rows = []

    fig, axes = plt.subplots(
        2, 2, figsize=(7.2, 4.75),
        gridspec_kw={'height_ratios': [1.8, 1.0], 'width_ratios': [1.18, 1.0]})
    fig.subplots_adjust(left=.205, right=.985, bottom=.13, top=.94,
                        wspace=.24, hspace=.48)

    row_specs = [
        (routes, [_display_expert(k) for k in routes],
         m.get('expert_pseudo_ood_aucs', {}), m.get('base_weights', {}),
         [_expert_color(k) for k in routes]),
        (signals, siglabels,
         m.get('signal_pseudo_ood_aucs', {}), m.get('signal_weights', {}),
         ['#4C72B0', '#DD8452', '#55A868'])
    ]
    titles = [
        _panel_title('a', 'Expert Proxy AUROC'),
        _panel_title('b', 'Base Expert Weights'),
        _panel_title('c', 'Danger Cue Proxy AUROC'),
        _panel_title('d', 'Danger Weights')
    ]

    ti = 0
    for i, (keys, labels, auc, weights, colors) in enumerate(row_specs):
        for j, (field, xlab) in enumerate([
                (auc, 'Pseudo-ID/OOD AUROC'),
                (weights, 'Base Expert Coefficient' if i == 0
                 else 'Normalized Danger Coefficient')]):
            ax = axes[i, j]
            y = np.arange(len(keys))
            v = np.array([field.get(k, np.nan) for k in keys], float)
            ok = np.isfinite(v)
            if not ok.any():
                _plot_note('fig_pseudo_ood_validation',
                           f'{xlab} unavailable for row {i + 1}')
            ax.barh(y[ok], v[ok], color=np.asarray(colors, dtype=object)[ok],
                    height=.66, edgecolor='white', linewidth=.35)
            ax.set_yticks(y, labels if j == 0 else [''] * len(keys))
            ax.invert_yaxis()
            ax.set_xlim(0, 1.04)
            ax.set_xticks([0, .25, .5, .75, 1.0])
            ax.set_xlabel(xlab, fontsize=7.2, labelpad=3)
            ax.set_title(titles[ti], fontsize=8.3, fontweight='semibold', pad=6)
            ti += 1
            ax.tick_params(axis='both', labelsize=6.8, length=2.5, pad=2)
            ax.set_axisbelow(True)
            ax.grid(axis='x', alpha=.17, linewidth=.45)
            ax.spines[['top', 'right']].set_visible(False)
            if j == 0:
                ax.axvline(.5, ls=':', color='0.4', lw=.8, zorder=0)
        for k, label in zip(keys, labels):
            rows.append(dict(
                task=t,
                branch='expert' if i == 0 else 'danger',
                signal=label,
                pseudo_ood_auroc=auc.get(k, np.nan),
                weight=weights.get(k, np.nan)))

    axes[0, 0].set_ylabel('Classification and Consistency Experts',
                          fontsize=7.2, labelpad=4)
    axes[1, 0].set_ylabel('Danger Cues', fontsize=7.2, labelpad=4)
    fig._paper_layout_done = True
    path = os.path.join(out_dir, 'fig_pseudo_ood_validation')
    _plot_save(fig, path)
    _plot_table(path + '.csv', rows)

def _paper_confusion_cmap(is_difference):
    cmap=plt.get_cmap('RdBu_r' if is_difference else 'Blues').copy()
    cmap.set_bad('#d9d9d9', alpha=1.0)
    return cmap

def fig_confusion_compare_saved_combined(base,full,out_path):
    name=os.path.basename(out_path)
    fig,axes=plt.subplots(2,3,figsize=(14.2,9.2),layout='constrained')
    all_rows={}; all_summaries={}
    panel_letters=['a','b','c','d','e','f']
    letter_idx=0
    for row_index,(level,is_coarse,is_tail_only) in enumerate((('Coarse',True,False),('Fine-tail',False,True))):
        truekey='labels_coarse' if is_coarse else 'labels_fine'
        predkey='pred_B_coarse' if is_coarse else 'pred_B_fine'
        if is_tail_only:
            labels,ib,iff,paired=_comparison_samples(base,full,False,42,None,tail=True)
        else:
            ys=[np.asarray(d[truekey],int) for d in (base,full)]
            known=[np.asarray(d.get('coarse_is_known',y>=0),bool)&(y>=0) for d,y in zip((base,full),ys)]
            labels=sorted(set(ys[0][known[0]])|set(ys[1][known[1]]))
            ib=np.flatnonzero(known[0]&np.isin(ys[0],labels))
            iff=np.flatnonzero(known[1]&np.isin(ys[1],labels))
            paired=False
            ids=[d.get('sample_id',d.get('test__sample_id')) for d in (base,full)]
            if all(v is not None and len(v)==len(y) and len(set(v))==len(v) for v,y in zip(ids,ys)):
                lookup={v:i for i,v in enumerate(ids[1])}
                paired_base=np.array([i for i in ib if ids[0][i] in lookup and known[1][lookup[ids[0][i]]] and ys[0][i]==ys[1][lookup[ids[0][i]]]],int)
                ib=paired_base; iff=np.array([lookup[ids[0][i]] for i in ib],int); paired=True
        if not labels: raise ValueError(f'No shared {level} classes')
        if not paired: _plot_note(name,f'{level}: sample IDs unavailable; comparisons use native evaluation populations. Check per-class supports.')
        mapping={int(v):i for i,v in enumerate(labels)}
        n=len(labels); matrices=[]; rows=[]; summary=[]
        parent=np.asarray(full.get('global_to_coarse',[]),int)
        for d,ix,model in ((base,ib,'Baseline'),(full,iff,'Full')):
            y=np.asarray(d[truekey],int)[ix]; p=np.asarray(d[predkey],int)[ix]
            cm=np.zeros((n,n+1),float)
            for yy,pp in zip(y,p): cm[mapping[int(yy)],mapping.get(int(pp),n)]+=1
            support=cm.sum(axis=1)
            norm=np.divide(cm,support[:,None],out=np.full_like(cm,np.nan),where=support[:,None]>0)
            matrices.append(norm)
            for j,c in enumerate(labels):
                rows.append(dict(level=level,model=model,class_id=c,support=int(support[j]),recall=norm[j,j],other_error_rate=norm[j,-1],paired_samples=paired))
            rec=dict(level=level,model=model,macro_recall=np.nanmean(np.diag(norm[:,:n])),samples=len(y),paired_samples=paired)
            if not is_coarse and len(parent):
                valid=(y>=0)&(y<len(parent))&(p>=0)&(p<len(parent)); a=y[valid]; b=p[valid]
                known_parent=(parent[a]>=0)&(parent[b]>=0); a,b=a[known_parent],b[known_parent]; wrong=a!=b
                rec.update(hierarchy_evaluable=len(a),within_parent_error=np.mean(wrong&(parent[a]==parent[b])) if len(a) else np.nan,cross_parent_error=np.mean(wrong&(parent[a]!=parent[b])) if len(a) else np.nan)
            summary.append(rec)
        matrices=[cm[:,:n] for cm in matrices]
        _plot_note(name,f'{level}: predictions outside the plotted classes are omitted visually but retained in the original row denominator and CSV.')
        delta=matrices[1]-matrices[0]
        cap=max(.01,float(np.nanmax(np.abs(delta))) if np.isfinite(delta).any() else .01)
        row_axes=axes[row_index]
        col_names=['Baseline','MPC-HMoE','Difference']
        for j,(ax,cm,title) in enumerate(zip(row_axes,matrices+[delta],col_names)):
            im=ax.imshow(np.ma.masked_invalid(cm),vmin=-cap if j==2 else 0,vmax=cap if j==2 else 1,
                         cmap=_paper_confusion_cmap(j==2),aspect='equal',interpolation='nearest')
            ttl = _panel_title(panel_letters[letter_idx], title)
            letter_idx += 1
            ax.set_title(ttl)
            ax.set_box_aspect(1)
            if row_index==1: ax.set_xlabel('Predicted Class')
            else: ax.set_xlabel('')
            ax.set_ylabel(f'{"Coarse-level" if is_coarse else "Fine-level (tail)"} / True Class' if j==0 else '')
            if n<=45:
                ax.set_xticks(range(n),list(map(str,labels)),rotation=90,fontsize=5)
                ax.set_yticks(range(n),list(map(str,labels)),fontsize=5 if j==0 else 0)
                if j!=0: ax.set_yticks(range(n),['']*n)
            else:
                ax.set_xticks([]); ax.set_yticks([])
            if j==1: im_full=im
            if j==2: im_diff=im
        fig.colorbar(im_full,ax=row_axes[:2].tolist(),shrink=.78,label='Row-normalized Fraction (gray: undefined)')
        fig.colorbar(im_diff,ax=row_axes[2],shrink=.78,label='Difference (MPC-HMoE − Baseline)')
        all_rows[level]=rows; all_summaries[level]=summary
    fig._paper_layout_done=True
    _plot_save(fig,out_path)
    _plot_table(out_path+'_coarse.csv',all_rows['Coarse'])
    _plot_table(out_path+'_coarse_summary.csv',all_summaries['Coarse'])
    _plot_table(out_path+'_fine_tail.csv',all_rows['Fine-tail'])
    _plot_table(out_path+'_fine_tail_summary.csv',all_summaries['Fine-tail'])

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

def _task5_load_search_data(npz_path, meta_path, cached=None):
    if cached is None:
        if not os.path.isfile(npz_path) or not os.path.isfile(meta_path):
            raise FileNotFoundError('Saved plot_data / plot_meta missing: ' + npz_path)
        with open(meta_path, encoding='utf-8') as f:
            meta = json.load(f)
    else:
        meta = cached['_meta']
    if not (meta.get('ablation') == 'full' and meta.get('routing_mode') == 'dual_and_gate'
            and meta.get('sensitivity_ready') and meta.get('dist_gate_mode') == 'g_s'
            and meta.get('class_gate_mode') == 'danger' and not meta.get('disable_dynamic_gates')
            and meta.get('danger_variant', 'full') == 'full'):
        raise ValueError('Standalone Fine-TPE requires a native Full S3 Task5 export, not an ablation variant')
    class CachedArrays(dict):
        @property
        def files(self):
            return list(self)
    source = (np.load(npz_path, allow_pickle=False) if cached is None
              else contextlib.nullcontext(CachedArrays(cached)))
    with source as z:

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

def _task5_draw_fine_tpe_diagnostics(out_path, best_key, trial_history,
                                     calibrate, val, ctx, objective,
                                     strength_min, strength_max,
                                     low_min, low_max, high_min, high_max):
    rows=[dict(r) for r in trial_history if r.get('state')=='COMPLETE' and r.get('value') is not None]
    if not rows:
        raise RuntimeError('No completed TPE trials are available for the diagnostic figure')
    rows.sort(key=lambda r:int(r['trial_number']))

    density_sign,danger_sign,coefficient,low,high=best_key
    cal=calibrate(low,high)
    if 'error' in cal:
        raise RuntimeError('Cannot render the selected validation partition: '+cal['error'])
    mask=np.asarray(cal['valid'],dtype=bool)
    pseudo=np.asarray(cal['pseudo'],dtype=int)
    confidence=np.asarray(cal.get('confidence'),dtype=float)
    if confidence.shape!=mask.shape or not np.isfinite(confidence).all():
        confidence=np.mean(np.column_stack([np.asarray(val[k],float) for k in ctx['routes']]),axis=1)
    if confidence.shape!=mask.shape:
        raise ValueError('Validation confidence and pseudo-label partition shapes do not match')

    trial_no=np.asarray([int(r['trial_number'])+1 for r in rows],dtype=int)
    trial_value=np.asarray([float(r['value']) for r in rows],dtype=float)
    best_so_far=np.maximum.accumulate(trial_value)
    coef_values=np.asarray([float(r['dist_gate_strength']) for r in rows],dtype=float)
    density_signs=np.asarray([int(r['dist_gate_sign']) for r in rows],dtype=int)
    low_values=np.asarray([float(r['low_pct']) for r in rows],dtype=float)
    high_values=np.asarray([float(r['high_pct']) for r in rows],dtype=float)

    if (coef_values < -1e-12).any() or (coef_values > 6.0+1e-12).any():
        raise ValueError('TPE trial history contains a Density Gate coefficient outside [0, 6]')
    if (low_values < 5.0-1e-12).any() or (low_values > 30.0+1e-12).any():
        raise ValueError('TPE trial history contains pseudo-OOD percentile outside [5, 30]')
    if (high_values < 5.0-1e-12).any() or (high_values > 30.0+1e-12).any():
        raise ValueError('TPE trial history contains pseudo-ID percentile outside [5, 30]')
    if ((density_signs<0)&(coef_values>1.0+1e-12)).any():
        raise ValueError('Negative Density Gate modulation with coefficient > 1 violates the nonnegative-weight constraint')

    colors={'positive':'#4C72B0','negative':'#DD8452'}
    fig,axes=plt.subplots(2,2,figsize=(14.2,8.8))

    legend_kw=dict(
        loc='upper center', bbox_to_anchor=(0.5,0.995),
        frameon=False, fontsize=6.8, borderaxespad=0.0,
        handlelength=1.35, handletextpad=0.32, columnspacing=0.75,
        labelspacing=0.2, borderpad=0.15,
    )
    title_kw=dict(pad=8, fontsize=10)

    ax=axes[0,0]
    bins=np.histogram_bin_edges(confidence,bins=45)
    groups=[(mask&(pseudo==0),'Pseudo-OOD','#C44E52'),
            (~mask,'Unassigned','#999999'),
            (mask&(pseudo==1),'Pseudo-ID','#55A868')]
    for selected,label,color in groups:
        if selected.any():
            ax.hist(confidence[selected],bins=bins,alpha=.65,color=color,
                    label=f'{label} (n={int(selected.sum())})')
    ax.set_title(_panel_title('a','Known-Class Proxy Partition'),**title_kw)
    ax.set_xlabel('Consensus Score'); ax.set_ylabel('Known-Class Validation Samples')
    _,hist_top=ax.get_ylim()
    ax.set_ylim(0,max(1.0,hist_top)*1.25)
    ax.legend(ncol=3,**legend_kw)
    ax.grid(alpha=.15); ax.set_axisbelow(True)

    ax=axes[0,1]
    scatter=ax.scatter(high_values,low_values,c=trial_value,cmap='viridis',
                       s=17,alpha=.68,linewidths=0,rasterized=True)
    ax.scatter([high],[low],marker='*',s=190,facecolors='white',
               edgecolors='#C44E52',linewidths=1.8,zorder=8)
    ax.set_xlim(high_min-.5,high_max+.5)

    ax.set_ylim(low_min-.5,low_max+3.0)
    ax.set_xticks(np.arange(high_min,high_max+1e-9,5.0))
    ax.set_yticks(np.arange(low_min,low_max+1e-9,5.0))
    ax.set_title(_panel_title('b','TPE Percentile Proposals'),**title_kw)
    ax.set_xlabel(r'Pseudo-ID Upper Tail $p_u$ (%)')
    ax.set_ylabel(r'Pseudo-OOD Lower Tail $p_l$ (%)')
    star_handle=Line2D([],[],marker='*',linestyle='None',markersize=8.5,
                       markerfacecolor='white',markeredgecolor='#C44E52',
                       label='Best Evaluated Configuration')
    ax.legend(handles=[star_handle],ncol=1,**legend_kw)
    cb=fig.colorbar(scatter,ax=ax,label=(r'Validation Objective $J_5$' if objective=='joint' else 'Validation Objective'),fraction=.046,pad=.03)
    cb.ax.tick_params(labelsize=7)
    ax.grid(alpha=.15); ax.set_axisbelow(True)

    ax=axes[1,0]
    ax.scatter(trial_no,trial_value,s=12,color='#A7A7A7',alpha=.48,
               label='Completed Trial',rasterized=True)
    ax.plot(trial_no,best_so_far,color='#4C72B0',lw=1.8,label='Best So Far')
    best_matches=[i for i,r in enumerate(rows)
                  if _task5_key(r['dist_gate_sign'],r['class_gate_sign'],
                                r['dist_gate_strength'],r['low_pct'],r['high_pct'])==best_key]
    best_idx=max(best_matches,key=lambda i:trial_value[i]) if best_matches else int(np.nanargmax(trial_value))
    ax.scatter([trial_no[best_idx]],[best_so_far[best_idx]],marker='*',s=155,
               color='#C44E52',edgecolors='white',linewidths=.7,
               label='Best Evaluated Configuration',zorder=8)
    objective_label=r'Validation Objective $J_5$' if objective=='joint' else f'{objective.replace("_"," ").title()} objective'
    ax.set_title(_panel_title('c','Validation Objective Convergence'),**title_kw)
    ax.set_xlabel('Trial Number'); ax.set_ylabel(objective_label)
    y_low=float(min(np.min(trial_value),np.min(best_so_far)))
    y_high=float(max(np.max(trial_value),np.max(best_so_far)))
    y_span=max(y_high-y_low,1e-5)
    ax.set_ylim(y_low-.04*y_span,y_high+.24*y_span)
    ax.legend(ncol=3,**legend_kw)
    ax.grid(alpha=.18); ax.set_axisbelow(True)

    ax=axes[1,1]
    for sign,label,color,marker in [
        (1,r'Positive ($s_d=+1$)',colors['positive'],'o'),
        (-1,r'Negative ($s_d=-1$)',colors['negative'],'s')
    ]:
        selected=density_signs==sign
        if selected.any():
            ax.scatter(trial_no[selected],coef_values[selected],s=16,alpha=.62,
                       color=color,marker=marker,label=label,rasterized=True)
    ax.scatter([trial_no[best_idx]],[coef_values[best_idx]],marker='*',s=155,
               color='#C44E52',edgecolors='white',linewidths=.7,
               label='Best Evaluated Configuration',zorder=8)
    ax.set_ylim(0.0,7.0)
    ax.set_xlim(0,max(trial_no)+max(1,int(max(trial_no)*.02)))
    ax.set_title(_panel_title('d','Density Gate Coefficient'),**title_kw)
    ax.set_xlabel('Trial Number'); ax.set_ylabel(r'Coefficient $\alpha_d$')
    ax.legend(ncol=3,**legend_kw)
    ax.grid(alpha=.18); ax.set_axisbelow(True)

    fig.subplots_adjust(left=.075,right=.965,top=.94,bottom=.08,
                        wspace=.24,hspace=.40)
    fig._paper_layout_done=True
    _plot_save(fig,out_path)

    trial_csv=os.path.splitext(out_path)[0]+'_trials.csv'
    trial_fields=['trial_number','state','value']+list(_TASK5_PARAM_FIELDS)+list(_TASK5_METRICS)+['mean_auroc','mean_oscr','joint']
    with open(trial_csv,'w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=trial_fields,extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f'[T5 Fine-TPE] four-panel diagnostic uses {len(rows)} completed validation TPE trials; saved {trial_csv}',flush=True)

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

def _paper_dataset_name(dataset_name_or_path):
    return _dataset_descriptor(dataset_name_or_path)['display_name']

def _paper_task_paths(root,task):
    return (os.path.join(root,'plot_data',f'task{task}_plot_data.npz'),
            os.path.join(root,'plot_data',f'task{task}_plot_meta.json'))

def _paper_csv_list(s):
    return [x.strip() for x in str(s or '').split(',') if x.strip()]

def _paper_calibrated_task(root,task,params,cached=None):

    meta,data,val,scores,ctx=_task5_load_search_data(*_paper_task_paths(root,task),cached=cached)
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

def _paper_redraw_fine_tpe_diagnostics(args,out,report,replay):
    if report.get('method') != 'fine_tpe' or report.get('fine_tpe', {}).get('warm_start') is not False:
        raise ValueError('Sensitivity redraw requires a standalone Fine-TPE report')
    trial_history = report.get('trial_history')
    if not isinstance(trial_history, list) or not trial_history:
        raise ValueError('Saved Fine-TPE report has no actual trial_history; rerun the Bayesian search')
    key = replay['key']
    spec=report['fine_tpe']
    strength_min,strength_max=spec['density_gate_coefficient_range']
    low_min,low_max=spec['pseudo_ood_lower_pct_range']
    high_min,high_max=spec['pseudo_id_upper_pct_range']
    _task5_draw_fine_tpe_diagnostics(
        os.path.join(out,'fig_task5_fine_tpe_diagnostics'), key, trial_history,
        replay['calibrate'], replay['val'], replay['ctx'], report['objective'],
        strength_min, strength_max, low_min, low_max, high_min, high_max)

def _paper_apply_best(args,current,reports,out):
    rows=[]; updated=[]; errors={}; per_task={}; t5=None
    for d in current:
        t=int(d['task_id'])
        r_report = reports[t]
        params=r_report['best_parameters']; per_task[str(t)]=params

        r=_paper_calibrated_task(args.save_dir,t,params,cached=d)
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

_PAPER_PLOT_NOTES = {}

def _plot_note(name, message):
    _PAPER_PLOT_NOTES.setdefault(name, []).append(str(message))
    print('[plots][note]', name, message)

def _plot_table(path, rows):
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    if any(k in fields for k in _TASK5_PARAM_FIELDS):
        _task5_csv(path, rows, fields)
    else:
        with open(path,'w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def _shared_legend(fig, handles, labels, ncol=3):
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.995),ncol=ncol,frameon=False)
    fig.tight_layout(rect=(0,0,1,.91))
    fig._paper_layout_done=True

def _panel_title(label, text=''):
    return f'({label}) {text}'.rstrip()

def _sample_groups(d):
    ck=np.asarray(d['coarse_is_known'],bool).ravel(); fk=np.asarray(d['fine_is_known'],bool).ravel()
    if ck.shape!=fk.shape or np.any(fk&~ck): raise ValueError('Invalid hierarchical known masks')
    return dict(KCKF=ck&fk,KCUF=ck&~fk,UCUF=~ck)

def _expert_color(k):
    colors=['#8172B2','#4C72B0','#64B5CD','#DD8452','#937860','#C44E52','#55A868','#8C9440']
    return colors[_paper_expert_routes().index(k)]

def _feature_stats(F,L):
    from sklearn.metrics import silhouette_score
    F=np.asarray(F,float); L=np.asarray(L); mask=(L>=0)&np.isfinite(F).all(axis=1); F,L=F[mask],L[mask]
    if not len(F): return {}
    F=F/np.maximum(np.linalg.norm(F,axis=1,keepdims=True),1e-12); classes=np.unique(L)
    means=np.array([F[L==c].mean(axis=0) for c in classes]); cent=means/np.maximum(np.linalg.norm(means,axis=1,keepdims=True),1e-12)
    intra=np.mean([np.mean(1-F[L==c]@cent[i]) for i,c in enumerate(classes)])
    inter=(1-cent@cent.T)[np.triu_indices(len(cent),1)]
    sil=silhouette_score(F,L,metric='cosine',sample_size=min(2000,len(F)),random_state=42) if 1<len(classes)<len(F) else np.nan
    return dict(samples=len(F),classes=len(classes),silhouette=float(sil),intra_class_cosine_distance=float(intra),inter_centroid_cosine_distance=float(inter.mean()) if len(inter) else np.nan)

def _paper_tsne(X,seed):
    X=np.asarray(X,float)
    if X.ndim!=2 or len(X)<3 or not np.isfinite(X).all(): raise ValueError('Insufficient/invalid t-SNE input')
    return TSNE(n_components=2,perplexity=min(30,max(2,(len(X)-1)//3)),init='pca' if X.shape[1]>=2 else 'random',learning_rate='auto',random_state=seed).fit_transform(X)

def _balanced_indices(labels,classes,seed,limit=100):
    rng=np.random.RandomState(seed); result=[]
    for c in classes:
        ids=np.flatnonzero(labels==c); result.extend(rng.choice(ids,min(len(ids),limit),replace=False).tolist())
    return np.array(sorted(result),int)

def _comparison_samples(base,full,is_coarse,seed,limit=100,tail=False):
    key='labels_coarse' if is_coarse else 'labels_fine'; knownkey='coarse_is_known' if is_coarse else 'fine_is_known'
    ys=[np.asarray(d[key],int).ravel() for d in (base,full)]; masks=[np.asarray(d.get(knownkey,y>=0),bool)&(y>=0) for d,y in zip((base,full),ys)]
    shared=sorted(set(ys[0][masks[0]])&set(ys[1][masks[1]])); counts=np.asarray(full.get('class_counts',[]))
    if not shared: raise ValueError('No common known classes')
    if is_coarse:
        g2c=np.asarray(full.get('global_to_coarse',[]),int); counts=np.bincount(g2c[g2c>=0],weights=counts[g2c>=0]) if len(g2c)==len(counts) and len(counts) else np.array([])
    ranked=sorted(shared,key=lambda c:(counts[c] if c<len(counts) else np.inf,c))
    if tail:
        if not len(counts): raise ValueError('Training counts required for tail-class selection')
        classes=ranked[:max(1,len(ranked)//3)]
    elif is_coarse:
        classes=[ranked[i] for i in np.unique(np.linspace(0,len(ranked)-1,min(5,len(ranked))).round().astype(int))]
    else:
        if not len(counts): raise ValueError('Training counts required for fine t-SNE')
        classes=ranked[:5]
    ids=[d.get('sample_id',d.get('test__sample_id')) for d in (base,full)]
    paired=all(v is not None and len(v)==len(y) and len(set(v))==len(v) for v,y in zip(ids,ys))
    if paired:
        a,b=map(np.asarray,ids); lookup={v:i for i,v in enumerate(b)}; ix0=np.array([i for i,v in enumerate(a) if v in lookup and masks[0][i] and masks[1][lookup[v]] and ys[0][i]==ys[1][lookup[v]] and ys[0][i] in classes],int)
        if len(ix0):
            if limit is not None: ix0=ix0[_balanced_indices(ys[0][ix0],classes,seed,limit)]
            return classes,ix0,np.array([lookup[a[i]] for i in ix0]),True

    ix=[[],[]]; rng=np.random.RandomState(seed)
    for c in classes:
        cand=[np.flatnonzero(m&(y==c)) for m,y in zip(masks,ys)]
        if limit is None:
            for i in range(2): ix[i].extend(cand[i])
        else:
            n=min(limit,len(cand[0]),len(cand[1]))
            for i in range(2): ix[i].extend(rng.choice(cand[i],n,replace=False))
    return classes,np.asarray(ix[0],int),np.asarray(ix[1],int),False

PAPER_FIGURE_MAP = {
    2: 'fig_feature_tsne_three_stages',
    3: 'fig_dataset_longtail',
    4: 'fig_tsne_fine_coarse_compare',
    5: 'fig_confusion_coarse_fine_compare',
    6: 'fig_rmatrix_fine_compare',
    7: 'fig_rmatrix_coarse_compare',
    8: 'fig_pseudo_ood_validation',
    9: 'fig_expert_routing_evolution',
    10: 'fig_gate_routing_evolution',
    11: 'fig_task5_fine_tpe_diagnostics',
    12: 'fig_expert_standalone_vs_full',
}

def _load_paper_resources(args):
    tasks = list(range(6))
    current = _plot_load_task_data(args.save_dir)
    if [int(d['task_id']) for d in current] != tasks:
        raise ValueError('Full cache must contain exactly T0-T5 plot_data')
    if any(d.get('_meta', {}).get('ablation') != 'full' or
           int(d['_meta'].get('seed', -1)) != args.seed or
           int(d['_meta'].get('task_id', -1)) != int(d['task_id']) for d in current):
        raise ValueError('Full cache ablation/seed/task metadata mismatch')
    baseline_dir, model_dir, stage_dir, bd, fd = _paper_paths(args, 5)
    if not baseline_dir:
        raise FileNotFoundError('Baseline plot_data missing; supply --plot_baseline_dir')
    baseline = _plot_load_task_data(baseline_dir)
    if [int(d['task_id']) for d in baseline] != tasks:
        raise ValueError('Baseline cache must contain exactly T0-T5 plot_data')
    if any(d.get('_meta', {}).get('ablation') != 'baseline' or
           int(d['_meta'].get('seed', -1)) != args.seed or
           int(d['_meta'].get('task_id', -1)) != int(d['task_id']) for d in baseline):
        raise ValueError('Baseline cache ablation/seed/task metadata mismatch')
    reports = {}; report_paths = {}
    for t in tasks:
        reports[t], report_paths[t] = _read_validation_report(args.save_dir, t, args)
    if args.plot_parameters_json:
        with open(args.plot_parameters_json, encoding='utf-8') as f:
            if json.load(f) != reports[5]:
                raise ValueError('Supplied T5 report differs from native validation report')
    resource_dir = os.path.join(args.save_dir, 'plot_data')
    roots = _paper_csv_list(args.plot_dataset_paths or args.data_path)
    names = _paper_csv_list(args.plot_dataset_names)
    if len(roots) != 3 or (names and len(names) != 3):
        raise ValueError('Figure 3 requires all three dataset roots; supply --plot_dataset_paths')
    ids = [_resolve_dataset_identity(names[i] if names else p) for i,p in enumerate(roots)]
    if set(ids) != set(DATASET_DISPLAY_NAMES):
        raise ValueError('Figure 3 requires MalNet-Images-Tiny, CUB-200-HLT and CIFAR-100-HLT')
    counts_path = os.path.join(resource_dir, 'dataset_split_counts.json')
    counts = {}
    if os.path.isfile(counts_path):
        with open(counts_path, encoding='utf-8') as f:
            counts = json.load(f)
    for p in roots:
        key = os.path.abspath(p)
        if key not in counts:
            counts[key] = {split: _plot_split_counts(p, split) for split in ('train','val','test')}
        if set(counts[key]) != {'train','val','test'}:
            raise ValueError('Incomplete train/val/test counts: '+p)
    stage_path = os.path.join(stage_dir, 'stage_features_task5.npz')
    stage = {}
    if os.path.isfile(stage_path):
        with np.load(stage_path, allow_pickle=False) as z:
            stage = {k:z[k] for k in z.files}

    occupancy = _collect_dbscan_occupancy_data(model_dir, 6, resource_dir, occupancy_only=True)
    if occupancy['kind'] != 'occupancy' or occupancy['tasks'] != tasks:
        raise ValueError('Figure 2 requires actual sub-prototype occupancy for T0-T5 (not clustering event counts).')
    def seed_map(paths):
        out = {}
        for p in paths:
            m = re.search(r'seed[_-]?(\d+)', os.path.basename(os.path.normpath(p)), re.I)
            if not m: raise ValueError('Cannot identify R-matrix seed: '+p)
            k = int(m.group(1))
            if k in out: raise ValueError('Duplicate R-matrix seed: '+p)
            out[k] = p
        if set(out) != {42,123,2024}:
            raise ValueError('R matrices require seeds 42, 123 and 2024: '+str(paths))
        return out
    bmap, fmap = seed_map(bd), seed_map(fd)
    matrix_cache = {}
    for paths in (bmap, fmap):
        for p in paths.values():
            for level in ('fine','coarse'):
                fp = os.path.join(p, f'R_matrix_{level}_task5.npy')
                a = np.load(fp, allow_pickle=False)
                if a.shape != (6,6): raise ValueError('Expected six-task R matrix: '+fp)
                jp = os.path.splitext(fp)[0]+'.json'; src = 'unrecorded'
                if os.path.isfile(jp):
                    with open(jp, encoding='utf-8') as f: src = json.load(f).get('src','unrecorded')
                matrix_cache[fp] = (a,src)
    return dict(current=current, baseline=baseline, reports=reports, report_paths=report_paths,
                roots=roots, names=names, counts=counts, stage=stage, occupancy=occupancy,
                matrix_cache=matrix_cache, baseline_dir=baseline_dir, model_dir=model_dir,
                stage_dir=stage_dir, bd=bd, fd=fd, resource_dir=resource_dir)

def generate_paper_figures(args):
    global _PAPER_EXPERT_AB_ORDER
    _PAPER_EXPERT_AB_ORDER = args.plot_expert_ab_order
    _PAPER_WRITTEN.clear(); _PAPER_PLOT_NOTES.clear()
    out = os.path.abspath(args.plot_output_dir or os.path.join(args.save_dir,'figures_paper11'))

    if out == os.path.abspath(args.save_dir) or os.path.commonpath([out, os.path.abspath(os.path.join(args.save_dir,'plot_data'))]) == os.path.abspath(os.path.join(args.save_dir,'plot_data')):
        raise ValueError('Choose a separate figure output directory, not a native cache')
    os.makedirs(out, exist_ok=True)
    extras = [p for p in glob.glob(os.path.join(out,'fig_*.pdf')) + glob.glob(os.path.join(out,'fig_*.png'))
              if os.path.splitext(os.path.basename(p))[0] not in PAPER_FIGURE_MAP.values()]
    if extras:
        raise ValueError('Output contains figures outside the 11-figure manuscript set; choose a fresh output directory. No existing files deleted.')
    r = _load_paper_resources(args)
    current, baseline = r['current'], r['baseline']
    selected, t5, errors = _paper_apply_best(args,current,r['reports'],out)
    if errors: raise RuntimeError(str(errors))

    for d in selected:
        t = int(d['task_id']); groups = _sample_groups(d)
        if not all(mask.any() for mask in groups.values()):
            raise ValueError(f'T{t}: empty hierarchical evaluation group')
        if not np.isfinite(d['instance_w']).all() or not np.isfinite(d['dist_gate']).all() or not np.isfinite(d['class_gate']).all():
            raise ValueError(f'T{t}: invalid verified fusion/gate arrays')
    _paper_copy_search_artifacts(r['report_paths'][5],out)
    path = lambda n: os.path.join(out,PAPER_FIGURE_MAP[n])
    jobs = [
        ((2,), lambda: fig_feature_prototype_coverage_with_occupancy(r['stage_dir'],5,out,args.seed,final_data=current[-1],model_dir=r['model_dir'],max_tasks=6,offline_dir=r['resource_dir'],stage_data=r['stage'],occupancy_data=r['occupancy'])),
        ((3,), lambda: fig_dataset_longtail_multi(r['roots'],r['names'],path(3),offline_counts=r['counts'])),
        ((4,), lambda: fig_tsne_compare_saved_combined(baseline,current,path(4),args.seed)),
        ((5,), lambda: fig_confusion_compare_saved_combined(baseline[-1],current[-1],path(5))),
        ((6,7), lambda: fig_rmatrix_compare_multi_seed(r['bd'],r['fd'],5,out,matrix_cache=r['matrix_cache'])),
        ((8,), lambda: fig_pseudo_ood_validation(args.save_dir,out,selected)),
        ((9,), lambda: fig_expert_routing_evolution(selected,path(9))),
        ((10,),lambda: fig_gate_routing_evolution(selected,path(10))),
        ((11,),lambda: _paper_redraw_fine_tpe_diagnostics(args,out,r['reports'][5],t5)),
        ((12,),lambda: fig_expert_standalone_vs_full(selected,path(12))),
    ]
    failures = {}
    for ns, fn in jobs:
        try:
            print('[paper] Figure '+','.join(map(str,ns)),flush=True)
            fn()
        except Exception as exc:
            plt.close('all')
            for n in ns: failures[n] = str(exc)
            print('[paper][ERROR]',ns,exc,flush=True)
    manifest = {}
    for n,name in PAPER_FIGURE_MAP.items():
        root=path(n); notes=_PAPER_PLOT_NOTES.get(name,[])
        incomplete = [note for note in notes if ('insufficient ' in note.lower() and 'feature samples' in note.lower()) or 'paired baseline/full run missing' in note.lower() or 'no instance weights' in note.lower()]
        if incomplete: failures.setdefault(n, '; '.join(incomplete))
        ok = n not in failures and root in _PAPER_WRITTEN and all(os.path.isfile(root+ext) and os.path.getsize(root+ext)>0 for ext in ('.pdf','.png'))
        manifest[name] = dict(figure=n,status='generated' if ok else 'failed',pdf=root+'.pdf' if ok else None,png=root+'.png' if ok else None,reason=failures.get(n,'' if ok else 'No newly generated PDF/PNG pair'),diagnostic_notes=notes)
    payload=dict(scope='real_validation_only',parameter_selection='frozen_native_validation_reports',generated=sum(x['status']=='generated' for x in manifest.values()),expected=11,figures=manifest,parameters={str(t):r['reports'][t]['best_parameters'] for t in range(6)},academic_parameters={str(t):_academic_parameters(r['reports'][t]['best_parameters']) for t in range(6)},sources=dict(full_cache=args.save_dir,baseline_cache=r['baseline_dir'],stage_dir=r['stage_dir'],rmatrix_baseline=r['bd'],rmatrix_full=r['fd'],datasets=r['roots']),expert_display_map={k:_display_expert(k) for k in _paper_expert_routes()})
    with open(os.path.join(out,'figures_manifest.json'),'w',encoding='utf-8') as f: json.dump(payload,f,ensure_ascii=False,indent=2)
    print(f"[paper] {payload['generated']}/11 complete PDF+PNG figure pairs: {out}",flush=True)
    if payload['generated'] != 11: raise RuntimeError('Incomplete figure set; see figures_manifest.json')
    return payload

def main():
    """Run the configured experiment or resource-export workflow."""
    p=argparse.ArgumentParser(description='MPC-HMoE: generate all eleven manuscript figures (Fig. 2–12) from saved resources in one run.')
    p.add_argument('--config',default='')
    p.add_argument('--data_path',default=None)
    p.add_argument('--save_dir',required=True,help='Full T0-T5 plot-data and validation-report directory')
    p.add_argument('--seed',type=int,default=None)
    p.add_argument('--plot_output_dir',default='')
    p.add_argument('--plot_baseline_dir',default='')
    p.add_argument('--plot_rmatrix_baseline_dirs',default='')
    p.add_argument('--plot_rmatrix_full_dirs',default='')
    p.add_argument('--plot_stage_dir',default='')
    p.add_argument('--reuse_s3_dir',default='',help='Optional read-only Full checkpoint directory for existing bank counts')
    p.add_argument('--a_cache_dir',default='')
    p.add_argument('--plot_dataset_paths','--plot_dataset_roots',dest='plot_dataset_paths',default='')
    p.add_argument('--plot_dataset_names','--plot_dataset_display_names',dest='plot_dataset_names',default='')
    p.add_argument('--plot_expert_ab_order',choices=['cep_pep','pep_cep'],default='cep_pep')
    p.add_argument('--plot_parameters_json',default='')
    args=p.parse_args()
    cfg={}
    if args.config:
        import yaml
        with open(args.config,encoding='utf-8') as f: cfg=yaml.safe_load(f) or {}
    if args.data_path is None: args.data_path=(cfg.get('dataset') or {}).get('data_path')
    if args.seed is None: args.seed=int((cfg.get('runtime') or {}).get('seed',42))
    if not args.data_path: p.error('--data_path is required (or dataset.data_path in YAML)')
    generate_paper_figures(args)

if __name__ == "__main__":
    main()
