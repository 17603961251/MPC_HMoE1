import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

def _read_image_rgb(path):
    if _HAS_CV2:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is not None:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    im = None
    try:
        im = Image.open(path)
        im.load()
        if im.mode != 'RGB':
            im = im.convert('RGB')
        arr = np.array(im, dtype=np.uint8)
        return arr
    finally:
        if im is not None:
            try:
                im.close()
            except Exception:
                pass

def scan_hier_classes(data_path, split='train'):
    """Scan the two-level dataset hierarchy and collect class metadata."""
    split_dir = os.path.join(data_path, split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"split 目录不存在: {split_dir}")
    coarse_names = sorted([d for d in os.listdir(split_dir)
                           if os.path.isdir(os.path.join(split_dir, d))])
    if len(coarse_names) == 0:
        raise RuntimeError(f"{split_dir} 下未发现粗类目录")

    fine_names = []
    fine_to_coarse = {}
    coarse_to_fines = {}
    class_counts = {}
    fine_to_coarse_idx = {}
    fine_to_local_fine_idx = {}
    coarse_start_offsets = []

    for ci, cname in enumerate(coarse_names):
        cdir = os.path.join(split_dir, cname)
        fine_dirs = sorted([d for d in os.listdir(cdir)
                            if os.path.isdir(os.path.join(cdir, d))])
        if len(fine_dirs) == 0:
            raise RuntimeError(f"粗类 {cname} 无细类子目录")
        coarse_start_offsets.append(len(fine_names))
        coarse_to_fines[cname] = []
        for li, fname in enumerate(fine_dirs):
            key = f'{cname}/{fname}'
            fine_names.append(key)
            fine_to_coarse[key] = cname
            coarse_to_fines[cname].append(key)
            fine_to_coarse_idx[key] = ci
            fine_to_local_fine_idx[key] = li
            fdir = os.path.join(cdir, fname)
            cnt = sum(1 for x in os.listdir(fdir)
                      if x.lower().endswith(IMG_EXTS))
            class_counts[key] = cnt

    return (coarse_names, fine_names, fine_to_coarse, coarse_to_fines,
            class_counts, fine_to_coarse_idx, fine_to_local_fine_idx,
            coarse_start_offsets)

class HierImageFolder(Dataset):

    def __init__(self, data_path, split, fine_names, class_to_idx,
                 fine_to_coarse_idx, transform=None, unk_fine_map=None,
                 cache_images=False):
        self.transform = transform
        unk_fine_map = unk_fine_map or {}
        samples = []
        split_dir = os.path.join(data_path, split)
        for key in fine_names:
            parts = key.split('/')
            if len(parts) != 2:
                continue
            c, f = parts
            fdir = os.path.join(split_dir, c, f)
            if not os.path.isdir(fdir):
                continue
            if key in unk_fine_map:
                fine_idx = int(unk_fine_map[key])

                coarse_idx = int(fine_to_coarse_idx.get(key, -1))
            else:
                if key not in class_to_idx:
                    continue
                fine_idx = int(class_to_idx[key])
                coarse_idx = int(fine_to_coarse_idx[key])
            for fname in os.listdir(fdir):
                if fname.lower().endswith(IMG_EXTS):
                    samples.append(
                        (os.path.join(fdir, fname), fine_idx, coarse_idx))
        samples.sort(key=lambda x: x[0])
        self.samples = samples

        self._cache = None
        if cache_images and len(self.samples) > 0:
            self._cache = self._preload()
            self.samples = [(None, f, c) for _, f, c in self.samples]

    def _preload(self):
        cache = []
        for path, _, _ in self.samples:
            try:
                cache.append(_read_image_rgb(path))
            except Exception:
                cache.append(np.full((64, 64, 3), 128, dtype=np.uint8))
        return cache

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        _, fine, coarse = self.samples[idx]
        if self._cache is not None:
            arr = self._cache[idx]
        else:
            try:
                arr = _read_image_rgb(self.samples[idx][0])
            except Exception:
                arr = np.full((64, 64, 3), 128, dtype=np.uint8)
        img = Image.fromarray(arr)
        if self.transform is not None:
            img = self.transform(img)
        return img, fine, coarse

def _select_unknown_classes(fine_names, class_counts, num_unknown,
                            fine_to_coarse, coarse_to_fines,
                            min_unknown_coarse=2):
    if not fine_to_coarse or not coarse_to_fines:
        asc = sorted(fine_names,
                     key=lambda c: (int(class_counts.get(c, 0)), c))
        return asc[:num_unknown]

    coarse_counts = {}
    for cname, fines in coarse_to_fines.items():
        coarse_counts[cname] = sum(int(class_counts.get(f, 0))
                                   for f in fines if f in class_counts)
    coarse_asc = sorted(coarse_counts.items(),
                        key=lambda kv: (kv[1], kv[0]))

    unknown, unknown_set = [], set()
    n_full_coarse = 0
    for cname, _ in coarse_asc:
        if n_full_coarse >= min_unknown_coarse:
            break
        need = num_unknown - len(unknown)
        if need <= 0:
            break
        fines_c = list(coarse_to_fines[cname])
        if len(fines_c) <= need:
            for f in fines_c:
                if f not in unknown_set:
                    unknown.append(f)
                    unknown_set.add(f)
            n_full_coarse += 1
        else:
            sorted_f = sorted(fines_c,
                              key=lambda f: (int(class_counts.get(f, 0)), f))
            for f in sorted_f[:need]:
                unknown.append(f)
                unknown_set.add(f)
            break

    if len(unknown) < num_unknown:
        remaining = [f for f in fine_names if f not in unknown_set]
        remaining.sort(key=lambda f: (int(class_counts.get(f, 0)), f))
        for f in remaining:
            if len(unknown) >= num_unknown:
                break
            unknown.append(f)
            unknown_set.add(f)

    return unknown[:num_unknown]

def _select_unknown_classes_mixed(fine_names, class_counts, num_unknown,
                                  fine_to_coarse, coarse_to_fines,
                                  n_fully_unknown_coarse=2):
    if not fine_to_coarse or not coarse_to_fines:
        asc = sorted(fine_names,
                     key=lambda c: (int(class_counts.get(c, 0)), c))
        return asc[:num_unknown], {
            'fully_unknown_coarse': set(),
            'partial_unknown_coarse': set(),
            'partial_unknown_fine_in_coarse': {},
        }

    coarse_counts = {}
    for cname, fines in coarse_to_fines.items():
        coarse_counts[cname] = sum(int(class_counts.get(f, 0))
                                   for f in fines if f in class_counts)
    coarse_asc = sorted(coarse_counts.items(),
                        key=lambda kv: (kv[1], kv[0]))

    cid_by_name = {cname: cid
                   for cid, cname in enumerate(coarse_to_fines.keys())}

    unknown, unknown_set = [], set()
    fully_unknown_coarse = set()
    partial_unknown_coarse = set()
    partial_unknown_fine_in_coarse = {}

    if n_fully_unknown_coarse > 0:
        for cname, _ in coarse_asc[:int(n_fully_unknown_coarse)]:
            cid = cid_by_name[cname]
            for f in coarse_to_fines[cname]:
                if f not in unknown_set:
                    unknown.append(f)
                    unknown_set.add(f)
            fully_unknown_coarse.add(cid)

    if len(unknown) < num_unknown:
        remaining = [f for f in fine_names if f not in unknown_set]
        remaining.sort(key=lambda f: (int(class_counts.get(f, 0)), f))
        for f in remaining:
            if len(unknown) >= num_unknown:
                break
            unknown.append(f)
            unknown_set.add(f)

    for f in unknown:
        cname = fine_to_coarse[f]
        cid = cid_by_name[cname]
        if cid in fully_unknown_coarse:
            continue
        partial_unknown_coarse.add(cid)
        partial_unknown_fine_in_coarse.setdefault(cid, []).append(f)

    meta = {
        'fully_unknown_coarse': fully_unknown_coarse,
        'partial_unknown_coarse': partial_unknown_coarse,
        'partial_unknown_fine_in_coarse': partial_unknown_fine_in_coarse,
    }
    return unknown[:num_unknown], meta

def build_experiment_split_hier(fine_names, class_counts, exp_mode,
                                num_unknown=20, num_base=30,
                                num_incremental_tasks=5,
                                fine_to_coarse=None,
                                coarse_to_fines=None):
    """Construct hierarchical class-incremental splits."""
    asc = sorted(fine_names, key=lambda c: (int(class_counts.get(c, 0)), c))

    if exp_mode in ('open_lt_cil', 'open_lt_cls'):
        unknown = _select_unknown_classes(
            fine_names, class_counts, num_unknown,
            fine_to_coarse, coarse_to_fines, min_unknown_coarse=2)
        unknown_set = set(unknown)
        known_pool = [c for c in asc if c not in unknown_set]
    elif exp_mode == 'lt_cil':
        unknown = []
        known_pool = asc
    else:
        raise ValueError(f"未知 exp_mode: {exp_mode}")

    desc = sorted(known_pool,
                  key=lambda c: (-int(class_counts.get(c, 0)), c))
    if exp_mode == 'open_lt_cls':
        return desc, [], unknown

    base = desc[:num_base]
    rest = desc[num_base:]
    k = num_incremental_tasks
    n = len(rest)
    sizes = [n // k] * k
    for i in range(n % k):
        sizes[i] += 1
    inc, idx = [], 0
    for s in sizes:
        if s > 0:
            inc.append(rest[idx:idx + s])
            idx += s
    assert len(inc) == k, f"增量切分失败：{len(inc)} != {k}"
    return base, inc, unknown

def build_experiment_split_hier_v2(fine_names, class_counts, exp_mode,
                                   num_unknown=20, num_base=30,
                                   num_incremental_tasks=5,
                                   fine_to_coarse=None,
                                   coarse_to_fines=None,
                                   n_fully_unknown_coarse=2):
    """Construct the mixed hierarchical open-set incremental protocol."""
    asc = sorted(fine_names, key=lambda c: (int(class_counts.get(c, 0)), c))

    if exp_mode in ('open_lt_cil', 'open_lt_cls'):
        unknown, meta = _select_unknown_classes_mixed(
            fine_names, class_counts, num_unknown,
            fine_to_coarse, coarse_to_fines,
            n_fully_unknown_coarse=n_fully_unknown_coarse)
        unknown_set = set(unknown)
        known_pool = [c for c in asc if c not in unknown_set]
    elif exp_mode == 'lt_cil':
        unknown = []
        meta = {'fully_unknown_coarse': set(),
                'partial_unknown_coarse': set(),
                'partial_unknown_fine_in_coarse': {}}
        known_pool = asc
    else:
        raise ValueError(f"未知 exp_mode: {exp_mode}")

    desc = sorted(known_pool,
                  key=lambda c: (-int(class_counts.get(c, 0)), c))
    if exp_mode == 'open_lt_cls':
        return desc, [], unknown, meta

    base = desc[:num_base]
    rest = desc[num_base:]
    k = num_incremental_tasks
    n = len(rest)
    sizes = [n // k] * k
    for i in range(n % k):
        sizes[i] += 1
    inc, idx = [], 0
    for s in sizes:
        if s > 0:
            inc.append(rest[idx:idx + s])
            idx += s
    assert len(inc) == k, f"增量切分失败：{len(inc)} != {k}"
    return base, inc, unknown, meta

def save_hier_meta(save_dir, coarse_names, fine_names, fine_to_coarse,
                   coarse_to_fines, fine_to_coarse_idx,
                   fine_to_local_fine_idx, class_counts,
                   coarse_start_offsets, known_classes, class_to_idx,
                   protocol_meta=None):
    import json
    meta = {
        'coarse_names': list(coarse_names),
        'fine_names': list(fine_names),
        'fine_to_coarse': dict(fine_to_coarse),
        'coarse_to_fines': {k: list(v) for k, v in coarse_to_fines.items()},
        'fine_to_coarse_idx': dict(fine_to_coarse_idx),
        'fine_to_local_fine_idx': dict(fine_to_local_fine_idx),
        'class_counts': dict(class_counts),
        'coarse_start_offsets': list(coarse_start_offsets),
        'known_classes': list(known_classes),
        'class_to_idx': dict(class_to_idx),
    }
    if protocol_meta is not None:
        meta['protocol_meta'] = {
            'fully_unknown_coarse': sorted(list(protocol_meta.get(
                'fully_unknown_coarse', set()))),
            'partial_unknown_coarse': sorted(list(protocol_meta.get(
                'partial_unknown_coarse', set()))),
            'partial_unknown_fine_in_coarse': {
                str(k): list(v) for k, v in protocol_meta.get(
                    'partial_unknown_fine_in_coarse', {}).items()},
        }
    with open(os.path.join(save_dir, 'hier_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

class _Concat(Dataset):
    def __init__(self, a, b):
        self.a = a
        self.b = b
        self._la = len(a)

    def __len__(self):
        return self._la + len(self.b)

    def __getitem__(self, i):
        if i < self._la:
            return self.a[i]
        return self.b[i - self._la]

_MEAN = [0.5071, 0.4867, 0.4408]
_STD = [0.2675, 0.2565, 0.2761]

def get_transforms(img_size, is_train, fast_aug=True):
    if is_train:
        ops = []
        if img_size > 64:
            ops.append(transforms.Resize((img_size, img_size)))
        ops.append(transforms.RandomCrop(img_size, padding=4))
        ops.append(transforms.RandomHorizontalFlip())
        if not fast_aug:
            ops.append(transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0))
        ops.append(transforms.ToTensor())
        ops.append(transforms.Normalize(mean=_MEAN, std=_STD))
        return transforms.Compose(ops)
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=_MEAN, std=_STD),
    ])

def _make_worker_init_fn(base_seed):
    def _worker_init(worker_id):

        s = int(torch.initial_seed())
        random.seed(s)
        np.random.seed(s % (2 ** 32))
        torch.manual_seed(s)
    return _worker_init

def build_loader(ds, bs, shuffle, nw, drop_last=False, seed=42,
                 prefetch_factor=4, persistent=True, pin_memory=True,
                 worker_init_fn=None, generator=None):
    """Build a reproducibly seeded data loader."""
    if nw < 0:
        raise ValueError(f'num_workers 必须 >= 0，收到 {nw}')

    if generator is not None:
        g = generator
    elif seed is not None:
        g = torch.Generator()
        g.manual_seed(int(seed))
    else:
        g = None

    if nw > 0:
        if worker_init_fn is not None:
            w_init = worker_init_fn
        elif seed is not None:
            w_init = _make_worker_init_fn(int(seed))
        else:

            def _fallback_init(worker_id):
                s = int(torch.initial_seed())
                random.seed(s)
                np.random.seed(s % (2 ** 32))
                torch.manual_seed(s)
            w_init = _fallback_init
    else:
        w_init = None

    kwargs = dict(
        batch_size=bs,
        shuffle=shuffle,
        num_workers=nw,
        pin_memory=pin_memory,
        drop_last=drop_last,
        worker_init_fn=w_init,
    )

    if g is not None:
        kwargs['generator'] = g

    if nw > 0:
        kwargs['persistent_workers'] = bool(persistent)
        kwargs['prefetch_factor'] = int(prefetch_factor)

    return DataLoader(ds, **kwargs)
