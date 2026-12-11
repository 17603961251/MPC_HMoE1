import os
import sys
import ssl
import json
import pickle
import tarfile
import shutil
import subprocess
import urllib.request
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

SEED          = 42
DATA_ROOT     = '/root/autodl-tmp/datasets/cifar100'

ARCHIVE_URL   = 'https://dataset.bj.bcebos.com/cifar/cifar-100-python.tar.gz'

ARCHIVE_NAME  = 'cifar-100-python.tar.gz'
PKL_DIRNAME   = 'cifar-100-python'

EXPECTED_MIN_BYTES = 160 * 1024 * 1024

RHO_OUTER     = 100
RHO_INNER     = 10
VAL_PER_CLASS = 50

EXPORT_ROOT = '/root/autodl-tmp/datasets/cifar100_seed42_lt_images'

OUT_DIR = (f'cifar100-HLT-bi'
           f'-rho{RHO_OUTER}x{RHO_INNER}'
           f'-val{VAL_PER_CLASS}'
           f'-seed{SEED}')

np.random.seed(SEED)

def enable_autodl_turbo(path='/etc/network_turbo'):
    if not os.path.isfile(path):
        print('[turbo] /etc/network_turbo not found, skip.')
        return False
    try:
        out = subprocess.check_output(
            ['bash', '-c', f'source {path} >/dev/null 2>&1 && env'],
            text=True,
        )
    except subprocess.CalledProcessError as e:
        print(f'[turbo] failed to source: {e}')
        return False

    wanted = {'http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY',
              'no_proxy', 'NO_PROXY', 'all_proxy', 'ALL_PROXY'}
    got = {}
    for line in out.splitlines():
        if '=' not in line:
            continue
        k, v = line.split('=', 1)
        if k in wanted:
            os.environ[k] = v
            got[k] = v

    if got:
        print('[turbo] AutoDL network turbo enabled.')
        for k, v in got.items():
            print(f'        {k} = {v}')
        return True
    print('[turbo] no proxy variables found.')
    return False

def _have_wget():
    return shutil.which('wget') is not None

def download_with_resume(url, dst_dir, fname):
    dst = os.path.join(dst_dir, fname)
    os.makedirs(dst_dir, exist_ok=True)

    if _have_wget():
        print(f'[download] wget -c -> {dst}')
        cmd = [
            'wget',
            '-c',
            '-O', dst,
            '--no-check-certificate',
            '--no-proxy',
            '--tries=10',
            '--timeout=30',
            '--read-timeout=60',
            '--waitretry=3',
            '--progress=dot:giga',
            url,
        ]
        ret = subprocess.run(cmd, check=False).returncode
        if ret != 0:
            print(f'[download] wget exited with code {ret}')
    else:
        print('[download] wget not found, using urllib.')
        _urllib_resume(url, dst)
    return dst

def _urllib_resume(url, dst):
    pos = os.path.getsize(dst) if os.path.isfile(dst) else 0
    req = urllib.request.Request(url)
    if pos > 0:
        req.add_header('Range', f'bytes={pos}-')
    ctx = ssl._create_unverified_context()
    with urllib.request.urlopen(req, context=ctx) as r, \
            open(dst, 'ab' if pos else 'wb') as f:
        if pos > 0 and r.status != 206:
            print('[download] server does not support Range, restarting.')
            f.seek(0); f.truncate()
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)

def archive_looks_complete(path):
    if not os.path.isfile(path):
        return False, 'file does not exist'
    size = os.path.getsize(path)
    if size < EXPECTED_MIN_BYTES:
        return False, f'size {size} bytes < min {EXPECTED_MIN_BYTES}'
    try:
        with tarfile.open(path, 'r:gz') as tar:
            for _ in tar:
                pass
    except (EOFError, tarfile.ReadError, OSError) as e:
        return False, f'gzip/tar read failed: {e}'
    return True, f'ok ({size} bytes)'

def ensure_cifar100(data_root, url, fname):
    pkl_dir = os.path.join(data_root, PKL_DIRNAME)
    meta_fp = os.path.join(pkl_dir, 'meta')
    if os.path.isfile(meta_fp):
        print(f'[datas] reuse existing {pkl_dir}')
        return pkl_dir

    os.makedirs(data_root, exist_ok=True)
    tar_fp = os.path.join(data_root, fname)

    for f in os.listdir(data_root):
        if f.startswith(ARCHIVE_NAME) and f != fname:
            bad = os.path.join(data_root, f)
            print(f'[clean] removing leftover file: {bad}')
            try:
                os.remove(bad)
            except OSError:
                pass

    ok, reason = archive_looks_complete(tar_fp)
    if not ok:
        print(f'[datas] archive not usable ({reason}), (re)downloading...')
        download_with_resume(url, data_root, fname)
        ok, reason = archive_looks_complete(tar_fp)
        if not ok:
            print('\n[ERROR] Download still incomplete/corrupted.')
            print(f'        path  : {tar_fp}')
            print(f'        reason: {reason}')
            print('        Tip   : 可手动下载后放到该目录：')
            print('              https://dataset.bj.bcebos.com/cifar/cifar-100-python.tar.gz')
            sys.exit(1)
    print(f'[datas] archive verified: {reason}')

    print(f'[datas] extracting -> {data_root}')
    with tarfile.open(tar_fp, 'r:gz') as tar:
        try:
            tar.extractall(data_root, filter='datas')
        except TypeError:
            tar.extractall(data_root)

    if not os.path.isfile(meta_fp):
        raise RuntimeError(f'Extraction finished but {meta_fp} is missing.')
    print('[datas] ready.')
    return pkl_dir

enable_autodl_turbo()
PKL_DIR = ensure_cifar100(DATA_ROOT, ARCHIVE_URL, ARCHIVE_NAME)
print('PKL dir:', PKL_DIR)
print('Files  :', sorted(os.listdir(PKL_DIR)))

def load_split(pkl_dir, split):
    with open(os.path.join(pkl_dir, split), 'rb') as f:
        d = pickle.load(f, encoding='bytes')
    return (np.asarray(d[b'datas'],          dtype=np.uint8),
            np.asarray(d[b'fine_labels'],   dtype=np.int64),
            np.asarray(d[b'coarse_labels'], dtype=np.int64))

with open(os.path.join(PKL_DIR, 'meta'), 'rb') as f:
    meta = pickle.load(f, encoding='bytes')
COARSE_NAMES = [n.decode() for n in meta[b'coarse_label_names']]
FINE_NAMES   = [n.decode() for n in meta[b'fine_label_names']]

train_data, train_fine, train_coarse = load_split(PKL_DIR, 'train')
test_data,  test_fine,  test_coarse  = load_split(PKL_DIR, 'test')

print(f'[load] train={len(train_fine)}  test={len(test_fine)}')

fine_to_coarse = np.full(100, -1, dtype=np.int64)
for c in range(100):
    vals = np.unique(train_coarse[train_fine == c])
    if len(vals) != 1:
        raise RuntimeError(
            f'fine class {c} ({FINE_NAMES[c]}) maps to '
            f'{len(vals)} coarse classes: {vals}'
        )
    fine_to_coarse[c] = int(vals[0])

for c in range(100):
    vals = np.unique(test_coarse[test_fine == c])
    if len(vals) != 1 or int(vals[0]) != fine_to_coarse[c]:
        raise RuntimeError(
            f'test split disagrees with train for fine class {c}: {vals}'
        )

super_to_fine = {s: [] for s in range(20)}
for c in range(100):
    super_to_fine[fine_to_coarse[c]].append(c)
assert all(len(v) == 5 for v in super_to_fine.values()), \
    'each superclass must have exactly 5 fine classes'

print('[verify] official hierarchy OK: 20 superclasses x 5 fine classes')

val_idx, pool_idx = [], []
for c in range(100):
    idx = np.where(train_fine == c)[0]
    np.random.shuffle(idx)
    val_idx.extend(idx[:VAL_PER_CLASS])
    pool_idx.extend(idx[VAL_PER_CLASS:])
val_idx  = np.array(sorted(val_idx),  dtype=np.int64)
pool_idx = np.array(sorted(pool_idx), dtype=np.int64)

pool_fine   = train_fine[pool_idx]
pool_coarse = train_coarse[pool_idx]
print(f'[split] val={len(val_idx)}  pool={len(pool_idx)}')

NUM_SUPER, PER_SUPER = 20, 5

N_MAX_SUPER  = (500 - VAL_PER_CLASS) * PER_SUPER
lam_outer    = RHO_OUTER ** (-1.0 / (NUM_SUPER - 1))
super_budget = np.array(
    [int(N_MAX_SUPER * lam_outer ** j) for j in range(NUM_SUPER)],
    dtype=np.int64,
)

lam_inner   = RHO_INNER ** (-1.0 / (PER_SUPER - 1))
fine_budget = np.zeros(100, dtype=np.int64)
for s in range(NUM_SUPER):
    fine_ids = super_to_fine[s]
    B        = int(super_budget[s])
    raw      = lam_inner ** np.arange(PER_SUPER)
    raw      = raw / raw.sum() * B
    alloc    = np.floor(raw).astype(np.int64)
    alloc[: B - alloc.sum()] += 1
    alloc    = np.maximum(alloc, 1)
    for k, c in enumerate(fine_ids):
        fine_budget[c] = alloc[k]

train_idx = []
for c in range(100):
    idx = pool_idx[pool_fine == c]
    n   = int(min(fine_budget[c], len(idx)))
    train_idx.extend(np.random.choice(idx, n, replace=False))
train_idx = np.array(sorted(train_idx), dtype=np.int64)

test_idx = np.arange(len(test_fine), dtype=np.int64)

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD  = (0.2675, 0.2565, 0.2761)

train_tf = T.Compose([
    T.RandomCrop(32, padding=4),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(CIFAR100_MEAN, CIFAR100_STD),
])
eval_tf = T.Compose([
    T.ToTensor(),
    T.Normalize(CIFAR100_MEAN, CIFAR100_STD),
])

class CIFAR100Arrays(Dataset):
    def __init__(self, data, fine, coarse, indices, transform=None):
        self.data      = data
        self.fine      = fine
        self.coarse    = coarse
        self.indices   = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j   = self.indices[i]
        img = self.data[j].reshape(3, 32, 32).transpose(1, 2, 0)
        img = Image.fromarray(img)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.fine[j]), int(self.coarse[j])

train_set = CIFAR100Arrays(train_data, train_fine, train_coarse,
                           train_idx, train_tf)
val_set   = CIFAR100Arrays(train_data, train_fine, train_coarse,
                           val_idx,   eval_tf)
test_set  = CIFAR100Arrays(test_data,  test_fine,  test_coarse,
                           test_idx,  eval_tf)

def summarize(fine, coarse, idx):
    f = np.bincount(fine[idx],   minlength=100)
    s = np.bincount(coarse[idx], minlength=20)
    return f, s

f_tr, s_tr = summarize(train_fine, train_coarse, train_idx)
f_va, s_va = summarize(train_fine, train_coarse, val_idx)
f_te, s_te = summarize(test_fine, test_coarse,  test_idx)

print('\n[stats]')
print(f'  train n={len(train_idx):6d}  '
      f'fine max/min={f_tr.max()}/{f_tr.min()}  '
      f'super max/min={s_tr.max()}/{s_tr.min()}')
print(f'  val   n={len(val_idx):6d}  '
      f'fine max/min={f_va.max()}/{f_va.min()}  '
      f'super max/min={s_va.max()}/{s_va.min()}')
print(f'  test  n={len(test_idx):6d}  '
      f'fine max/min={f_te.max()}/{f_te.min()}  '
      f'super max/min={s_te.max()}/{s_te.min()}')
print('  super counts (train):', s_tr.tolist())

os.makedirs(OUT_DIR, exist_ok=True)

np.save(os.path.join(OUT_DIR, 'train_indices.npy'), train_idx)
np.save(os.path.join(OUT_DIR, 'val_indices.npy'),   val_idx)
np.save(os.path.join(OUT_DIR, 'test_indices.npy'),  test_idx)

config = {
    'dataset'      : 'CIFAR-100',
    'label_source' : 'official fine_labels & coarse_labels '
                     'from cifar-100-python pickle',
    'seed'         : SEED,
    'strategy'     : 'bi-level hierarchical long-tailed',
    'rho_outer'    : RHO_OUTER,
    'rho_inner'    : RHO_INNER,
    'val_per_class': VAL_PER_CLASS,
    'archive_url'  : ARCHIVE_URL,
    'coarse_names' : COARSE_NAMES,
    'fine_names'   : FINE_NAMES,
    'fine_to_coarse': fine_to_coarse.tolist(),
    'super_to_fine' : {str(k): v for k, v in super_to_fine.items()},
}
with open(os.path.join(OUT_DIR, 'config.json'), 'w') as f:
    json.dump(config, f, indent=2)

stats = {
    'train_fine_count' : f_tr.tolist(),
    'train_super_count': s_tr.tolist(),
    'val_fine_count'   : f_va.tolist(),
    'val_super_count'  : s_va.tolist(),
    'test_fine_count'  : f_te.tolist(),
    'test_super_count' : s_te.tolist(),
}
with open(os.path.join(OUT_DIR, 'stats.json'), 'w') as f:
    json.dump(stats, f, indent=2)

print(f'\n[save] {OUT_DIR}/')

def export_to_folder(data, fine, coarse, indices, out_root,
                     coarse_names, fine_names, fine_to_coarse_arr):

    for s in range(20):
        os.makedirs(os.path.join(out_root, coarse_names[s]), exist_ok=True)

    for c in range(100):
        s = int(fine_to_coarse_arr[c])
        os.makedirs(
            os.path.join(out_root, coarse_names[s], fine_names[c]),
            exist_ok=True
        )

    for k, j in enumerate(indices):
        img = data[j].reshape(3, 32, 32).transpose(1, 2, 0)
        s = int(fine_to_coarse_arr[fine[j]])
        cls_path = os.path.join(
            out_root, coarse_names[s], fine_names[fine[j]]
        )
        Image.fromarray(img).save(
            os.path.join(cls_path, f'{j:06d}.png')
        )
        if k % 2000 == 0:
            print(f'  exported {k}/{len(indices)}')

if __name__ == '__main__':

    from torch.utils.data import DataLoader
    dl = DataLoader(train_set, batch_size=8, shuffle=True, num_workers=0)
    imgs, fine, coarse = next(iter(dl))
    print('\n[sanity] imgs  :', tuple(imgs.shape), imgs.dtype)
    print('[sanity] fine  :', fine.tolist())
    print('[sanity] coarse:', coarse.tolist())

    if os.path.exists(EXPORT_ROOT):
        print(f'[export] removing existing {EXPORT_ROOT}')
        shutil.rmtree(EXPORT_ROOT)

    print('\n[export] exporting two-level hierarchy...')
    export_to_folder(train_data, train_fine, train_coarse, train_idx,
                     os.path.join(EXPORT_ROOT, 'train'),
                     COARSE_NAMES, FINE_NAMES, fine_to_coarse)
    export_to_folder(train_data, train_fine, train_coarse, val_idx,
                     os.path.join(EXPORT_ROOT, 'val'),
                     COARSE_NAMES, FINE_NAMES, fine_to_coarse)
    export_to_folder(test_data, test_fine, test_coarse, test_idx,
                     os.path.join(EXPORT_ROOT, 'test'),
                     COARSE_NAMES, FINE_NAMES, fine_to_coarse)
    print(f'[export] done -> {EXPORT_ROOT}')

    fine_to_coarse_names = {
        FINE_NAMES[c]: COARSE_NAMES[int(fine_to_coarse[c])]
        for c in range(100)
    }
    with open(os.path.join(EXPORT_ROOT, 'fine_to_coarse.json'), 'w') as f:
        json.dump(fine_to_coarse_names, f, indent=2, ensure_ascii=False)
    print('[export] fine_to_coarse.json saved')

    print('\n[export] directory preview:')
    for split in ('train', 'val', 'test'):
        split_dir = os.path.join(EXPORT_ROOT, split)
        n_coarse = len([d for d in os.listdir(split_dir)
                        if os.path.isdir(os.path.join(split_dir, d))])
        first = sorted(os.listdir(split_dir))[0]
        n_fine = len([d for d in os.listdir(os.path.join(split_dir, first))
                      if os.path.isdir(os.path.join(split_dir, first, d))])
        print(f'  {split:5s}: {n_coarse} coarse × ~{n_fine} fine')
