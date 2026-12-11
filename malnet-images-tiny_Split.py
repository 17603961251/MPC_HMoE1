import os
import sys
import shutil
import zipfile
import tarfile
import kagglehub

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DATASET_ROOT = r"D:\MyAI\Model\malnet-images-tiny"

KAGGLE_DATASET = "huytrnhgia/malnet-tiny"

TRAIN_SPLIT = "train"
VAL_SPLIT   = "val"
TEST_SPLIT  = "test"
SPLITS = [TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT]

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

ENABLE_SHOW_STATS      = True
ENABLE_DELETE_MISMATCH = True
DRY_RUN                = False

def is_image(fname):
    return os.path.splitext(fname)[1].lower() in IMG_EXTS

def has_splits(root):
    return all(os.path.isdir(os.path.join(root, s)) for s in SPLITS)

def find_split_root(root):
    if has_splits(root):
        return root
    for dirpath, dirnames, _ in os.walk(root):
        if has_splits(dirpath):
            return dirpath
    return None

def extract_archives(src_dir, dst_dir):
    archives = []
    for dirpath, _, files in os.walk(src_dir):
        for f in files:
            if f.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2")):
                archives.append(os.path.join(dirpath, f))
    if not archives:
        print("[解压] 未发现压缩包")
        return

    os.makedirs(dst_dir, exist_ok=True)
    for arc in archives:
        print(f"[解压] {arc} -> {dst_dir}")
        try:
            if arc.lower().endswith(".zip"):
                with zipfile.ZipFile(arc, "r") as z:
                    z.extractall(dst_dir)
            else:
                with tarfile.open(arc, "r:*") as t:
                    t.extractall(dst_dir)
        except Exception as e:
            print(f"[解压失败] {arc}: {e}")

def locate_and_prepare_dataset(cache_path, target_root):
    if has_splits(target_root):
        print(f"[准备] {target_root} 已存在 train/val/test，跳过下载/解压整理")
        return target_root

    src = find_split_root(cache_path)
    if src:
        print(f"[准备] 缓存目录中发现数据集: {src}")
        _copy_tree(src, target_root)
        return target_root

    extract_tmp = os.path.join(os.path.dirname(target_root), "_extract_tmp")
    if os.path.isdir(extract_tmp):
        shutil.rmtree(extract_tmp)
    extract_archives(cache_path, extract_tmp)

    src = find_split_root(extract_tmp) if os.path.isdir(extract_tmp) else None
    if src:
        print(f"[准备] 解压后找到数据集: {src}")
        _copy_tree(src, target_root)
        if os.path.isdir(extract_tmp):
            shutil.rmtree(extract_tmp, ignore_errors=True)
        return target_root

    print("[错误] 未能定位到包含 train/val/test 的目录。")
    print(f"       请手动检查: {cache_path}")
    return None

def _copy_tree(src, dst):
    if os.path.abspath(src) == os.path.abspath(dst):
        print(f"[拷贝] 源与目标相同，跳过: {src}")
        return
    os.makedirs(dst, exist_ok=True)
    print(f"[拷贝] {src} -> {dst}")
    for item in os.listdir(src):
        s = os.path.join(src, item)
        d = os.path.join(dst, item)
        if os.path.isdir(s):
            shutil.copytree(s, d, dirs_exist_ok=True)
        else:
            shutil.copy2(s, d)

def scan_dataset(root, splits):
    data = {}
    for split in splits:
        split_path = os.path.join(root, split)
        split_data = {}
        if not os.path.isdir(split_path):
            print(f"[警告] 缺失目录: {split_path}")
            data[split] = split_data
            continue
        for coarse in sorted(os.listdir(split_path)):
            coarse_path = os.path.join(split_path, coarse)
            if not os.path.isdir(coarse_path):
                continue
            split_data[coarse] = {}
            for fine in sorted(os.listdir(coarse_path)):
                fine_path = os.path.join(coarse_path, fine)
                if not os.path.isdir(fine_path):
                    continue
                split_data[coarse][fine] = [
                    f for f in sorted(os.listdir(fine_path)) if is_image(f)
                ]
        data[split] = split_data
    return data

def show_stats(data, title="数据集统计"):
    print(f"\n{'='*70}\n{title}\n{'='*70}")
    for split, split_data in data.items():
        total_img, total_fine = 0, 0
        print(f"\n[{split}]")
        for coarse in sorted(split_data.keys()):
            fines = split_data[coarse]
            c_total = sum(len(v) for v in fines.values())
            total_img += c_total
            total_fine += len(fines)
            print(f"  ├─ 粗类 {coarse}: {len(fines)} 个细类, {c_total} 张图")
            for fine in sorted(fines.keys()):
                print(f"  │    └─ {fine}: {len(fines[fine])} 张")
        print(f"  └─ 合计: {len(split_data)} 粗类, {total_fine} 细类, {total_img} 张图")

def find_common_pairs(data):
    sets = []
    for split, split_data in data.items():
        s = set()
        for coarse, fines in split_data.items():
            for fine in fines:
                s.add((coarse, fine))
        sets.append(s)
    return set.intersection(*sets) if sets else set()

def report_mismatch(data, common):
    print(f"\n{'='*70}\n不匹配的细类 (将被删除)\n{'='*70}")
    any_mis = False
    for split, split_data in data.items():
        missing = []
        for coarse, fines in split_data.items():
            for fine in fines:
                if (coarse, fine) not in common:
                    missing.append((coarse, fine, len(fines[fine])))
        if missing:
            any_mis = True
            print(f"\n[{split}] 需要删除 {len(missing)} 个细类:")
            for c, f, n in missing:
                print(f"  - {c}/{f}: {n} 张")
        else:
            print(f"\n[{split}] ✓ 无不匹配细类")
    if not any_mis:
        print("\n所有 split 层次已对应。")

def delete_pairs(root, data, pairs_to_drop, splits, dry_run=True, tag="不匹配"):
    print(f"\n{'='*70}\n删除 {tag} 细类 {'(DRY RUN)' if dry_run else ''}\n{'='*70}")
    for split in splits:
        split_data = data.get(split, {})
        for coarse in list(split_data.keys()):
            for fine in list(split_data[coarse].keys()):
                if (coarse, fine) in pairs_to_drop:
                    path = os.path.join(root, split, coarse, fine)
                    n = len(split_data[coarse][fine])
                    print(f"[删除] {split}/{coarse}/{fine}  ({n} 张)")
                    if not dry_run and os.path.exists(path):
                        shutil.rmtree(path)
                    del split_data[coarse][fine]
            coarse_path = os.path.join(root, split, coarse)
            if not dry_run and os.path.isdir(coarse_path):
                remain = [d for d in os.listdir(coarse_path)
                          if os.path.isdir(os.path.join(coarse_path, d))]
                if not remain:
                    print(f"[删除空粗类] {coarse_path}")
                    shutil.rmtree(coarse_path)

def main():
    """Run the configured experiment or resource-export workflow."""
    print(f"目标数据集目录: {DATASET_ROOT}")
    print(f"Kaggle 数据集: {KAGGLE_DATASET}")
    print(f"Split: train={TRAIN_SPLIT}, val={VAL_SPLIT}, test={TEST_SPLIT}")
    print(f"开关: STATS={ENABLE_SHOW_STATS}, DEL_MISMATCH={ENABLE_DELETE_MISMATCH}, "
          f"DRY_RUN={DRY_RUN}")

    print(f"\n{'='*70}\n下载数据集\n{'='*70}")
    cache_path = kagglehub.dataset_download(KAGGLE_DATASET)
    print(f"下载到缓存: {cache_path}")

    root = locate_and_prepare_dataset(cache_path, DATASET_ROOT)
    if root is None:
        print("[终止] 数据集未就绪。")
        return

    data = scan_dataset(root, SPLITS)
    if ENABLE_SHOW_STATS:
        show_stats(data, "【处理前】数据集统计")

    common = find_common_pairs(data)
    print(f"\n>>> 三个 split 共有 (粗类/细类) 数量: {len(common)}")
    report_mismatch(data, common)

    if ENABLE_DELETE_MISMATCH and common:
        mismatch = set()
        for split, split_data in data.items():
            for coarse, fines in split_data.items():
                for fine in fines:
                    if (coarse, fine) not in common:
                        mismatch.add((coarse, fine))
        if mismatch:
            delete_pairs(root, data, mismatch, SPLITS,
                         dry_run=DRY_RUN, tag="不匹配")
            if ENABLE_SHOW_STATS:
                show_stats(data, "【删除不匹配细类后】数据集统计")
        else:
            print("\n>>> 没有不匹配细类，无需删除。")

    print(f"\n{'='*70}\n完成！"
          f"{'  （DRY_RUN=True，未修改文件；确认后改 False 再跑）' if DRY_RUN else ''}\n{'='*70}")

if __name__ == "__main__":
    main()
