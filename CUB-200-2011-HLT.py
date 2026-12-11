import os
import json
import random
import shutil
import urllib.request
import tarfile
from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image

DATA_ROOT = Path("./data")
OUTPUT_DIR = DATA_ROOT / "CUB-Order-Family-HLT-128"
TAR_PATH = DATA_ROOT / "CUB_200_2011.tgz"

URLS = [
    "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1",
    "https://huggingface.co/datasets/galilai-group/cub200/resolve/main/CUB_200_2011.tgz",
]

BASE_RAW = "https://raw.githubusercontent.com/cvjena/semantic-embeddings/739954f4bda0152883f5b80e2780f715538579d3/CUB-Hierarchy"
FILES = {
    "hierarchy": f"{BASE_RAW}/hierarchy_wikispecies.txt",
    "classes_sci": f"{BASE_RAW}/classes_wikispecies.txt",
}
LOCAL_PATHS = {
    "hierarchy": DATA_ROOT / "hierarchy_wikispecies.txt",
    "classes_sci": DATA_ROOT / "classes_wikispecies.txt",
}

IMG_SIZE = 128

VAL_RATIO = 0.10
TEST_RATIO = 0.10
MIN_VAL_PER_FAMILY = 5
MIN_TEST_PER_FAMILY = 5
MAX_VAL_PER_FAMILY = 80
MAX_TEST_PER_FAMILY = 80

MIN_TRAIN_PER_FAMILY = 5
MAX_TRAIN_PER_FAMILY = 1800
RHO = 200
SEED = 42

random.seed(SEED)
DATA_ROOT.mkdir(parents=True, exist_ok=True)

def download_with_progress(url, dst, retries=3):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/120.0.0.0 Safari/537.36"
    }
    for attempt in range(1, retries + 1):
        try:
            print(f"[下载] 尝试 {attempt}/{retries}: {url}")
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r, open(dst, 'wb') as f:
                total = int(r.headers.get('content-length', 0))
                downloaded = 0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = min(100, int(downloaded * 100 / total))
                        print(f"\r下载进度: {pct}%", end="")
            print("\n下载完成。")
            return True
        except Exception as e:
            print(f"\n[失败] {e}")
            if os.path.exists(dst):
                os.remove(dst)
    return False

def ensure_download():
    if TAR_PATH.exists() and TAR_PATH.stat().st_size > 1_000_000_000:
        print(f"压缩包已存在，跳过下载: {TAR_PATH}")
        return
    for url in URLS:
        if download_with_progress(url, TAR_PATH):
            return
    raise RuntimeError("所有下载源均失败。请手动下载 CUB_200_2011.tgz 放入 ./data/ 目录。")

def ensure_hierarchy():
    for key, url in FILES.items():
        path = LOCAL_PATHS[key]
        if path.exists():
            continue
        print(f"下载 {key} ...")
        urllib.request.urlretrieve(url, path)
        print(f"{key} 下载完成。")

def extract():
    extract_dir = DATA_ROOT / "CUB_200_2011"
    if extract_dir.exists() and (extract_dir / "classes.txt").exists():
        print("已解压，跳过。")
        return extract_dir
    print("正在解压...")
    with tarfile.open(TAR_PATH, "r:gz") as tar:
        tar.extractall(DATA_ROOT)
    print("解压完成。")
    return extract_dir

def _norm(s):
    import re
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"[^A-Za-z\s]", "", s)
    parts = s.split()
    return " ".join(parts[:2]) if len(parts) >= 2 else s

def parse_hierarchy(classes_path, hierarchy_path, sci_classes_path):
    id_to_eng = {}
    with open(classes_path, "r") as f:
        for line in f:
            cid, name = line.strip().split(" ", 1)
            id_to_eng[int(cid)] = name.replace("_", " ")

    id_to_sci = {}
    with open(sci_classes_path, "r") as f:
        for line in f:
            cid, name = line.strip().split(" ", 1)
            id_to_sci[int(cid)] = name.strip()

    sci_to_hier = {}
    genus_to_hier = {}
    stack = []

    with open(hierarchy_path, "r") as f:
        for line in f:
            raw = line.rstrip("\n")
            if not raw.strip():
                continue
            orig = raw.lstrip("- ")
            node = orig.rstrip(" ?")
            pos = node.find("(")
            if pos > 0:
                node = node[:pos - 1]

            level = max(0, len(raw) - len(orig) - 1)
            if level % 2 != 0:
                continue
            level //= 2

            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, node))

            parts = node.split()

            if len(parts) == 2 and parts[0][0].isupper():
                order, family = None, None
                for _, name in reversed(stack[:-1]):
                    if family is None and name.endswith("idae"):
                        family = name
                    if order is None and name.endswith("iformes"):
                        order = name
                if order and family:
                    sci_to_hier[node] = (order, family)
                    genus_to_hier[parts[0]] = (order, family)

            elif len(parts) == 1 and node[0].isupper() and node != "Aves":
                order, family = None, None
                for _, name in reversed(stack[:-1]):
                    if family is None and name.endswith("idae"):
                        family = name
                    if order is None and name.endswith("iformes"):
                        order = name
                if order and family:
                    genus_to_hier[node] = (order, family)

    sci_norm_index = {_norm(k): v for k, v in sci_to_hier.items()}

    eng_to_hier = {}
    unresolved = []
    for cid, eng in id_to_eng.items():
        sci = id_to_sci.get(cid, "")
        if not sci:
            unresolved.append((cid, eng, sci, "no_sci_name"))
            continue
        pair = sci_to_hier.get(sci) or sci_norm_index.get(_norm(sci))
        if pair:
            eng_to_hier[eng] = pair
            continue
        parts = sci.split()
        if len(parts) == 1:
            pair = genus_to_hier.get(sci)
            if pair:
                eng_to_hier[eng] = pair
                continue
        pair = genus_to_hier.get(parts[0])
        if pair:
            eng_to_hier[eng] = pair
            continue
        unresolved.append((cid, eng, sci, "not_found"))

    manual_fix = {
        "Fregata": ("Suliformes", "Fregatidae"),
        "Chordeiles": ("Caprimulgiformes", "Caprimulgidae"),
        "Sayornis": ("Passeriformes", "Tyrannidae"),
        "Geococcyx": ("Cuculiformes", "Cuculidae"),
    }
    for cid, sci in id_to_sci.items():
        if sci in manual_fix and sci not in sci_to_hier:
            eng_name = id_to_eng.get(cid)
            if eng_name and eng_name not in eng_to_hier:
                eng_to_hier[eng_name] = manual_fix[sci]

    if unresolved:
        print(f"\n[警告] {len(unresolved)} 个物种未能解析：")
        for cid, eng, sci, reason in unresolved:
            print(f"  class_id={cid:3d} | {eng:45s} | sci={sci:35s} | {reason}")

    return eng_to_hier

def load_metadata(cub_root):
    id2path = {}
    with open(cub_root / "images.txt", "r") as f:
        for line in f:
            i, p = line.strip().split()
            id2path[int(i)] = p
    id2label = {}
    with open(cub_root / "image_class_labels.txt", "r") as f:
        for line in f:
            i, l = line.strip().split()
            id2label[int(i)] = int(l)
    id2class = {}
    with open(cub_root / "classes.txt", "r") as f:
        for line in f:
            cid, name = line.strip().split(" ", 1)
            id2class[int(cid)] = name.replace("_", " ")
    return id2path, id2label, id2class

def split_families(all_pool):
    train_pool, val_pool, test_pool = {}, {}, {}
    for fam, imgs in all_pool.items():
        imgs = list(imgs)
        random.shuffle(imgs)
        n = len(imgs)
        n_val = min(MAX_VAL_PER_FAMILY, max(MIN_VAL_PER_FAMILY, int(n * VAL_RATIO)))
        n_test = min(MAX_TEST_PER_FAMILY, max(MIN_TEST_PER_FAMILY, int(n * TEST_RATIO)))
        if n_val + n_test >= n:
            n_val = max(1, n // 4)
            n_test = max(1, n // 4)
        val_pool[fam] = imgs[:n_val]
        test_pool[fam] = imgs[n_val:n_val + n_test]
        train_pool[fam] = imgs[n_val + n_test:]
    return train_pool, val_pool, test_pool

def family_longtail_sampling(train_pool):
    families = sorted(train_pool.keys(), key=lambda f: (-len(train_pool[f]), f))
    C = len(families)
    N_max = min(MAX_TRAIN_PER_FAMILY, max(len(v) for v in train_pool.values()))
    budget = {}
    for rank, fam in enumerate(families):
        target = N_max * (RHO ** (-rank / (C - 1))) if C > 1 else N_max
        n = int(round(target))
        n = max(MIN_TRAIN_PER_FAMILY, min(n, len(train_pool[fam])))
        budget[fam] = n
    return budget

def export_split(pool, fine_to_coarse, split_name,
                 budget=None, fixed_per=None, is_train=False):
    out_root = OUTPUT_DIR / split_name
    for fam, order in fine_to_coarse.items():
        dst = out_root / order / fam
        dst.mkdir(parents=True, exist_ok=True)

        imgs = pool.get(fam, [])
        if not imgs:
            continue
        random.shuffle(imgs)

        n = min(budget.get(fam, 0), len(imgs)) if is_train \
            else min(fixed_per, len(imgs))

        for p in imgs[:n]:
            src_path = Path(p)
            dst_path = dst / src_path.name

            try:
                with Image.open(src_path) as img:

                    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
                    img.save(dst_path, quality=95)
            except Exception as e:
                print(f"[警告] 处理图像失败 {src_path}: {e}")

def main():
    """Run the configured experiment or resource-export workflow."""
    print("========== 1. 准备数据 ==========")
    ensure_download()
    ensure_hierarchy()
    cub_root = extract()

    print("\n========== 2. 解析 Order → Family ==========")
    eng_to_hier = parse_hierarchy(
        cub_root / "classes.txt",
        LOCAL_PATHS["hierarchy"],
        LOCAL_PATHS["classes_sci"],
    )
    if not eng_to_hier:
        raise RuntimeError("层次解析结果为空。")

    fine_to_coarse = {}
    for sp, (order, family) in eng_to_hier.items():
        fine_to_coarse[family] = order

    print(f"细类（Family）数: {len(fine_to_coarse)}")
    print(f"粗类（Order）数: {len(set(fine_to_coarse.values()))}")

    if OUTPUT_DIR.exists():
        print(f"\n[清理] 删除旧输出目录: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_DIR / "fine_to_coarse.json", "w") as f:
        json.dump(fine_to_coarse, f, indent=2, ensure_ascii=False)

    print("\n========== 3. 按 Family 聚合图像 ==========")
    id2path, id2label, id2class = load_metadata(cub_root)
    all_pool = defaultdict(list)
    for iid, rel_path in id2path.items():
        sp = id2class[id2label[iid]]
        if sp not in eng_to_hier:
            continue
        _, family = eng_to_hier[sp]
        img_path = cub_root / "images" / rel_path
        if img_path.exists():
            all_pool[family].append(str(img_path))

    print(f"有效图像总数: {sum(len(v) for v in all_pool.values())}"
          f"（分布在 {len(all_pool)} 个科中）")

    print("\n========== 4. 按科划分 val / test / train_pool ==========")
    train_pool, val_pool, test_pool = split_families(all_pool)
    print(f"train_pool={sum(len(v) for v in train_pool.values())}  "
          f"val={sum(len(v) for v in val_pool.values())}  "
          f"test={sum(len(v) for v in test_pool.values())}")

    print("\n========== 5. 科级指数衰减长尾采样 ==========")
    fine_budget = family_longtail_sampling(train_pool)

    print("\n========== 6. 导出并缩放至 128×128 (这可能需要几分钟) ==========")
    export_split(train_pool, fine_to_coarse, "train",
                 budget=fine_budget, is_train=True)
    export_split(val_pool, fine_to_coarse, "val", fixed_per=MAX_VAL_PER_FAMILY)
    export_split(test_pool, fine_to_coarse, "test", fixed_per=MAX_TEST_PER_FAMILY)

    print("\n================ 最终统计 ================")
    train_counts = []
    for split in ["train", "val", "test"]:
        root = OUTPUT_DIR / split
        counts = []
        for fam_dir in root.rglob("*"):
            if fam_dir.is_dir() and any(fam_dir.glob("*.jpg")):
                counts.append(len(list(fam_dir.glob("*.jpg"))))
        if counts:
            if_val = max(counts) / min(counts) if min(counts) > 0 else float("inf")
            print(f"{split:5s}: {len(counts)} 个科, {sum(counts):5d} 张, "
                  f"最少 {min(counts):3d}, 最多 {max(counts):4d}, IF = {if_val:.1f}")
        if split == "train":
            train_counts = counts

    order_counts = defaultdict(int)
    for fam_dir in (OUTPUT_DIR / "train").rglob("*"):
        if fam_dir.is_dir() and any(fam_dir.glob("*.jpg")):
            order_counts[fam_dir.parent.name] += len(list(fam_dir.glob("*.jpg")))
    ov = list(order_counts.values())
    if ov:
        print(f"\n粗类（Order）: {len(order_counts)} 个目, "
              f"最少 {min(ov)}, 最多 {max(ov)}, IF = {max(ov) / min(ov):.1f}")

    hist = Counter(train_counts)
    print(f"\n细类直方图（train，按科）:")
    for n in sorted(hist.keys()):
        print(f"  {n:4d} 张: {hist[n]:3d} 个科  {'█' * hist[n]}")

    print(f"\n✅ 数据集位于: {OUTPUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
