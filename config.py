# -*- coding: utf-8 -*-
"""全局配置：路径、类别映射、超参数。

所有路径相对本文件所在目录，便于整体复制到其他机器复现。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
SPLITS = DATA / "splits"
RESULTS = ROOT / "results"

for _d in (RAW, PROCESSED, SPLITS, RESULTS):
    _d.mkdir(parents=True, exist_ok=True)

# 统一标签空间：以 HAM10000 的 7 类为准。
# BCN20000 训练集中的 SCC 不在此列，按 OOD 处理（见 01_ingest.py 的 --scc-policy）。
CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC"]
CLASS2ID = {c: i for i, c in enumerate(CLASSES)}
ID2CLASS = {i: c for c, i in CLASS2ID.items()}
NUM_CLASSES = len(CLASSES)

# 各数据集原始标签 -> 统一标签的候选映射（大小写不敏感）。
# 01_ingest.py 会读取实际 CSV 列名后套用；未在映射中的类别按 OOD 处理。
LABEL_ALIASES = {
    "MEL": "MEL", "melanoma": "MEL", "mel": "MEL",
    "NV": "NV", "nevus": "NV", "melanocytic nevus": "NV", "nv": "NV",
    "BCC": "BCC", "basal cell carcinoma": "BCC", "bcc": "BCC",
    "AK": "AK", "actinic keratosis": "AK", "akiec": "AK", "ak": "AK",
    "BKL": "BKL", "benign keratosis": "BKL", "benign keratosis-like lesions": "BKL", "bkl": "BKL",
    "DF": "DF", "dermatofibroma": "DF", "df": "DF",
    "VASC": "VASC", "vascular lesion": "VASC", "vasc": "VASC",
    "SCC": "OOD", "squamous cell carcinoma": "OOD", "scc": "OOD",
}

# 下载源（来自官方数据页，见 README 的“数据来源”一节）
HAM_DATASET_PID = "doi:10.7910/DVN/DBW86T"
HAM_DATAVERSE_API = "https://dataverse.harvard.edu"
BCN_FIGSHARE_ARTICLE = 24140028  # 对应 10.6084/m9.figshare.24140028

# 去重与划分
DHASH_SIZE = 16          # 16x16 = 256-bit dHash（注意不是 64-bit；标准 64-bit dHash 见 common.dhash64_of_image）
NEAR_DUP_HAMMING = 5     # 跨集近重复报告阈值（汉明距离 <=5）；01b 中默认标记报告，--drop-near 才真正移除
SEED = 42
VAL_RATIO = 0.2

# 训练默认
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
WEIGHT_DECAY = 1e-4
