# 在另一台电脑复现「FUSeg 2021 全量 10 轮分割训练」

本目录是一套**自包含复现包**：锁定环境、锁定输入、锁定训练参数，并提供逐轮指标基线自动比对。
目标是在另一台电脑上重现本机 `ulcer_full` 实验的结果——**mask mAP50 峰值 0.88363（第 7 轮）、best.pt 验证 0.8834 / 0.6046**。

本机已于 2026-12-26 用同一套参数完整重跑过一次（`ulcer_full_repro`），10 轮逐轮指标与原实验**完全一致**，本基线即由此确认。

---

## 1. 目录结构

```
<工程根>/
├── scripts/                         训练/转换/验收脚本（原工程已有）
├── weights/yolov8n-seg.pt           分割预训练权重（原工程已有，7,071,756 B）
├── data/ulcer_real/data.yaml        数据集配置（原工程已有，仅配置、无图像）
└── reproduce/                       ← 本复现包
    ├── README.md                    本文件
    ├── reproduce.py                 一键复现 / 体检 / 比对（仅标准库）
    ├── requirements.lock.txt        精确依赖锁
    ├── download_fuseg.py            FUSeg 断点续传下载（原 datasets/ 脚本副本）
    ├── REPRODUCTION_REPORT.md       compare 阶段自动生成
    └── baseline/
        ├── manifest.json            环境、输入哈希、参数、预期值、已知限制
        └── results_ulcer_full_10ep.csv   10 轮基线 results.csv
```

`reproduce.py` 以自身位置推断工程根，**不依赖当前工作目录**，路径可整体搬迁。

---

## 2. 把文件搬到另一台电脑

**路径 A（推荐：代码 + 权重一起拿）**

```bash
git clone https://github.com/whywyt/foot-ulcer-seg-training.git
cd foot-ulcer-seg-training
# 把本 reproduce/ 目录整体复制进仓库根目录
# （若已推送到该仓库，clone 下来就已包含，跳过此步）
```

仓库已含 `scripts/`、`weights/yolov8n-seg.pt`、`data/ulcer_real/data.yaml`。

**路径 B（已有完整训练工程）**：把 `reproduce/` 整个目录拷到 `train_vscode/` 根目录即可。

> ⚠️ **数据集不在包里**：1010 张 FUSeg 图像 + 掩膜约 256 MB，且上游仓库无 LICENSE，
> 因此不随代码分发。第 4 节提供下载与转换步骤。

---

## 3. 安装环境（精确版本）

逐轮数值一致**依赖** ultralytics / torch 版本、CPU 设备与 `seed=0`。基线实测环境：
Python 3.13.15、ultralytics 8.4.251、torch 2.15.0+cpu、torchvision 0.29.2+cpu。

```bash
# 建议先建虚拟环境
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate

# 两步法（推荐，+cpu 本地版本号用 PyTorch 官方索引）
pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r reproduce/requirements.lock.txt
```

若第二步重复解析 torch 报错，改用精简版：

```bash
pip install ultralytics==8.4.251 numpy==2.5.4 Pillow==13.0.0 \
            opencv-python==5.1.0.95 matplotlib==3.10.3 scipy==1.18.1 \
            PyYAML==6.0.5 psutil==7.2.2 requests==2.34.2 tqdm==4.70.1
```

装完先体检：

```bash
python reproduce/reproduce.py check
```

会打印 Python / 各包版本与基线对照、权重 SHA256、数据集文件数，并提示 GPU 风险。

---

## 4. 准备数据集

**许可红线**：`uwm-bigdata/wound-segmentation` 根目录**没有 LICENSE 文件**，README 仅说明经 AZH 中心许可公开分享。商用、对外发布或写入论文前，须向 `chuanbo@uwm.edu` 书面确认条款。

```bash
python reproduce/reproduce.py data
```

该命令依次做三件事：

1. 调 `reproduce/download_fuseg.py` 从 GitHub `contents` / `raw` 接口断点续传下载到
   `datasets/wound-segmentation/data/Foot Ulcer Segmentation Challenge/{train,validation}/{images,labels}`；
   已存在且大小正确的文件自动跳过，断线后重跑即可续传。约 256 MB，慢网可能需数小时。
2. 调 `scripts/convert_fuseg_to_yolo.py` 把二值 PNG 掩膜提取轮廓转成 YOLO 多边形标签，
   输出到 `data/ulcer_real/`，并写出 `data.yaml`。
3. 调 `scripts/check_dataset.py` 验收。

期望落盘：**train 810 图 / val 200 图**（共 1010 张，512×512），对应 1010 个掩膜、
1260 个多边形。`check` 显示「就绪」即通过。

只想快速验证管线、不追求基线指标时可加 `--limit 50`（只下 50 张，会明确提示无法复现基线）。

---

## 5. 一键复现

```bash
python reproduce/reproduce.py all
```

等价于 `check → data（数据已齐则跳过）→ train → compare`。分步执行也可以：

```bash
python reproduce/reproduce.py train      # 固定参数跑 10 轮
python reproduce/reproduce.py compare   # 与基线逐轮比对并出报告
```

`train` 阶段实际执行的命令（参数来自 `baseline/manifest.json`，不要手改）：

```bash
python scripts/train.py --data data/ulcer_real/data.yaml \
  --weights weights/yolov8n-seg.pt --epochs 10 --imgsz 640 --batch 8 \
  --device cpu --workers 2 --patience 10 --optimizer AdamW --lr0 0.0003 \
  --aug-preset none --name reproduce_run
```

未显式传而走默认、同样影响结果的参数：`lrf=0.01`、`weight_decay=0.0005`、
`warmup_epochs=3.0`、`close_mosaic=10`、`seed=0`，`cos_lr`/`amp`/`deterministic` 均关闭，
`erasing=0.4`、`mask_ratio=4`、`overlap_mask=true`。

**耗时**：CPU 全量 10 轮实测 **2 小时 3 分 54 秒**（Intel Core Ultra 5 125H），请勿中断。
本机 `plots` 为开，训练结束会在 `runs/segment/reproduce_run/` 生成 10 张 JPG + 10 个 SVG 曲线。

---

## 6. 预期结果与验收标准

`compare` 会逐轮比对 `metrics/mAP50(M)` 与 `metrics/mAP50-95(M)`，容差 `1e-5`：

| 轮次 | 1 | 4 | 7（峰值） | 10 |
| --- | --- | --- | --- | --- |
| mask mAP50 | 0.23853 | 0.86885 | **0.88363** | 0.86279 |
| mask mAP50-95 | 0.08327 | 0.59478 | **0.60412** | 0.59549 |

`best.pt` 单独验证应为 `mask mAP50 = 0.8834408590119077`、`mAP50-95 = 0.6045835545657379`、
Box mAP50 = 0.892。全部 PASS 则输出「复现成功（逐轮指标与基线一致）」，并写出
`reproduce/REPRODUCTION_REPORT.md`（含环境、命令、逐轮对比表、结论）。

产物：`runs/segment/reproduce_run/` 下 `best.pt`/`last.pt`（约 7.03 MB）、`results.csv`、
`args.yaml`、`results.svg`、Box/Mask 曲线、混淆矩阵、`val_batch*_pred.jpg` 等。

---

## 7. 为什么必须锁版本、锁 CPU、锁 seed

- **ultralytics 版本**：不同版本的默认增强、后处理与验证实现会变（实测 8.4.220 → 8.4.251
  的 `max_det`/`retina_masks`/`tracker` 默认值就不同），且曲线输出从 `.png` 变为 `.svg`。
- **CPU vs GPU**：基线在 CPU 上跑；GPU 的 cuDNN 非确定性会让逐轮数值出现小偏差，
  指标可能接近但不逐轮相同。
- **seed=0 + 关闭增强**（`--aug-preset none`）：本机两次训练的 10 轮数值逐位一致，
  说明这条配置在 CPU 上实际是确定性的，尽管 `deterministic=false`。

**不要用权重文件 SHA256 判定复现是否成功**：ultralytics 8.4.220 与 8.4.251 序列化差异会让
`best.pt` 相差 192 B（原 7,032,372 B / 复现 7,032,564 B），但验证指标完全一致。
以 `compare` 的逐轮指标为准。

---

## 8. 常见问题

| 现象 | 处理 |
| --- | --- |
| `check` 报权重不匹配 | 从仓库重新取 `weights/yolov8n-seg.pt`，核对 SHA256 `a7cd8f92…` |
| 下载频繁断连 | 重跑 `python reproduce/reproduce.py data`，脚本自动跳过已完成文件；也可调小 `--workers 2` |
| `compare` 找不到结果 | `--name` 需与 `train` 时一致（默认 `reproduce_run`） |
| 训练报 CUDA / 显存 | 命令已固定 `--device cpu`；不要改成 GPU 再比对基线 |
| 曲线是 SVG 不是 PNG | 8.4.251 的行为，现代 Word/PPT 可直接插入 |
| 数据集验收不过 | 检查 `data/ulcer_real/labels/*.cache`，接入新数据后删除旧缓存再验收 |

---

## 9. 口径红线（写报告 / 答辩时务必保留）

1. **0.8834 是 200 张内部 val 的验证结果**，不是外部测试，更不是临床性能证据。
2. FUSeg **无拍摄距离与参照物，无法标定 cm²**；面积只能以像素/相对比例表达。
3. 数据**不含同一患者的随访序列**，因此验证不了「改善 / 平台 / 恶化」趋势判定。
4. 合成椭圆基线的 mask mAP50=1.0 不构成临床证据；`ulcer_full_30ep` 续训对照峰值仅
   0.86403 / 0.57665，未超越主实验，说明该数据量下堆轮次无效。
5. 许可条款待 `chuanbo@uwm.edu` 书面确认；伦理批件与脱敏说明按对接流程补齐。
