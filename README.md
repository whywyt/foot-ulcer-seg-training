> **仓库定位**：本仓库只存放「足安随访」的 **YOLOv8-Seg 分割训练代码与权重**。
> 静态前端在 `whywyt/zu-an-followup-web`，早期检测版工程在 `whywyt/foot-care-followup-`。

> **数据与许可状态（必读）**：`weights/ulcer_full_best.pt` / `ulcer_full_best.onnx`
> 由 FUSeg 2021（`uwm-bigdata/wound-segmentation`）公开的 train/validation 数据训练而来，
> 该仓库**无 LICENSE 文件**，许可条款尚待向 UWM 书面确认。因此本仓库权重**仅供非商业
> 学术研究与演示，不得商用**；数据集本身不随本仓库分发，请自行按许可获取。
> `weights/yolov8n-seg.pt` 为 Ultralytics 官方预训练权重，遵循其原始许可。

> **指标口径**：mask mAP50 = 0.8834 / mAP50-95 = 0.6046 是 FUSeg **内部 val 划分**
> （200 张）上的验证结果，不是外部独立测试、更不是临床验证；该数据无 cm² 标定、
> 无同一患者随访序列，不能用于验证面积换算或趋势判定。

---

# 足安随访 · 分割训练代码（可运行版）

自包含的训练代码包：**纯命令行 / VS Code 均可直接运行**，不依赖 WorkBuddy 或任何私有后端。
模型已从目标检测切换为 **YOLOv8-Seg 实例分割**，创面面积由**掩码前景像素计数**得到，
不再用外接框面积代理。

## 目录结构

```
train_vscode/
├── run_all.py                  # 一键入口：自动检测依赖，分级运行
├── requirements.txt            # 依赖（基础档 torch / 完整档 ultralytics）
├── config.yaml                 # 系统配置（分割/面积/Wagner/随访阈值）
├── scripts/
│   ├── train.py                # YOLOv8-Seg 分割训练脚本（需 ultralytics）
│   ├── make_synthetic_data.py  # 生成合成分割数据集（多边形标签，需 numpy+Pillow）
│   ├── smoke_train_torch.py    # 训练管线冒烟验证（只需 torch）
│   ├── visualize_augment.py    # 增强伪特征可视化（只需 torch）
│   ├── verify_segment.py       # 分割推理与掩码面积口径验证
│   └── check_dataset.py        # 真实数据集接入验收（对接方交付后一键检查）
├── src/                        # 推理层（UlcerSegmenter / 掩码面积 / 分级 / 趋势）
│   ├── detection/              # yolo_detector.py（掩码面积）、wagner_grade.py
│   ├── followup/               # record.py、trend.py
│   └── utils/                  # image_utils.py（mask_area_px）
├── data/
│   ├── ulcer/data.yaml         # 分割数据集配置（单类 ulcer）
│   └── real_sample/dfu_real.jpg# 真实溃疡样图，供增强可视化
├── yolov8n-seg.pt              # 分割预训练权重（随包自带）
├── docs/训练指南.md             # 完整训练/调参/数据说明
├── docs/真实数据集接入流程.md    # 对接版：交付规格/标注规范/验收/接入步骤
├── .vscode/                    # launch / tasks / settings
└── runs/                       # 运行产物（segment/ 分割、smoke/、aug_preview/）
```

## 快速开始（VS Code）

1. 用 VS Code 打开本文件夹。
2. （可选）建虚拟环境并装依赖：
   ```bash
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
3. 运行方式任选其一：
   - 终端：`python run_all.py`
   - 按 `F5` → 选「一键运行（基础档）」
   - 菜单 Terminal → Run Task →「训练: 一键（基础档）」

`run_all.py` 会打印每项依赖是否可用，**缺依赖自动跳过、不中断**，因此即使只装了
torch 也能跑通核心链路。

## 五级运行说明

| 步骤 | 脚本 | 依赖 | 默认执行 |
|---|---|---|---|
| 1 合成分割数据 | `make_synthetic_data.py` | numpy + Pillow | 是 |
| 2 冒烟训练 | `smoke_train_torch.py` | torch | 是 |
| 3 增强可视化 | `visualize_augment.py` | torch（JPEG 另需 torchvision） | 是 |
| 4 真实分割训练 | `train.py` | ultralytics | 否（加 `--yolo` 开启） |
| 5 掩码面积验证 | `verify_segment.py` | ultralytics + 训练权重 | 否（步骤 4 成功后自动） |

### 基础档（默认，无需 ultralytics）

```bash
python run_all.py
```

- 冒烟训练用极小 CNN 代替分割模型，验证「生成数据→标签解析→前向→损失→
  反向→权重保存/加载」链路完整，**约 30 轮、loss 下降约 90%**。
- 增强可视化把原图与各档预设写成 PPM，检查 mosaic / scale / hsv 是否引入伪特征。

### 完整档（真正的 YOLOv8-Seg 分割训练）

```bash
pip install ultralytics            # 或 pip install -r requirements.txt
python run_all.py --yolo --epochs 10 --device cpu
```

**合成数据专用参数**：自带的 16+4 张合成椭圆样本极少，用默认 `medical` +
`optimizer=auto`（lr≈0.002）会训练发散（cls_loss 飙升、mask mAP≈0.036）。
跑合成数据请加下面三个参数，实测 20 轮内 mask mAP50=1.0、mAP50-95=0.978：

```bash
python run_all.py --yolo --epochs 20 --device cpu --weights yolov8n-seg.pt \
    --aug-preset none --optimizer AdamW --lr0 0.0003
```

真实脱敏标注数据量大，用默认 `medical` 预设即可，不需要关闭增强。

> 本机已装好依赖的 Python 在 `D:/python/python`（含 ultralytics/cv2/torch）。
> 若 WorkBuddy 自带 Python 缺 ultralytics，可直接用 `D:/python/python run_all.py --yolo ...`。
> 本包已自带 `yolov8n-seg.pt`（6.7 MB），无需联网下载；也可用绝对路径指定其它权重。

> 数据集配置 `data/ulcer/data.yaml` **特意不写 `path` 键**：不同 ultralytics 版本对
> `path: .` 的解析不一致（新版按当前工作目录解析，会找错到 `images/val`）。
> 不写时 Ultralytics 默认以 yaml 所在目录为根，从任意 cwd 运行都能正确定位图像。

也可单独运行脚本，全部参数见 `docs/训练指南.md`：

```bash
python scripts/train.py --weights yolov8n-seg.pt --epochs 30 --device cpu
python scripts/train.py --weights runs/segment/ulcer/weights/last.pt --resume   # 断点续训
python scripts/train.py --weights runs/segment/ulcer/weights/best.pt --val-only # 仅验证
python scripts/verify_segment.py                                                # 掩码面积验证
```

## 标签格式：检测 → 分割

| 项目 | 原检测版 | 现分割版 |
|---|---|---|
| 权重 | `yolov8n.pt` | `yolov8n-seg.pt` |
| 标签 | `0 xc yc w h`（4 值） | `0 x1 y1 x2 y2 ...`（多边形顶点，16 值） |
| 面积 | 外接框宽×高 | **掩码前景像素计数** |
| 推理输出 | `result.boxes` | `result.masks` |
| 验证指标 | box mAP50 | **mask mAP50** |
| 产物目录 | `runs/detect/` | `runs/segment/` |

真实训练时请沿创面轮廓标注多边形（不是外接框），导出 YOLO 分割格式标签。
**对外对接数据方请使用 `docs/真实数据集接入流程.md`**（交付规格、标注规范、验收标准、接入步骤、
面积标定要求与常见退回原因），收到数据后先跑验收脚本：

```bash
python scripts/check_dataset.py --data data/ulcer/data.yaml
```

## 数据增强：为什么默认 `medical` 预设

系统下游指标是「溃疡面积」与「愈合趋势」，而分割掩码直接决定面积，增强必须
**面积保真 + 颜色保真**。在真实糖尿病足照片上实测（见 `docs/训练指南.md`）：

- `mosaic` 会产生解剖学上不可能的四宫格拼接 → 关闭；
- `scale=0.3` 使面积偏差达 −51%～+69%（幅度约 69%），远超临床每周 5%–25% 的真实变化 → 压到 0.05；
- `hsv_s=0.4` 使创面饱和度变化 +16.9%，影响 Wagner 分级颜色依据 → 压到 0.15。

默认 `medical` 预设：mosaic=0, scale=0.05, hsv_s=0.15, flipud=0。
若**只做粗定位、不依赖面积趋势**，可用 `medium`/`strong` 换取更强泛化。

## 产物位置

- 冒烟权重：`runs/smoke/best.pt`
- 增强对比图：`runs/aug_preview/*.ppm`
- 合成分割数据集：`data/ulcer/images|labels/{train,val}`
- 分割训练结果：`runs/segment/<name>/`（权重、Mask 曲线、mask mAP）

## 注意

- 合成数据是椭圆色块，**训出的模型无实际分割能力**，仅验证流程；真实训练请替换为脱敏、
  像素级标注的足部溃疡图像并按 `data/ulcer/data.yaml` 放置。
- 真实数据须脱敏并经伦理审批，严禁包含可识别个人身份的信息。
- 模型输出仅供医护人员参考，不构成诊断或治疗建议。


---

## 在另一台电脑复现 10 轮全量训练

完整复现包见 [`reproduce/`](reproduce/README.md)：锁定的依赖版本、输入哈希、训练参数、
10 轮逐轮指标基线，以及一键体检 / 下载数据 / 训练 / 比对脚本。

```bash
pip install -r reproduce/requirements.lock.txt
python reproduce/reproduce.py check     # 环境 / 权重 / 数据体检
python reproduce/reproduce.py data     # 下载并转换 FUSeg 2021（约 256 MB）
python reproduce/reproduce.py all      # 一条龙：训练 + 逐轮比对 + 出报告
```

CPU 全量 10 轮约 2 小时；期望 mask mAP50 峰值 0.88363（第 7 轮），
`best.pt` 验证 0.8834 / 0.6046。数据集不随仓库分发，许可条款见 `reproduce/README.md` 第 4 节。
