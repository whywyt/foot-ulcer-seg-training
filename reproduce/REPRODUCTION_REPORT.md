# FUSeg 2021 10 轮分割训练复现报告

- 生成时间: 2026-12-26 19:27:18
- 训练目录: `runs/segment/ulcer_full_repro`
- 基线: `reproduce/baseline/results_ulcer_full_10ep.csv`
- Python 3.13.15 / ultralytics 8.4.251 / torch 2.15.0+cpu
- 容差: 1e-05

## 训练命令

```bash
python scripts/train.py --data data/ulcer_real/data.yaml --weights weights/yolov8n-seg.pt --epochs 10 --imgsz 640 --batch 8 --device cpu --workers 2 --patience 10 --optimizer AdamW --lr0 0.0003 --aug-preset none --name reproduce_run
```

## 逐轮比对

| epoch | base mAP50(M) | 本次 mAP50(M) | base mAP50-95(M) | 本次 mAP50-95(M) | 结果 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.23853 | 0.23853 | 0.08327 | 0.08327 | PASS |
| 2 | 0.83446 | 0.83446 | 0.56558 | 0.56558 | PASS |
| 3 | 0.83765 | 0.83765 | 0.54439 | 0.54439 | PASS |
| 4 | 0.86885 | 0.86885 | 0.59478 | 0.59478 | PASS |
| 5 | 0.87407 | 0.87407 | 0.60413 | 0.60413 | PASS |
| 6 | 0.86418 | 0.86418 | 0.57508 | 0.57508 | PASS |
| 7 | 0.88363 | 0.88363 | 0.60412 | 0.60412 | PASS |
| 8 | 0.86047 | 0.86047 | 0.59949 | 0.59949 | PASS |
| 9 | 0.85984 | 0.85984 | 0.5862 | 0.5862 | PASS |
| 10 | 0.86279 | 0.86279 | 0.59549 | 0.59549 | PASS |

最大偏差 0.00000000；不通过 0 轮。

**结论：复现成功（逐轮指标与基线一致）**

## 预期关键值

- 峰值 epoch 7: mask mAP50 = 0.88363, mAP50-95 = 0.60412
- best.pt 单独验证: mask mAP50 = 0.8834408590119077, mAP50-95 = 0.6045835545657379, Box mAP50 = 0.892

## 已知限制

- 权重文件字节可能不同：ultralytics 8.4.220 与 8.4.251 序列化差异（实测 best.pt 相差 192 B），但验证指标一致；不要以 SHA256 判定权重是否复现成功
- 0.8834 是 200 张内部 val 的验证结果，不是外部测试或临床性能
- FUSeg 仓库无 LICENSE 文件，商用/对外发布/写入论文前须向 chuanbo@uwm.edu 书面确认
- 数据无拍摄距离与参照物，无法标定 cm²；无同一患者随访序列，无法验证改善/平台/恶化趋势
