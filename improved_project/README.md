# 双时相遥感图像变化理解系统（Improved 优化工程）

本目录为课程大作业的完整优化版工程，完整保留原始 `Baseline` 兼容性，同时基于 5 篇近两年（2023–2026）顶会/顶刊论文实现了 6 项轻量化改进与全套消融实验配置。

## 目录结构

```text
improved_project/
├── configs/
│   ├── baseline.yaml                 # Exp 0: 预训练 ResNet18 + 绝对差分 + 粗检测头 + GAP-GRU
│   ├── ablation_1_directional.yaml   # Exp 1: + 方向感知融合 + 方位词重映射几何增强
│   ├── ablation_2_nnunet_ds.yaml     # Exp 2: + 通道交换 + nnU-Net 4级跳跃连接 + 3类 CE/Dice + 深监督
│   ├── ablation_3_self_attn.yaml     # Exp 3: + 2D位置编码 + 视觉 Self-Attention + Stop-Grad 损失归一化
│   ├── improved.yaml                 # Exp 4: 完整 Improved（+ CoDeR 路由 + Mask-Guided Self-Attention）
│   ├── improved_transformer.yaml     # Exp 5: 进阶方向 8（GRU 替换为 2 层轻量 Transformer Decoder）
│   ├── improved_transformer_dicefix.yaml       # Exp 6: 修正 Dice 损失（batch 级仅前景，跳过缺席类别）
│   └── improved_transformer_dicefix_mscap.yaml # Exp 7: Exp 6 + 多尺度描述记忆（检测解码器 1/8 特征送入描述分支）
├── profile_model.py                  # 参数量（分模块）/ FLOPs / 推理延迟 / 训练耗时统计
├── rescore_captions.py               # 离线为已有评测目录补算 CIDEr-D（无需重新推理）
├── models/
│   ├── encoder.py                    # SharedEncoder + MultiScaleSharedEncoder（含零参数通道交换）
│   ├── fusion.py                     # AbsoluteDifference + DirectionalFusion
│   ├── detector.py                   # Detector + NNUNetStyleDecoder（深监督 + 1/3 类支持）
│   ├── routing.py                    # CoDeRBlock（M = (1 - C_t) * C_s 置信度分解路由）
│   ├── captioner.py                  # Captioner + AttentionCaptioner（Mask-Guided Self-Attn + GRU/Transformer）
│   ├── baseline.py
│   └── improved_model.py
├── utils/
│   ├── augmentation.py               # 翻转/90°旋转 + 英文方位词同步重映射
│   ├── losses.py                     # BCE+Dice、3类 CE+Dice、深监督、Stop-Gradient 量级归一化
│   ├── engine.py / metrics.py / checkpoint.py / runtime.py / plotting.py / vocabulary.py
├── papers/                           # 已下载的 5 篇核心参考论文 PDF
├── docs/                             # 完整 LaTeX 说明文档与编译后 PDF
└── tests/                            # test_baseline.py + test_improved.py 单元测试
```

## 快速命令

```bash
# 1. 运行全部单元测试
python -m unittest discover -s tests -v

# 2. 训练完整 Improved 模型（GPU）
python train.py --config configs/improved.yaml --output-dir outputs/improved_gru --device cuda

# 3. 训练方向 8（轻量 Transformer Decoder）
python train.py --config configs/improved_transformer.yaml --output-dir outputs/improved_transformer --device cuda

# 4. 完整测试集评估（3 类训练自动合并为二值前景，与 Baseline 严格同口径对比；含 BLEU/ROUGE-L/CIDEr-D）
python test.py --checkpoint outputs/improved_gru/best_overall.pt --device cuda --batch-size 16 --num-workers 4 --save-samples 20

# 5. 离线为已有测试结果补算 CIDEr-D
python rescore_captions.py outputs/*/eval_test

# 6. 统计参数量 / FLOPs / 推理延迟 / 训练成本
python profile_model.py --device cuda

# 7. 启动交互式可视化系统
streamlit run visualization/app.py
```
