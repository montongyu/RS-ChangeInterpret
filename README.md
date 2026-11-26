# RS-ChangeInterpret

**Lightweight Unified Bi-Temporal Remote Sensing Change Detection & Captioning System on LEVIR-MCI**

A unified multi-task framework that simultaneously predicts **pixel-level change masks** (3-class semantic: background / road / building) and **natural language change captions** from bi-temporal remote sensing image pairs (`T1`, `T2`), accompanied by an interactive **Streamlit** visualization interface.

With a compact **19.1M-parameter ResNet-18** backbone trained end-to-end for only **30 epochs**, our final model (`improved_transformer_sem_beam`) achieves **90.87% Precision / 78.99% Foreground IoU / 64.26% BLEU-4 / 75.29% ROUGE-L / 139.65 CIDEr-D** on the full LEVIR-MCI test set (1,929 pairs), outperforming multiple heavy 130M–1300M published models on CIDEr-D.

---

## Key Highlights

- **Direction-Synced Geometric Augmentation**: Synchronized flips and 90° rotations across `(T1, T2, Mask)` with automatic directional word remapping (`left/right/top/bottom`) in captions.
- **Multi-Scale Siamese Encoder + Zero-Param Channel Exchange**: Shared ResNet-18 extracting 4-scale features (`1/4, 1/8, 1/16, 1/32`) with half-channel exchange at Stages 2–3 to suppress seasonal/illumination pseudo-changes.
- **4-Scale Directional Fusion**: Fuses `[F1, F2, F2 - F1, |F2 - F1|]` at every scale to preserve both change direction (built vs. demolished) and land-cover context.
- **Asymmetric Bidirectional CoDeR Routing + Stop-Gradient Loss Normalization**: Confidence-decomposed gating `M = (1 - Ct) · Cs` (`Cap → Seg` at `1/8`, `Seg → Cap` at `1/32`) and automatic dual-task gradient magnitude alignment.
- **nnU-Net 4-Scale Decoder (3-Class + Deep Supervision)**: Progressive skip-connection decoder supervised by 3-class `CE + Dice` with auxiliary heads at `1/4` and `1/8`.
- **3-Class Semantic Probability Injection + Mask-Guided Self-Attention + Transformer + Beam Search**: Injects detached 3-class `[Bg, Road, Building]` probabilities and foreground change bias into 64 2D-positioned visual tokens, decoded by a 2-layer Transformer Decoder with batched **Beam Search (`k=3, LP=0.6`)**.

---

## Results on LEVIR-MCI Test Set (1,929 Pairs)

### 1. Progressive Ablation Study

| Experiment | Key Additions | Decoding | Precision | Recall | F1 | Fg IoU | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr-D | Changed BLEU-4 | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Exp 0** `baseline_v1` | ResNet-18 + `\|F2-F1\|` + Coarse Dec + GRU | Greedy | 76.11% | 77.22% | 76.66% | 62.15% | 80.44% | 59.75% | 71.25% | 124.88 | 31.81% | 60.95% |
| **Exp 1** `ablation_1` | + Directional Fusion + Synced Aug | Greedy | 75.10% | 78.08% | 76.56% | 62.02% | 82.92% | 60.21% | 73.29% | — | 33.39% | 61.11% |
| **Exp 2** `ablation_2` | + Channel Exchange + nnU-Net 3-Class DS | Greedy | 88.26% | 88.54% | 88.40% | 79.21% | 83.54% | 60.12% | 72.58% | — | 33.25% | 69.66% |
| **Exp 3** `ablation_3` | + 2D Pos Embed + Visual Self-Attention | Greedy | 88.00% | 88.72% | 88.36% | 79.14% | 83.52% | 60.36% | 73.31% | — | 34.68% | 69.75% |
| **Exp 4** `improved_gru` | + CoDeR + Mask-Guided + Stop-Grad (GRU) | Greedy | 89.84% | 87.20% | 88.50% | 79.37% | 83.33% | 61.03% | 72.66% | 131.51 | 33.46% | 70.20% |
| **Exp 5** `improved_trans` | GRU → 2-Layer Transformer Decoder | Greedy | 89.56% | **87.58%** | **88.56%** | **79.47%** | 85.19% | 62.36% | 74.24% | 135.32 | 39.17% | 70.92% |
| **Final** `sem_beam` | **+ 3-Class Sem. Prob. Inject + Beam Search** | **Beam=3** | **90.87%** | 85.80% | 88.26% | 78.99% | **86.01%** | **64.26%** | **75.29%** | **139.65** | **41.63%** | **71.63%** |

### 2. Comparison with Published Methods (LEVIR-MCI / LEVIR-CC)

| Method | Backbone / Params | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr-D |
| --- | --- | ---: | ---: | ---: | ---: |
| DUDA (ICCV'19) | ResNet-101 (140M) | 81.44 | 57.79 | 71.04 | 124.32 |
| MCCFormers-S (CVPR'21) | ResNet-101 (131M) | 82.16 | 59.41 | 72.10 | 128.34 |
| RSICCformer (TGRS'22) | ResNet-101 (790M) | 84.11 | 61.93 | 73.02 | 131.40 |
| SparseFocus (JSTARS'24) | ResNet-101 (647M) | 84.56 | 62.87 | 74.69 | 137.05 |
| Chg2Cap (TGRS'23) | ResNet-101 (1300M) | 85.14 | 64.09 | 74.62 | 135.41 |
| CTMTNet (TGRS'24, Joint) | Dual-Task | 85.16 | 64.16 | 74.03 | 134.50 |
| **Ours (`sem_beam`, Joint)** | **ResNet-18 (19.1M, 30 ep)** | **86.01** | **64.26** | **75.29** | **139.65** |
| MCINet (TGRS'24, Joint) | SegFormer-B1 (200 ep) | 86.68 | 65.95 | 75.96 | 140.29 |
| CoDeRNet (arXiv'26, Joint) | Heavy Multi-Granularity | 87.25 | 66.27 | 76.36 | 141.79 |

---

## Repository Structure

```text
RS-ChangeInterpret/
├── baseline_code/                  # Exp 0 Baseline (ResNet-18 + |F2-F1| + Coarse Detector + GRU)
├── improved_project/               # Full Improved Framework (Exp 1–5 & Final sem_beam)
│   ├── configs/                    # YAML configs for all ablations & final model
│   ├── models/                     # Encoder, Fusion, CoDeR, nnU-Net Decoder, AttentionCaptioner
│   ├── utils/                      # Losses, Metrics (IoU/BLEU/ROUGE-L/CIDEr-D), Augmentation
│   ├── visualization/              # Interactive Streamlit demo app
│   ├── results/profile/            # Parameter / GFLOPs / latency profiling tables
│   ├── docs/                       # Architecture diagram (.drawio) & report figures
│   ├── train.py / evaluate.py / predict.py / rescore_captions.py / profile_model.py
│   └── tests/                      # Unit tests (17/17 passing)
└── README.md
```

---

## Quick Start

### 1. Environment Setup
```bash
pip install -r improved_project/requirements.txt
```

### 2. Prepare Dataset
Download **LEVIR-MCI** (`lcybuaa/LEVIR-MCI` on HuggingFace) and extract it to:
```text
improved_project/data/LEVIR-MCI-dataset/
├── LevirCCcaptions.json
└── images/{train,val,test}/{A,B,label}/
```

### 3. Train & Evaluate Final Model (`sem_beam`)
```bash
cd improved_project
python train.py --config configs/improved_transformer_sem_beam.yaml
python evaluate.py \
  --checkpoint outputs/improved_transformer_sem_beam/best_overall.pt \
  --split test --beam-size 3 --length-penalty 0.6
python rescore_captions.py outputs/improved_transformer_sem_beam/eval_test
```

### 4. Launch Interactive Streamlit Visualization
```bash
cd improved_project
streamlit run visualization/app.py
```

*(Note: Model checkpoints `*.pt` and raw datasets are excluded via `.gitignore` due to GitHub's 100 MB file size limit; all evaluation metrics, training histories, and learning curves are included in `outputs/`.)*
