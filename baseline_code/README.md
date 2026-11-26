# 双时相遥感变化理解 Baseline

本项目自行实现 PyTorch 双任务 Baseline：输入同一区域 T1、T2，同时预测二值变化 Mask 和一句英文变化描述。只实现基础模型；课程后续的改进模型、消融、网页系统和最终报告不在本次范围内。没有直接使用 CoDeRNet 或 Change-Agent 完整模型。

## 1. 模型如何工作

```text
T1 ─┐
    ├─ 同一个 ResNet18 ─ F1、F2 ─ |F2-F1| ─┬─ 卷积/上采样 ─ 单通道 logits
T2 ─┘                                     └─ 全局平均池化/投影 ─ 单层 GRU ─ 英文句子
```

- 共享 ResNet18 去掉分类头，得到 512 通道、约原图 1/32 分辨率的特征。实现时将 T1/T2 沿 batch 维拼接，一次通过共享网络再拆开，BatchNorm 统计量也由两个时刻共同计算。
- 绝对差分强调变化。检测分支使用卷积、GroupNorm 和双线性上采样，输出 `[B,1,H,W]`，与模型输入同尺寸。
- 描述分支将差分特征池化并投影为 GRU 初始隐藏状态；词嵌入、单层 GRU、线性输出层依次预测下一词。
- 检测损失为 `BCEWithLogitsLoss` 等价的 PyTorch functional 实现，输入未经 sigmoid 的 logits。描述损失为交叉熵，忽略 PAD。
- 联合损失：`loss = detection_loss + caption_weight * caption_loss`。训练按 batch 求像素均值/非 PAD token 均值后更新参数；epoch 日志分别累计所有像素/有效 token 的损失总和，再除以总数量，因此不受最后一个 batch 大小影响。

Teacher Forcing 的例子：完整序列 `[START, a, road, appears, END]`，输入是 `[START, a, road, appears]`，标签是 `[a, road, appears, END]`。推理不提供正确描述，从 START 开始，每步取概率最大的词；各样本遇 END 独立结束，最多预测 `max_caption_length` 步，PAD/START 被屏蔽。验证可用 Teacher Forcing 计算 loss，但 **BLEU 一律使用自主 Greedy 生成的句子**。

## 2. 本地真实数据与编码

2026-11-19 在用户下载目录发现 `LEVIR-MCI-dataset.zip`，已解压至当前项目的 `data/LEVIR-MCI-dataset/`。原压缩包和原有课程文件保留。程序配置只有相对路径，不硬编码本机下载目录。

```text
data/LEVIR-MCI-dataset/
├── LevirCCcaptions.json
└── images/
    ├── train/  # A、B、label、label_rgb、readme.txt
    ├── val/    # 同样结构
    └── test/   # 同样结构
```

实际 JSON 顶层是 `{"images": [...]}`。每条记录含 `split`、`filepath`、`filename`、`sentences`、`changeflag` 等字段；`sentences` 为多条 `{raw, tokens, ...}`。本次数据每组有 5 条描述，总计 10,077 组：**train 6,815 / val 1,333 / test 1,929**。加载器以 `split/filename` 精确对应 A/B/label，同名配对，检查缺失文件、重复名称和 split/filepath 冲突；不重新随机划分。

**GT 转换已依据真实文件和数据包 `images/train/readme.txt` 核实：**

| `label/` 像素值（RGB 三通道相等） | 原含义 | 本任务二值 GT |
|---|---|---|
| `(0,0,0)` | 背景/未变化 | 0 |
| `(128,128,128)` | 道路变化 | 1 |
| `(255,255,255)` | 建筑变化 | 1 |

实现采用精确集合 `{128,255}`，**不会把任意非零值一概当变化**。允许相同精确编码的 L 灰度图；若 RGB 通道不一致、出现 1/2 等未知值或未经确认的模式，直接报错，要求重新审计。`label_rgb/` 是另一个彩色展示目录，数据说明给出道路蓝色、建筑红色；本程序不读取它，也不将其错误转灰度作为标注。`changeflag` 仅用于审计，不替代像素级 GT。

**全量审计结果：**10,077 组三元组均存在且成功解码，T1/T2/Mask 均为 256×256 RGB，所有 Mask 通道相等且只含上述三个值。但是 **511 组的 `changeflag` 与 Mask 是否非空不一致**：train 350、val 91、test 70。例如 `train_000025` 的 flag=0、参考描述为无变化，Mask 却有 4,894 个道路变化像素；`train_000119` 的 flag=1、描述提及新道路，Mask 却为空。它们可能反映标注口径差异或噪声，尚未获得发布者逐例解释，不能声称所有图文标注语义一致。程序保留原划分和所有原标注，各分支分别使用其原始监督，**不依据 flag 改写 Mask，也不自动删除不一致样本**。正式实验前应抽查并报告该限制，任何清洗方案都应另行明确记录，不能根据测试效果决定。

图片转 RGB、缩放到配置正方形尺寸，像素除以 255，再使用 ImageNet mean=`[0.485,0.456,0.406]`、std=`[0.229,0.224,0.225]` 归一化。随机初始化也使用相同规则。GT 原始编码先验证并转换，再用**最近邻**缩放，保持 0/1；图像使用双线性。初版没有翻转、旋转、裁剪和交换 T1/T2，避免破坏描述中的方位与时间方向。

运行全量审计会解码所有三元组、检查尺寸、统计各划分标签值、记录 `changeflag` 与 Mask 是否一致，并从训练集固定种子随机抽取 10 组样本，保存 T1/T2、原始标注、二值 GT、像素绝对差分以及全部参考描述：

```powershell
python inspect_data.py --data-root data/LEVIR-MCI-dataset --samples 10
```

报告和样本位于 `outputs/data_audit/`。审计测试集仅用于核对数据完整性和编码，不使用它选择模型或阈值。训练和模型选择仅访问 train/val。详细实测范围见 [验证记录](VERIFICATION.md)。

如换电脑没有数据，请从 [发布者说明](https://github.com/Chen-Yang-Liu/Change-Agent#levir-mci-dataset) 或 [Hugging Face 数据集](https://huggingface.co/datasets/lcybuaa/LEVIR-MCI/tree/main) 下载并解压。`data_root` 指向包含 JSON 和 `images/` 的那一层，不是 ZIP，也不是 `images/`。缺失时程序会报出具体路径，不自动生成替代标注。

## 3. 词表与多参考描述

- 词表仅用 **完整训练集**的全部参考描述建立（即使流程检查通过 `--limit-train` 只训练一部分样本）。验证、测试集不会贡献词。
- 特殊词固定为 `<PAD>=0、<START>=1、<END>=2、<UNK>=3`。普通词按频次降序、同频字典序排序；低频或超出词表上限的词映射为 UNK。
- 统一将原始 `raw` 转小写，正则 `[a-z0-9]+(?:'[a-z0-9]+)*` 分词；词内撇号保留，其他标点作为分隔符，不保留句末句点。不依赖 NLTK punkt 等额外资源。
- 训练默认每次读取随机选一条参考描述，也可设 `train_caption_selection: first`。验证/测试 loss 固定采用第一条描述，减少波动；**评价使用全部未截断、未替换 UNK 的参考原句**，并应用相同分词规则。
- `max_caption_length` 是训练内容词截断上限，随后添加 START/END；Greedy 最多执行该次数的下一词预测。生成字符串不含 START/END/PAD，可能出现 `<UNK>`，这会影响 BLEU。
- `vocabulary.json` 和 checkpoint 中均保存词表和分词版本，独立预测无需原数据集或重新建立词表。

## 4. 安装环境

建议新建 Python 3.11 或 3.12 虚拟环境，避免污染原有 Anaconda 环境。在项目目录的 PowerShell 运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

后文的 `python` 应替换为你实际选择的解释器，例如 `.\.venv\Scripts\python.exe`。若当前环境已经满足依赖，可直接使用。CUDA 版 PyTorch 请按 [PyTorch 官方安装页面](https://pytorch.org/get-started/locally/) 选择与设备匹配的 torch/torchvision；项目不会自动安装或升级显卡驱动。

当前检测到 Python 3.13.9、torch 2.14.0+cpu、torchvision 0.29.0+cpu，CUDA 不可用。最初在该 Anaconda 环境以 torch 先于 numpy 导入时出现 `OMP Error #15`；项目入口先导入 numpy 后的功能测试已通过。没有修改全局环境、删除 DLL 或设置 `KMP_DUPLICATE_LIB_OK`。若其他环境仍有冲突，使用独立环境安装匹配依赖；`conda.exe` 在本机曾报系统 DLL 重定位错误，因此本项目不依赖 conda 命令运行。

`pretrained: false` 默认离线初始化，不下载任何模型权重；改为 true 会用 torchvision 标准 ResNet18 ImageNet 权重，首次运行需要下载或已有缓存。加载本项目 checkpoint 总是先创建无预训练模型再加载参数，不会触发下载。

## 5. 按顺序运行

**先检查功能与数据：**

```powershell
python -m compileall -q dataset.py train.py evaluate.py predict.py inspect_data.py models utils tests
python -m unittest discover -s tests -v
python inspect_data.py --samples 10
```

功能测试中的人工张量只用于断言形状、损失、更新、生成和重载一致性，不是遥感数据实验。

**真实数据小规模流程检查（不是正式实验）：**

```powershell
python train.py --config configs/baseline.yaml --output-dir outputs/smoke_real --device cpu --epochs 1 --batch-size 2 --image-size 64 --limit-train 12 --limit-val 6 --save-samples 6
python evaluate.py --checkpoint outputs/smoke_real/last.pt --split val --device cpu --limit 6 --save-samples 6 --output-dir outputs/smoke_real/eval_val
python predict.py --checkpoint outputs/smoke_real/last.pt --t1 data/LEVIR-MCI-dataset/images/val/A/val_000001.png --t2 data/LEVIR-MCI-dataset/images/val/B/val_000001.png --device cpu --output-dir outputs/smoke_real/prediction
```

已有同名训练输出时不会覆盖 last.pt：重新检查请换 `--output-dir`，或用 `--resume`。`--limit-train/--limit-val/--limit` 仅在原划分内部取前 N 组；其输出标有 `limited_run`，不得当成完整数据集成绩。默认训练配置是 256 分辨率，64 仅用于快速检查，不用于正式结论。

**正式训练（不会由本次实现自动启动）：**

```powershell
python train.py --config configs/baseline.yaml
```

先根据硬件调整配置；本机只有 CPU，正式训练宜使用有 CUDA 的环境。保持新的 `outputs/baseline/`，不要把 smoke 权重当正式模型。Windows 的 DataLoader 入口均有 `if __name__ == '__main__'` 保护，`num_workers` 默认 0；可在确认环境正常后设为 2。

**从最后一轮继续到总计 50 轮：**

```powershell
python train.py --resume outputs/baseline/last.pt --epochs 50
```

恢复配置以 checkpoint 为准，而不是重新读取 YAML；允许 CLI 更换 `data-root/output-dir/device/num-workers` 和总 epochs。batch、尺寸及子集限制不允许在同一恢复实验中改变。标注 JSON 的 SHA256 必须一致。恢复包括模型、Adam 状态、epoch、最优指标、历史日志、Python/NumPy/PyTorch/CUDA RNG 和训练 DataLoader generator 状态；支持 **epoch 边界恢复**，不支持中途 batch 恢复。不同 CUDA/CPU、依赖版本或 worker 数可能造成数值差异；不是跨硬件逐位复现保证。

更换恢复输出目录时，只复制原目录中 epoch 不晚于恢复点、且指标与恢复记录一致的历史最优 checkpoint，不覆盖已有文件。若历史最优文件缺失，会明确提示；历史最优数值仍保留，新目录只有在指标严格提高时才保存新的最优文件，因此应保留原完整实验目录。

**先按验证集选择权重，再作一次正式测试：**

```powershell
python evaluate.py --checkpoint outputs/baseline/best_iou.pt --split val
python evaluate.py --checkpoint outputs/baseline/best_iou.pt --split test --save-samples 20
```

示例预先选择 IoU 最优作为主报告权重。如果描述任务为主要目标，可在查看测试结果之前决定采用 best_bleu4.pt，并在报告说明；两种权重都可分别报告，但不能根据测试表现挑选。`evaluate.py` 默认 val，不自动用测试集调参。评价读取 checkpoint 的图像尺寸、阈值和词表，默认对完整指定划分计算指标，不继承 smoke 的 `limit_val`。

**独立预测一对同尺寸、已配准的图片：**

```powershell
python predict.py --checkpoint outputs/baseline/best_iou.pt --t1 path/to/T1.png --t2 path/to/T2.png --output-dir outputs/prediction --device auto
```

预测接口 `models.Baseline.predict` 返回张量概率图、二值 Mask、英文描述、token IDs；`predict.predict_pair` 读取文件，返回原图尺寸的概率数组、二值数组和描述。CLI 保存 `probability.npy`（精确 float 概率）、`probability.png`（0～255 预览）、`mask.png`（0/255）和 `caption.json`。原图尺寸恢复对连续概率用双线性，再按阈值生成 Mask，不对 GT 使用这种插值。

## 6. 配置与产物

`configs/baseline.yaml` 包含数据/输出路径、batch_size、epochs、learning_rate、weight_decay、caption_weight、image_size、最大句长、最低词频和词表上限、词嵌入/GRU 维度、device（auto/cpu/cuda）、num_workers、torch_threads、seed、预测概率阈值、预训练开关、训练描述选择和梯度裁剪值。相对路径相对于命令运行目录；请在项目根目录运行。

主要代码：

```text
dataset.py             JSON 配对、严格 Mask 转换、Dataset/DataLoader/collate
models/                encoder、fusion、detector、captioner、baseline
train.py               联合训练、验证、模型选择与恢复
evaluate.py            val/test 自主生成、全量指标与样本导出
predict.py             双图推理与原图尺寸结果保存
inspect_data.py        真实数据审计及训练样本图
utils/                 vocabulary、metrics、checkpoint、engine、runtime、plotting
tests/test_baseline.py 有意义的功能断言
```

每个训练输出目录保存：

| 文件 | 用途 |
|---|---|
| `config.yaml`, `vocabulary.json`, `run_info.json` | 本次有效配置、训练集词表、设备/样本数/数据 JSON 哈希 |
| `history.json`, `history.jsonl` | 每轮 train/val 总损失、检测/描述损失、val 指标及计数 |
| `curves/loss.png`, `iou.png`, `bleu.png` | 总损失/分支损失、验证 IoU/F1、BLEU-1/4 曲线；一轮只是一个点 |
| `last.pt` | 最后完成一轮，通常用于继续训练 |
| `best_iou.pt` | 验证集全局 IoU 严格上升时保存，相等保留更早一轮 |
| `best_bleu4.pt` | 验证集 corpus BLEU-4 严格上升时保存，相等保留更早一轮 |
| `val_predictions.json` | 最近一轮验证的自主生成句子及全部参考句 |
| `samples/epoch_XXX/` | 前 N 个验证案例的 T1/T2/GT/预测 Mask、四联图、描述 JSON |
| `eval_val/`, `eval_test/` | 独立评价 metrics.json、predictions.json、样本（可配置其他路径） |

checkpoint 包含 `model/optimizer/config/vocabulary/epoch/best/history/rng`，采用 `state_dict`，独立加载不依赖原始 Python 模型对象的 pickle。只加载本项目受信任来源的 checkpoint；代码用 `weights_only=True`。

## 7. 指标口径

检测在整个指定划分和**模型输入分辨率**累计所有样本所有像素的 TP、FP、FN、TN，不平均逐图 IoU。预测概率 `>= mask_threshold` 为变化，GT 的道路/建筑均为变化：

```text
Precision = TP / (TP+FP)
Recall    = TP / (TP+FN)
F1        = 2TP / (2TP+FP+FN)
IoU       = TP / (TP+FP+FN)
```

所有分母为零时返回 0。空变化样本仍参与累计：预测为变化会产生 FP，正确全空仅增加 TN；如果整个划分 GT 和预测都全空，四个变化类指标均记 0，避免把没有变化正例的结果误解为完美检测。与其他工作比较前要统一该约定、分辨率和二值类别定义。

BLEU 使用 **NLTK `corpus_bleu`**，按图像对收集全部参考句，非 sentence BLEU 平均。BLEU-1 权重 `(1,0,0,0)`，BLEU-4 权重 `(0.25,0.25,0.25,0.25)`，带 corpus brevity penalty；平滑为 `SmoothingFunction().method1`，epsilon=0.1。输出 **0～1**，不是 0～100。参考与预测使用统一 regex 分词，不额外下载 tokenizer。空预测允许，零 unigram 匹配得 0。保留多参考，而不是把五条描述拼成一句。

## 8. 已知限制与参考

- 绝对差分在交换 T1/T2 时对称，会丢失变化方向，这是此 Baseline 的固有限制，可能将新增与消失说反。
- 1/32 特征较粗，简单上采样容易丢失小变化和边界；全局池化会丢失位置，GRU 可能遗漏多处变化或生成幻觉。
- 无类别平衡、Dice/Focal、注意力、多尺度融合或跨任务路由；按要求保持基础架构。BCE 在变化稀疏时可能偏向全背景。
- 短时 smoke 的低分辨率、少量样本和单轮训练只证明流程能运行，不能证明收敛或模型质量。没有自动进行正式训练、测试集选模或虚构指标。
- 数据审计能检查编码/配对，不能自动证明所有人工描述完全正确或所有图像已精确配准；应观察样本中的光照、阴影、季节和配准干扰。差分亮区域不一定是语义变化。
- 正式训练前应确认课程允许该数据集、硬件/训练预算、验证集主指标与固定配置。课程完整作业后续仍需改进、对比/消融和可视化系统。

参考来源（只参考任务/数据规范与标准 API，未移植外部完整模型）：

1. 本目录原有 `实验四大作业_小白任务指南.md` 与 `课程实验任务原文.txt`；[课程参考 CoDeRNet](https://github.com/cekkec/CoDeRNet)。
2. [LEVIR-MCI / Change-Agent 发布者说明](https://github.com/Chen-Yang-Liu/Change-Agent#levir-mci-dataset)、本地数据包 `images/train/readme.txt`。
3. [发布者 Dataset](https://github.com/Chen-Yang-Liu/Change-Agent/blob/main/Multi_change/data/LEVIR_MCI.py) 和 [类别含义的推理代码](https://github.com/Chen-Yang-Liu/Change-Agent/blob/main/Multi_change/predict.py)，仅用于核对 128/255 语义。
4. [torchvision ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)、[PyTorch GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html)、[NLTK BLEU](https://www.nltk.org/api/nltk.translate.bleu_score.html)。
