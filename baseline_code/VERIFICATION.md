# 实际验证记录

日期：2026-11-19。以下只记录实际执行结果，不代表正式训练或课程最终实验成绩。

## 文件与环境

原有课程任务 TXT、HTML、资源目录和“小白任务指南”均保留。检查了当前目录和各级父目录，未发现适用的 `AGENTS.md`。

新增工程文件：

- `README.md`、`VERIFICATION.md`、`requirements.txt`、`.gitignore`。
- `dataset.py`、`inspect_data.py`、`train.py`、`evaluate.py`、`predict.py`。
- `configs/baseline.yaml`。
- `models/__init__.py`、`encoder.py`、`fusion.py`、`detector.py`、`captioner.py`、`baseline.py`。
- `utils/__init__.py`、`vocabulary.py`、`metrics.py`、`checkpoint.py`、`engine.py`、`runtime.py`、`plotting.py`。
- `tests/__init__.py`、`test_baseline.py`、`check_real_batch.py`。
- 从原下载 ZIP 解压的 `data/LEVIR-MCI-dataset/`；`outputs/` 下为本次审计、流程检查的真实产物，未修改原始标注。

解释器 `D:/anaconda/python.exe`，Python 3.13.9。实际依赖：torch 2.14.0+cpu、torchvision 0.29.0+cpu、NumPy 2.3.5、Pillow 12.0.0、PyYAML 6.0.3、NLTK 3.9.2、matplotlib 3.10.6。CUDA 不可用。

初始按 torch→numpy 导入出现 OpenMP Error #15；numpy 优先导入后，torch/torchvision/NLTK/matplotlib 和项目模块均已实际成功运行。本次未改全局 DLL、未使用 `KMP_DUPLICATE_LIB_OK`。`conda env list` 曾因系统 DLL 重定位报错，不影响直接使用已安装 Python 完成下面的检查。

## 已完成的功能检查

1. `python -m compileall -q dataset.py train.py evaluate.py predict.py inspect_data.py models utils tests`：退出码 0。
2. `python -m unittest discover -s tests -v`：最终 **8/8 通过**。包括精确 Mask 转换/拒绝非法类别、训练集词表限制、统一分词、多参考 corpus BLEU、全局检测计数/空集约定、collate padding、下一词标签对齐、非方形输入形状、两分支 loss、反向传播及三部分参数更新、Greedy 首步 END/长度限制、验证实际调用 Greedy、checkpoint 重载预测逐位一致和优化器状态可恢复、新目录保留历史最优权重。这里使用人工构造张量，属于功能断言，不是实验指标。
3. `python -m tests.check_real_batch --num-workers 2`：**Windows 多进程真实数据读取通过**。样本 `train_000001.png`、`train_000010.png`；T1/T2=`[2,3,256,256]`，Mask=`[2,1,256,256]`，token=`[2,16]`；二值 GT 唯一值为 0/1，两张 Mask 的变化像素数为 0 和 977；每组保留 5 条参考描述，训练集词表 638 项。结果为 `outputs/verification/real_batch_workers_2.json`。
4. 真实数据端到端 smoke：原 train 前 12 组、原 val 前 6 组，CPU、batch=2、64×64、1 epoch。训练、验证、生成、日志、曲线、last/best_iou/best_bleu4、6 组真实验证案例均已保存到 `outputs/smoke_real/`。
5. 独立 `evaluate.py` 从 `last.pt` 重载，评价同 6 组 val：成功；检测/描述/总损失、TP/FP/FN/TN、IoU、BLEU 与训练时第 1 轮验证 **逐项完全相同**。
6. 独立 `predict.py` 从 checkpoint 对 `val_000001.png` 的真实 T1/T2 预测，已保存原图尺寸概率 `.npy`/`.png`、二值 Mask 和英文描述 JSON 到 `outputs/smoke_real/prediction/`。
7. 从第 1 轮 `last.pt` 恢复到总共第 2 轮，成功保留历史并继续更新，输出 `outputs/smoke_resume/`。恢复结果曲线包含两轮。
8. 已实际查看三组真实训练 T1/T2/原始 Mask，以及验证案例的 GT/预测四联图。小尺寸 smoke 四联图已放大至可读的 256 像素面板，单独保存的张量对应图片仍为 64×64。
9. 全量真实数据审计 **10,077/10,077 完成**，所有三元组配对存在、成功解码，T1/T2/Mask 均为 256×256 RGB；全部 Mask 三通道相等，只含 0/128/255。保存了随机 10 组训练样本的五联图及全部参考描述，报告为 `outputs/data_audit/audit.json`。实际查看了随机样本 `train_005780`，道路变化灰色合并为白色二值 GT 正常；参考描述中包含道路出现、左下建筑消失等内容。像素差分中还存在 GT 之外的纹理差异。

全量 Mask 像素计数（每个像素计一次，不将 RGB 计三次）：0=604,623,160；128=23,751,214；255=32,031,898。

**发现原数据一致性问题：511 组 changeflag 与 Mask 是否非空不一致。**

| 原划分 | flag=0 但 Mask 非空 | flag=1 但 Mask 为空 | 合计 |
|---|---:|---:|---:|
| train | 211 | 139 | 350 |
| val | 34 | 57 | 91 |
| test | 41 | 29 | 70 |

已核对真实训练样本：`train_000025` 的 flag=0 且描述为无变化，但 Mask 含 4,894 个道路像素；`train_000069` 类似，含 1,670 个道路像素；`train_000119` 的 flag=1、描述提及右下道路出现，但 Mask 全空。保存了 `outputs/data_audit/changeflag_mismatch_examples.png`。不擅自认定哪一份标注正确、不修改任何 GT、不自动过滤样本；各任务照原有监督训练。应向发布者资料进一步核对，正式报告披露潜在标注噪声或口径差异。

## 真实 smoke 数值（不可作为正式结果）

这些数值来自实际日志；仅 12 训练/6 验证、64×64、少量更新。没有报告完整测试集成绩。

| 轮次 | Train 总损失 | Val 总损失 | Val IoU | Val BLEU-1 | Val BLEU-4 |
|---|---:|---:|---:|---:|---:|
| 1 | 6.805110 | 6.678005 | 0.000000 | 0.066667 | 0.001540 |
| 2（恢复） | 6.337238 | 6.559761 | 0.000000 | 0.070833 | 0.001564 |

第 1 轮训练检测损失 0.408027、描述损失 6.397082；验证检测损失 0.256552、描述损失 6.421453。6 组验证的 TP=0、FP=0、FN=1034、TN=23542，模型预测全背景，Precision/Recall/F1/IoU 均为 0；生成描述尚不连贯。这说明流程跑通，但远没有训练好，不能声称已有可用的变化理解能力。

## 实际观察与数据来源

- ZIP 含真实 JSON，共 train 6815 / val 1333 / test 1929，五参考描述/组。包内还有 `label_rgb`；训练使用 `label`。
- `images/train/readme.txt` 明确说明 label 的 0/128/255 分别对应背景、道路、建筑，真实 RGB 标注三通道相等；二值目标将道路和建筑合并。
- `train_000001` 的图像亮度/色调及树木外观有差异，但 GT 为空，参考描述包括 “there is no difference”。因此原始颜色差分不能直接代替变化 GT。
- `train_000010` 的底部出现建筑，原始 Mask 中建筑为白色、路径为灰色，参考句提及左侧 lane 和底部 houses；它支持本次核实的类别合并规则，也说明旋转/翻转必须考虑方位词。
- `train_000020` 也有植被/色调差异而标注为空；是否属于季节/光照原因只能结合采集信息进一步确认，不能仅凭图片断言。

## 尚未进行

- 未运行正式 256×256 全量多轮训练，未验证收敛、泛化和模型质量。
- 未运行完整 val/test 正式评价；测试集不参与训练或选模。数据完整性审计不等于测试性能评价。
- 本机无 CUDA，未测试 GPU 路径；未测试联网下载预训练权重，默认离线路径已经运行。
- 未声称跨硬件/跨依赖版本的训练可以逐位复现；不支持 batch 中断恢复。
- 按本次范围，没有改进模型、消融实验、网页系统和最终课程报告。

正式训练前数据已具备；仍需选定计算设备/预算、确认课程数据要求，并在验证集上预先确定主选模指标和训练设置。正式训练请使用新的 `outputs/baseline/`，不要继续把 smoke 子集权重当全量模型。

还需抽查上述 511 组图文/像素标注不一致现象，并明确记录是否按原数据直接训练；本次没有替用户生成“修正标签”。
