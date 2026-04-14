# project1

一个最小的 `wandb` 学习示例：使用 PyTorch 训练一个小型神经网络去拟合加噪声的 `sin(x)`，并把训练过程记录到 Weights & Biases。

## 文件说明

- `train_noisy_sin.py`: 单文件训练脚本
- `create_sweep.py`: 按当前 git commit hash 创建 sweep 的辅助脚本
- `sweep.yaml`: 最简单的 `wandb sweep` 超参数搜索配置
- `pyproject.toml`: 使用 `uv` 管理环境和依赖

## 环境准备

```bash
uv sync
uv run wandb login
```

如果机器没有 GPU，脚本会自动回退到 CPU。

## 单次训练

```bash
uv run python train_noisy_sin.py --project learn-wandb-project1 --run-name baseline
```

如果当前目录在一个 git 仓库里，而且没有显式传 `--project`，脚本会默认把当前 `git commit hash` 作为 `wandb` project 名称。  
如果当前目录不是 git 仓库，就回退到默认的 `learn-wandb-project1`。

训练时会上传这些信息到 `wandb`：

- 运行配置和超参数
- git commit hash、工作目录、是否 dirty
- 数据分布统计：`train_x/train_y/val_x/val_y` 的均值、方差、极值
- 模型信息：参数量、线性层数量、设备信息
- 每个 epoch 的 `train/loss`、`val/loss`、`val/clean_mse`
- 优化过程指标：学习率、平均梯度范数、最大梯度绝对值、参数范数、泛化差距
- 预测与误差统计：预测均值/方差、残差均值/方差、最大绝对残差
- 最终 summary：`best_epoch`、`best_val_loss`、`best_clean_mse`
- 验证集预测表、残差表，以及预测曲线/残差曲线图

## Sweep

先创建 sweep：

```bash
uv run python create_sweep.py --config sweep.yaml
```

如果当前目录在 git 仓库里，这个命令会把当前 `git commit hash` 作为 sweep 的 project。  
命令会返回一个类似 `entity/project/sweep_id` 的标识。然后启动 agent：

```bash
uv run wandb agent entity/project/sweep_id
```

如果你只想先跑几个实验，可以加 `--count`：

```bash
uv run wandb agent --count 5 entity/project/sweep_id
```
