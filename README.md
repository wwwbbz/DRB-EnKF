# DRB-EnKF

DRB-EnKF 为径流预测提供在线残差偏差校正。LSTM、GRU、Transformer、MLP 或 CNN 先生成原始预报；集合卡尔曼滤波器在归一化径流空间维护加性偏差，用同化前的偏差校正当前预报，再用当前观测更新下一步的偏差集合。该过程不改模型权重，也不更新 XAJ/Tank 的水文状态或 PET 预报。

## 目录结构

```text
DRB-EnKF/
├── README.md
├── MANIFEST.md
├── .gitignore
├── environment.yml
├── main.py
├── run_drb_enkf.example.sh
├── data/
│   ├── dataset.py
│   ├── basins_list/1.txt
│   └── united/                     # CAMELS、时序数据与标准化
├── exp/
│   ├── exp_main.py                 # 训练、逐流域微调与 DRB-EnKF
│   ├── exp_basic.py                # 运行配置与路径
│   ├── bias_observation_error.py
│   ├── residual_ar.py
│   └── enkf.py                     # 共享入口的旧导入依赖
├── models/baselines.py
├── utils/
└── tests/test_residual_components.py
```

## 安装依赖

从项目根目录运行。精简 Conda 环境以原项目的 Python 3.9、PyTorch 1.12.1 及主要 Python 依赖版本为基准，默认安装 CPU 构建。

```bash
CONDA_PKGS_DIRS="$PWD/.conda-pkgs" conda env create --prefix "$PWD/.venv" -f environment.yml
conda activate "$PWD/.venv"
```

已有兼容环境时也可直接使用。GPU 需另外准备与驱动兼容的 CUDA 版 PyTorch；示例脚本在设置 `GPU_ID` 时启用 GPU，否则使用 CPU。

## 输入数据和运行目录

项目不附带 CAMELS-US 数据或检查点。将 `CAMELS_ROOT` 指向已有的数据，只读访问即可。当前 `united` / `separated` 加载器从以下路径读取数据：

| 相对 `CAMELS_ROOT` 的输入 | 用途 |
| --- | --- |
| `basin_timeseries_v1p2_metForcing_obsFlow/basin_dataset_public_v1p2/basin_mean_forcing/daymet/` | 递归查找八位站号的 `*_lump_cida_forcing_leap.txt` 日气象强迫 |
| `basin_timeseries_v1p2_metForcing_obsFlow/basin_dataset_public_v1p2/usgs_streamflow/` | 递归查找八位站号的 `*_streamflow_qc.txt`；读取观测径流并转换为 mm/day |
| `pet_harg/daymet/` | `<站号>.csv`，文件名中的站号按整数拼写；首列为 `YYYY-MM-DD`，后接 PET 数据 |
| `camels_attributes_v2.0/camels_attributes_v2.0/` | 仅在 `--use_static true` 时读取六类 `camels_*.txt`，提取 27 个静态属性 |

`--dss_config_path` 在这条运行链上是**纯文本流域名单**，不是 YAML：每行一个数字站号，不含表头或空行。包内 `data/basins_list/1.txt` 只是示例。评估时请选择与数据和检查点匹配的名单。默认日期划分为训练 1980-10-01 至 1995-09-30、验证 1995-10-01 至 2000-09-30、测试 2000-10-01 至 2014-09-30。

若已有兼容权重，请自行在本项目的 `runs/` 下准备一个独立运行目录，保留原有相对布局：

- `config/cfg.json`：训练参数，由训练生成；评估时仍读取模型和输入相关字段。
- `train/(max_nse)*.pkl`：共享权重。每个检查点目录应只保留一个匹配文件。
- `data/{x_means.csv,x_stds.csv,y_means.csv,y_stds.csv,y_stds_dict.json}`：对应运行的标准化文件。
- 若评估逐流域微调权重，改读 `finetune/<微调名称>/<流域键>/(max_nse)*.pkl` 和 `finetune/<微调名称>/data/` 下的标准化文件。流域键由数据加载器生成。

`--run_dir` 是运行目录，不是权重文件。运行时可在其下生成数据缓存和结果；不要把它或上述子目录链接回原项目。标为 `.pkl` 的权重和缓存只能从可信来源加载，建议不迁移旧缓存，让当前输入重新生成缓存。

## 运行方式

### 用已有权重运行 DRB-EnKF

```bash
CAMELS_ROOT=/path/to/CAMELS \
RUN_DIR='./runs/REPLACE_WITH_RUN_NAME' \
BASINS_FILE=data/basins_list/1.txt MODEL=LSTM \
bash run_drb_enkf.example.sh
```

示例脚本调用 `main.py --stage test --test_mode single_enkf`。评估按流域和日期顺序运行，使用 `separated`、单日步长 `pred_len=1` 和 `batch_size=1`。模型、历史窗口、特征维度、静态属性和滞后径流开关须与训练配置一致；脚本可用 `MODEL`、`PAST_LEN`、`SRC_SIZE`、`STATIC_SIZE`、`USE_STATIC`、`USE_RUNOFF` 覆盖这些设置。

设置 `FINETUNE_NAME` 评估逐流域微调权重，设置 `ENKF_EVAL_SPLIT=val` 评估验证集。用不同的 `TEST_NAME` 区分运行，避免同名输出被覆盖。用 `python -B main.py --help` 查看完整参数；直接调用 Python 入口时，原参数解析器用 `--use_gpu ''` 表示 CPU，`--use_gpu false` 并不会关闭 GPU。

### 自行训练或微调（可选）

以下命令以 LSTM 和启用静态属性的输入为例。训练与逐流域微调使用 `united`，评估才切换为 `separated`。

```bash
common=(
  --model LSTM --sub_model lstm --model_id lstm_demo
  --camels_root /path/to/CAMELS --forcing_type united
  --dss_config_path data/basins_list/1.txt --dss_config_ds CAMELS-ALL
  --freq d --past_len 15 --pred_len 1 --src_size 6 --static_size 27
  --use_static true --use_runoff true --use_gpu '' --num_workers 0
)
python -B main.py --stage train --local_run_dir runs "${common[@]}"

# 替换为上一步实际生成的运行目录。
python -B main.py --stage finetune --run_dir './runs/REPLACE_WITH_RUN_NAME' \
  --finetune_mode single --finetune_name per_basin \
  --learning_rate 0.0001 --epochs 30 "${common[@]}"
```

## 滤波配置和输出

| 示例脚本变量 | 命令行参数 | 默认值 |
| --- | --- | --- |
| `ENKF_EVAL_SPLIT` | `--enkf_eval_split` | `test` |
| `ENKF_N_ENSEMBLE` | `--enkf_n_ensemble` | `100` |
| `ENKF_OBS_ERROR_STD` | `--enkf_obs_error_std` | `0.02` |
| `ENKF_BIAS_RHO` | `--enkf_bias_rho` | `0.97` |
| `ENKF_BIAS_PROCESS_STD` | `--enkf_bias_process_std` | `0.01` |
| `ENKF_BIAS_INIT_STD` | `--enkf_bias_init_std` | `0.05` |
| `ENKF_BIAS_MAX_ABS` | `--enkf_bias_max_abs` | `3.0` |
| `ENKF_INNOVATION_CLIP` | `--enkf_innovation_clip` | `4.0` |

默认结果写入 `<RUN_DIR>/test/<TEST_NAME>/`；微调评估的目录名附加 `+<FINETUNE_NAME>`，验证集结果再放入 `validation/` 下的参数子目录。主要输出：

- `basins/<流域键>/<流域键>_data.txt`：逗号分隔的逐日观测、原始和校正径流、PET、偏差集合统计。
- `loss_data_*.txt`、`branch_loss_data_*.txt`、`loss_data_everyDay_*.txt`：流域指标、校正前后指标及逐预测日指标。
- `test_statistics_*.txt`：各流域汇总统计。

## 测试与已知限制

```bash
python -B -m unittest discover -s tests -v
python -B main.py --help
bash -n run_drb_enkf.example.sh
```

单元测试不需要 CAMELS 数据或检查点，覆盖独立的残差 AR(1) 拟合函数和归一化观测误差。运行评估需要当前观测和对应的训练集序列；该实现仍遍历训练序列，但自动拟合调用在原实现里被注释掉，实际使用传入的 `enkf_bias_rho` 和 `enkf_bias_process_std`，即使启动日志提到训练集标定。

保留的缓存文件名不编码所有输入配置。切换名单、来源数据或特征开关时，不要复用旧数据缓存；请使用独立运行目录。该版本不支持原项目的 XAJ/Tank/SAC、传统状态同化或论文绘图流程。新 Conda 环境未从零求解验证；实际运行结果仍需用对应的真实数据和权重验证。

为独立运行，仅修改了 `main.py` 的本地路径默认值、`models/__init__.py` 的导入、`data/dataset.py` 的静态属性文件定位，以及 `exp/exp_basic.py` 的旧路径注释和运行目录重定位。详细来源和排除项见 [MANIFEST.md](MANIFEST.md)。
