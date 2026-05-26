## Article 批量执行项目

这是一个简单的 Python 项目，用于通过命令行参数批量执行 `article` 目录下的脚本文件。每个脚本通过约定的 `run()` 函数作为入口。

### 项目结构（核心部分）

- `pyproject.toml`：项目与依赖配置。
- `README.md`：项目说明（当前文件）。
- `article/`：存放可被批量执行的脚本。
  - `article_001.py`
  - `article_002.py`
- `src/app/`
  - `__init__.py`
  - `executor.py`：扫描、过滤并执行 `article` 中的脚本。
  - `main.py`：命令行入口，解析参数并调用执行逻辑。

### 环境准备

在项目根目录（包含 `pyproject.toml` 的目录）下：

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows PowerShell
pip install -e .
```

> 如不想安装为包，也可以直接在项目根目录下执行，并确保 `src/` 在 `PYTHONPATH` 中。

### 运行方式

在项目根目录（`pyproject.toml` 所在目录）下，激活虚拟环境后执行：

- **运行全部 `article` 脚本**：

```bash
python -m app.main --all
```

- **按名称运行单个脚本**（文件名不含 `.py`）：

```bash
python -m app.main --name article_001
```

- **按名称包含关键字批量运行脚本**：

```bash
python -m app.main --pattern 001
```

### 新增一个 article 脚本

1. 在项目根目录下的 `article/` 目录中新建一个文件，例如 `article_003.py`。
2. 在其中实现一个无参数的 `run()` 函数：

```python
def run() -> None:
    print("Hello from article_003!")
```

3. 通过以下任一方式运行它：
   - `python -m app.main --name article_003`
   - `python -m app.main --all`（若没有被过滤掉）

### Paper1 实验（`src/paper1`）

依赖：`numpy`（必选）；绘图需 `matplotlib`（可选，或使用 `--no-plot`）。

将 `src` 加入模块搜索路径后运行 `paper1.runner`（PowerShell 示例）：

```powershell
cd <项目根目录>
$env:PYTHONPATH = "<项目根目录>\src"
pip install numpy matplotlib
python -m paper1.runner --case 1 --uavs 4 --out paper1_results.json
```

**进度与日志**（默认每 10 秒在 **stderr** 输出心跳，并 **追加** 写入 `paper1_run.log`）：

| 参数 | 说明 |
|------|------|
| `--log-file PATH` | 日志文件路径（默认 `paper1_run.log`） |
| `--no-log-file` | 不写日志文件，仅阶段切换与心跳（若未关）在 stderr |
| `--heartbeat-interval SEC` | 心跳间隔秒数（默认 `10`） |
| `--no-heartbeat` | 关闭周期性心跳；阶段切换时的 `[paper1] -> PHASE` 仍会输出 |
| `--plot-dir` | 分区 PNG、地图 JSON、轨迹图的输出目录（默认 `paper1_plots`） |
| `--no-map-json` | 不写场景 JSON（子区域、图、划分 `phi` 等） |
| `--map-json PATH` | 指定 JSON 路径（仅在单次 case×k 组合时生效；批量运行会自动命名） |
| `--no-partition-plot` | 不保存分区可视化 PNG |

每次 `(case, k)` 在划分完成后会优先写入 `paper1_map_*_case*_k*_seed*.json` 与 `paper1_partition_*_case*_k*_seed*.png`，再生成往复式（轴对齐）轨迹。

结果 JSON 中会包含 `log_file`、`heartbeat_interval_s`、`heartbeat_disabled` 字段。自检：`python -m paper1.smoke_tests`（需设置同上 `PYTHONPATH`）。

