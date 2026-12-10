# 参考样例 示例交付报告：`timm/mobilenetv3_small_100.lamb_in1k`（PyTorch / `torch_musa` 单卡拉起）

- **模型 ID / 任务规范**：`timm/mobilenetv3_small_100.lamb_in1k`（图像分类 / `timm`）
- **执行引擎与设备**：`torch_musa` | `musa:0`（MTT S5000 单卡）
- **来源与镜像路径**：本地缓存探测 / `hf-mirror`（`HF_ENDPOINT=https://hf-mirror.com`）与 ModelScope 镜像兜底（`missing=0, unexpected=0`）
- **防假绿与精度校验结论**：
  - **设备真计算证明**：`model` 参数、`input` 张量与 `output` logits 三者均位于 `musa:0`；PyTorch MUSA 峰值显存分配 `13.26 MiB`，进程态 `mthreads-gmi` 实测占用 `1246 MiB`；logits 全部有限且概率未塌缩饱和。
  - **任务级有效性**：输入默认猫图样例（HTTPS 获取），Top-5 预测结果稳定命中猫类：
    1. `tabby, tabby cat` (`0.40500`)
    2. `Egyptian cat` (`0.19628`)
    3. `tiger cat` (`0.15279`)
    4. `sleeping bag` (`0.01644`)
    5. `quilt, comforter, comfort, puff` (`0.01217`)
  - **退出与清理**：一次性脚本执行完毕后显存自然释放，`mthreads-gmi` 回 `0 MiB`（`No running processes found`）。
- **耗时统计**：模型加载 `2.14s` | 首次 Warmup `13.05s` | Steady-State 单次推理均值 `5.074ms`。

---

## 可选复现参考（自有 S5000）

### 第 1 段 · 环境检查与隔离依赖准备

```bash
mthreads-gmi
python3 --version
python3 - <<'PY'
import importlib.metadata as md
for pkg in ("torch", "torch_musa", "timm", "numpy"):
    try:
        print(pkg, md.version(pkg))
    except md.PackageNotFoundError:
        print(pkg, "NOT INSTALLED")
PY
```

若本机未预装 `timm` 或版本不匹配，采用隔离目录安装（保留基础 `torch` / `torch_musa` / `numpy` 原样）：

```bash
mkdir -p /tmp/mc_t1_deps
pip install --no-deps --target /tmp/mc_t1_deps -i https://pypi.tuna.tsinghua.edu.cn/simple "timm>=1.0.31"
rm -rf /tmp/mc_t1_deps/numpy*
export PYTHONPATH="/tmp/mc_t1_deps:${PYTHONPATH:-}"
```

### 第 2 段 · 镜像优先获取公开模型与样张

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0

mkdir -p /tmp/mc_demo_cache
curl -fsSL --retry 3 \
  "https://hf-mirror.com/datasets/huggingface/documentation-images/resolve/main/cats.png" \
  -o /tmp/mc_demo_cache/cats.png
```

### 第 3 段 · 单命令拉起、防假绿校验与清理

```bash
python3 musa-pytorch-bringup`（`demo/timm_classify.py`） \
  --model timm/mobilenetv3_small_100.lamb_in1k \
  --image /tmp/mc_demo_cache/cats.png \
  --device auto
mthreads-gmi | head -20
```
