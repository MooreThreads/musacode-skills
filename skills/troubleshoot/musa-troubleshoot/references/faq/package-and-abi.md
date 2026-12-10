---
source: ORT 制品、Python 版本与动态库 FAQ@2026-11-28
---

# Python 路径、动态库和构建 ABI

## SDK soname

同样报 `libmusart.so.4: cannot open shared object file` 时，用 `readelf -d "$PROVIDER"` 看实际 `NEEDED`，对照候选 SDK 目录中的实际 soname、`ldconfig -p`、`LD_LIBRARY_PATH` 及可信制品的 `ldd "$PROVIDER"`。将 `PROVIDER` 设为本次引擎的 provider 库路径。所需 soname 存在但未解析，先查进程局部搜索顺序。同 major 的包也需要核查配套关系与应用结果。只有另一个 major 时，使用与 wheel 编译 ABI 匹配的镜像，或匹配现有镜像的 wheel。禁止跨 major 链接冒充兼容。驱动过旧也可能在已解析 runtime 时崩溃，另核宿主支持矩阵。

## C 和 C++ 运行库符号

`GLIBC_*` 或 `GLIBCXX_*` 报在 import 时，先记录错误里的制品与被选中对象。用 `uname -m`、`ldd --version` 和 `readelf -V "$EXTENSION"`（将变量设为报错 Python 扩展路径）区分 CPU 架构与符号版本需求。用 `readelf -V "$ACTUAL_LIB"` 核实加载器实际选择的 libc/libstdc++ 定义；conda 和系统处于同台机也可能解析到不同文件。优先经授权把 wheel 放到匹配的容器或隔离运行时，或重编目标 ABI 制品。不要替换系统 glibc。

## user site 或 target 遮蔽

如果 session 仍含 MUSA，但速度突降或版本和预期不符，先比较同一 Python 的解析路径：

```sh
python3 -B -c 'import sys, importlib.util as u; print(sys.executable, u.find_spec("onnxruntime")); print(*sys.path, sep="\n")'
python3 -B -s -c 'import importlib.util as u; print(u.find_spec("onnxruntime"))'
env -u PYTHONPATH python3 -B -s -c 'import importlib.util as u; print(u.find_spec("onnxruntime"))'
```

按 A/B/C 判读 user site 与额外 target，核版本和 package root。应用脚本自己修改 `sys.path` 时，需在相同入口复验。修复优先保留基础环境，在用户批准的新隔离路径运行当前版本，复核包路径、版本与同样请求的节点分配。只看 `pip list` 会漏掉遮蔽。

## 版本混装导致首个 session 崩溃

`InferenceSession` 第一次构造就 SIGSEGV，最小模型也一样且 `ldd` 未见缺库时，检查 Python 包、核心库、provider 是否同源。用上节解析路径取证；获授权后用 `LD_DEBUG=libs` 跟随相同启动命令，必要时与已存在的最小 backtrace 交叉定位。Python `-s` 和 `PYTHONPATH` 不约束原生加载器。经授权使用全新隔离环境，显式保持解析路径一致，重新核对 `readelf -d`、实际路径与正确的 MUSA 小输出。崩溃发生在第二个 session 的运行时，另见 [session 生命周期](ort-runtime.md#session-生命周期)。

## 编译扩展找不到 muCtxSetCurrent

`torch.compile` 导入 `musa_utils.so` 时 `undefined symbol: muCtxSetCurrent`，eager 可能照常运行。设 `HELPER` 为报错中的 helper，`DRIVER_LIB` 为已经核实来源的实际驱动库，分别运行 `readelf -d "$HELPER" | grep NEEDED` 与 `nm -D --defined-only "$DRIVER_LIB" | grep muCtxSetCurrent`。查明无版本名库是否指到占位、所需符号是否实际导出，以及 helper 是否在加载时要求全局符号。优先更换为经过配套验证的镜像或 backend 构建；只有经授权的单进程对照才考虑对已知匹配的驱动库 preload。复验 compile 没有被抑制错误后转 eager，并与 eager 同输入对照。不造 no-op 符号或替换系统链。

## 离线构建工具缺失

`CMake ... or higher is required` 时以源码 `cmake_minimum_required`、`command -v cmake` 和 `cmake --version` 核验实际入口。检查断网闭包覆盖编译器、CMake、自身 Python wheel 及其传递依赖、C/C++ 外部源码制品，按目标 Python 与架构冻结。装过工具仍选到旧版时检查 PATH。经授权仅在隔离环境按制品清单用 `python3 -m pip install --no-index --find-links "$WHEEL_DIR" -r "$PINNED_REQUIREMENTS"`，并实际断网验证 configure、构建和 import。两个变量分别指向已核验的 wheel 目录和锁定清单。

## C++ 制品身份

`GetVersionString()` 给运行库版本，`GetBuildInfoString()` 可能因源码无 Git 元数据而没有 commit。用 `sha256sum "$ENGINE_ARTIFACT"` 与构建方签发的清单匹配，Python 另查 `__version__` 和 `__file__`。若留了源码修订字段，说明它是来源声明；经加工源码包应同时核对制品摘要与改动清单。缺可核验映射时报告 commit 未知。维护方可在新构建写入明确的 `source-commit` 元数据并复查最终制品。

## MUSA 扩展编译报错

| 指纹 | 自查与修正 |
|---|---|
| `ValueError: Unknown MUSA arch (mp_31)` | 核对目标设备架构与当前构建工具。torch_musa 构建入口的 `TORCH_MUSA_ARCH_LIST` 对单个架构用纯数字字符串，如 `TORCH_MUSA_ARCH_LIST=31`。直接调用 mcc 时编译选项用 `mcc --offload-arch=mp_31`。 |
| `ninja: error: ... multiple rules generate <stem>.o` | 从生成的 `build.ninja` 对照同一目标的两条规则。若同目录下的 `<stem>.cpp` 与 `<stem>.mu` 被映射到同名对象，给其中一个源文件改名或配置独立的对象目标，再生成构建文件并确认每个对象只有一条生成规则。 |
| `error: no template named 'opmath_type' in namespace 'at'` | 核对当前 PyTorch headers 及报错翻译单元的 include。在该版本提供时直接加 `#include <ATen/OpMathType.h>`。仅处理半精度时也可评估用显式 `float` 做中间累加，并核对输出转换和同输入数值。 |

- [未验证] 三条指纹和对应修正来自 Troubleshoot Wave 2 场景任务书。本轮未编译扩展。
