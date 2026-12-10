# 示例 · 容器加载 MUSA 驱动库失败

用户需要离线问诊示例时，可按需参考。

## 结果

容器中加载驱动库失败，判断依据是报错明确包含 `libmusa.so.1: file too short`。宿主库是否截断及容器选择了哪个库仍需核实。

## 证据

样例截图转录中，`import torch_musa` 紧接着报动态库文件过短。当前无目标 MUSA 主机，以下命令均待用户执行。

## 假设

容器内可能命中空占位文件。如果宿主运行正常且库为非零 ELF，继续查注入与加载路径。如果宿主库也截断，先由维护人员评估宿主驱动包。

## 可选环境核验

- 宿主可用 `mthreads-gmi` 与 `ldconfig -p | grep libmusa` 查看宿主列卡和库候选。
- 容器可用 `stat -Lc '%s bytes %n' -- "$LIB_FILE"` 与 `file -L -- "$LIB_FILE"` 检查实际库。将 `LIB_FILE` 设为报错里出现的库绝对路径。
- [libmusa 专页](../references/faq/libmusa.md)有实体库和容器挂载的判读方法。若用户还需要核实计算，获授权后可在干净容器用一个已知正确结果的 MUSA 小运算检查。
