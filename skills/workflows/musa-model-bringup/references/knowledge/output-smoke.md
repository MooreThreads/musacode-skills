# 图文、语音与向量输出探针

按用户要求选用探针。以下对照与阈值可用于排障或需要更严谨结论的任务。
## 图文和视频

- 需要验证图像确实影响回答时，可固定 prompt、解码参数、输出预算与模型版本，对明显不同的图片问同一个可核验的问题。可加空白图或纯文本对照。请求与输入处理见 `musa-sglang-lifecycle`（`scripts/serve_and_verify.py`） 的 `--mode vlm` 或 `Torch VLM 示例`。
- 图像或视频 token 数、预处理后的张量形状与服务日志可辅助分诊。相同 token 数也可能对应不同图像。需要验证时序时，可选依赖时序的事实做换序或删帧对照。
- 若只看到措辞变化，可查 MIME、processor 产物、图文位置、encoder 后端与精度。需要定位变量时可用同一输入只切一项重测。

## 语音

- ASR 输入按 processor 支持的采样率和通道处理，可用短语音与参考文本核对输出。需要精度或异常对照时可用 WER/CER、静音或另一句音频。空串、整段重复或漏尾可查服务分段和收尾。
- TTS 可检查 WAV 采样率、时长、听感、零能量与削顶。PCM16 可用下列脚本扫描，数值是可选冒烟参考。

```bash
python3 scripts/probe_outputs.py wav "$WAV" --min-rms 0.005 --max-full-scale-fraction 0.001
```

脚本报告帧数对应时长、RMS、峰值和正负满幅样本占比。容器或编码异常时可查导出格式。有可懂度或文本内容要求时可补听辨。

## 语义向量

- 要检查向量相关性时，可向 `/v1/embeddings` 一次发送锚点、近义与无关文本，按模型任务使用指令前缀和池化方式，以 `data[].index` 匹配响应。
- 可查向量数量、维度、有限非零值和相关性余量。脚本默认要求正余量，额外阈值可用 `--min-margin` 传入。常量向量或零向量无法证明语义区分效果。

```bash
python3 scripts/probe_outputs.py embedding "$RESPONSE_JSON" --min-margin 0.1
```

## 出处和实测状态

- 本卡新增 WAV 和向量脚本、阈值示例及对照设计。格式见 [Python PCM WAV 文档](https://docs.python.org/3/library/wave.html)，任务级判据见本仓 [防假绿技能](../workflows/anti-fake-green.md) 和 2026-11-28 Professional 基线「模型拉起」技能 5、6。
- 2026-11-28 预置权重后的 S5000 dev 运行记录中，分别有图文服务与向量服务通过历史门槛。同期一个图文 Demo 到任务时限，说明不能从服务通过推定该 Demo 闭环通过。
