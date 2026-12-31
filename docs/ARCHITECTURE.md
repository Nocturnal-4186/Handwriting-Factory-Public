# 技术路线与代码导航

1. **读取而不覆盖原文件。** `factory.py`、`processing.py`、`images.py` 处理输入清单、摘要和阶段结果。PDF 抽样在 `pdf_sample.py`，墨迹分层在 `separate_job.py`、`separation.py:isolate`，研究用红色填充过滤在 `study45.py:strokes`。色彩是候选特征，不是作者鉴定。
2. **字框、切字与质检。** `print_model.py:ChineseLines` 在本地运行行 OCR；`segment.py:split` 结合行框、字符类型、墨迹投影、连通区域和空白处切分。可报告粘连、低置信或纵排等问题，置信度主要承自行级 OCR，而非独立的逐字正确率。通过 `glyph_job.py` / `glyph_review.py` / `glyph_library.py` 追溯并人工审核。
3. **笔画估计。** `pen_trace.py:trace` 接受 96×96 墨迹和 2–32 个人工引导点，用距离变换偏好笔画内部中心，在有墨像素上求加权最短路径；分离墨迹不会硬连。第三列是估计半径。 `sdt_samples.py:path_centers` 走另一条路：取 PDF 对象中连续子段包围盒中心并重采样，不是笔顺标注。 `ink48.py:measure`、`ink415.py` 与 `shape419.py:refine` 沿轨迹法向统计墨量或估计边界。交叉、粘连、尖角和填充写法都可能带来歧义。
4. **重组、建模与复核。** `pen_trace.py:compose` 缩放放置引导出的片段、按局部笔宽重绘；`style_trial.py`、`ink_net.py`、`gar_font.py`、`sdt_network.py` 分别提供几何风格试验、笔墨网络、外部 GAR 适配、带原署名的 SDT 网络实现。不用这些外部模型也可运行合成演示。
5. **研究模块。** `study411.py`–`study414.py` 等组织数据切分、训练、留出与对照；`rank412.py`、`brush413.py`、`structure416.py`、`expand417.py`、`smooth418.py`、`shape419.py`、`general420.py` 涵盖候选排序、笔刷、结构解码、扩充、平滑、边界校准和泛化测评。数字是研究模块代号，不是独立发布版本。这些脚本的输入和产物须对应同一获准处理的书写者及实验；本版不假设存在既往数据，也不附带任何既有模型效果。
6. **接口与未实现目标。** `glyphs.py`、`inference.py`、`rendering.py` 和 `font_export.py` 有接口定义。完整离线 TTF/OTF 生成和跨机器发布包管理不是当前已验证的交付功能。
