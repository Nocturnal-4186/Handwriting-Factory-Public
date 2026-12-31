# Handwriting Factory · 离线字形工厂

给一张扫描页或一份带笔迹的 PDF，如何分出墨迹、找出单字，再根据轮廓估计一段笔画的中心和粗细？本项目保留了这条流程的 Python 实现，以及有授权样本和本机模型时可用的生成实验。**开箱示例只用程序画出的几何笔画，不含任何人的手写字。** 不会自动下载模型，也没有内置的真人字体。

## 五分钟演示（CPU，无账户）

在项目根目录（不是已安装 wheel 的私有工作区）使用 Python 3.12。Windows PowerShell 示例：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[pdf,cleanup]"
.\.venv\Scripts\python -m examples.synthetic_demo --out demo-output
.\.venv\Scripts\python -m unittest discover -s tests -v
```

Linux/macOS 将前两处解释器路径换成 `python3.12` 和 `.venv/bin/python`。演示输出包括可打开的 `ink-layer.png`（合成 PDF 墨迹注释层）、`synthetic-line.png`（用于切分的几何字形）、`synthetic-glyph.png`（由一段合成墨迹重绘）和含切框、中心线点数、宽度估计的 `result.json`。为避免覆盖，输出目录必须尚不存在。示例给定已知行框和文字，不冒充跑过完整 OCR。

## 从自己的材料开始

```text
python -m handwriting_factory init
python -m handwriting_factory --help
python -m handwriting_factory ingest
python -m handwriting_factory sample-pdf
python -m handwriting_factory separate
```

第一次命令会在源码工作区创建本机 `INPUT/`、`PROCESSING/`、`OUTPUT/`、`ARCHIVE/`，不会建立账户。使用 `INPUT/<writer-id>/` 放**你拥有并获准处理**的输入；每个书写者独立目录。见 [输入声明模板](docs/INPUT.md)。处理记录、原图摘要、OCR缓冲、页面图和预览均可能含敏感信息，只存在本机，不能把运行后整个目录拿去分享。不同阶段有各自许可条件，示例不代替真人授权。

## 能力边界

|环节|实际做什么|边界|
|---|---|---|
|PDF / 图像|抽样保存页面；分离 Ink 注释、有色填充曲线和位图候选|不等于所有红色都是手写；旋转、特殊编码与图文混叠需要复核|
|OCR / 字框|可选 RapidOCR 拿到行框；投影和连通区域进一步切字|没有默认提供权重；公式、粘连和低置信度保留人工复核|
|笔画轨迹、笔宽|沿可见墨迹、距离场与人工引导点找中心线；可做法向墨量校准|静态输入不能测得真实书写顺序、速度、用力|
|生成与比较|重组笔画输出位图；留出切分、已学字与未见字对照；可选 SDT/GAR-Font 实验|不捆权重、真实训练数据或商业字体。本版不承诺个人字形相似度|
|字体文件|有可扩展的 `FontExporter` 接口|没有完整 TTF/OTF 导出器；PNG 不是可安装字体|

## 导航

- [算法路线、源码索引和研究模块](docs/ARCHITECTURE.md)
- [输入、许可字段和离线使用](docs/INPUT.md)
- [第三方依赖、授权区分与许可边界](docs/DEPENDENCIES.md)
- `handwriting_factory/` 实现和配套离线审阅界面；`tests/` 回归测试；`examples/` 原创合成示例。
- 完整研究环境按需增加 `.[analysis,neural,ocr]`；先自行确认平台支持与许可。多数字形实验需要另备有效的阶段产物与外部权重，不能把未做这些前置条件时的跳过当成成功。初次安装依赖可能联网；合成演示运行不联网。

## 许可证

本项目中项目权利人有权授权的自有源码、测试、原创示例和技术文档采用 [GNU Affero General Public License v3.0 only（AGPL-3.0-only）](LICENSE)。你可以在该许可证条件下使用（包括商业使用）、修改与再分发；再分发适用 AGPL 的版本须遵循其对应源代码及许可通知义务。修改后的版本若通过网络与用户交互，须依第 13 条向这些用户提供免费获取其对应源代码的机会。仅在本机运行不要求将自己的手写资料公开。

随仓第三方代码原有许可证与版权声明不变（尤其是 `handwriting_factory/sdt_network.py` 的 MIT 声明）。详细的分发范围、依赖许可与外部资源限制见 [第三方依赖与权利说明](docs/DEPENDENCIES.md)。任何未明确授权的字库、模型、权重或样本均不随仓提供；本许可不授予这些第三方资源的权利。
