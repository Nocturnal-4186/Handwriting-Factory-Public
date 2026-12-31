# 第三方依赖与资源边界

本目录说明**源码依赖**、**实际随仓分发的第三方实现**与**不分发的资源**。它不是整个项目的许可证。能够下载、能在自己的电脑上运行、得到过别人授权用于实验，都不等于可以把文件转发给群友。

## 随仓的第三方源码

`handwriting_factory/sdt_network.py` 的文件头标出了两个来源：[zh271/handnote 对 SDT 的适配](https://github.com/zh271/handnote/blob/main/handnote/model/sdt.py)（[MIT](https://github.com/zh271/handnote/blob/main/LICENSE)）和 [dailenson/SDT](https://github.com/dailenson/SDT)（[MIT](https://github.com/dailenson/SDT/blob/master/LICENSE)）。保留了两份完整版权及授权声明；本项目修改使用原生张量重排等实现。复制、改动、再分发该文件时不要去掉这些声明。许可针对代码，不当然涵盖模型、样本或数字化字形。未在其余源码发现同类明示转载头；这不构成对所有代码原创性或授权链的证明。

## 由使用者安装的主要依赖，不附 wheel、源码分发包或动态库

| 使用位置 | 项目与上游许可 | 说明 |
|---|---|---|
| 预处理、绘图、合成图 | [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE)，MIT-CMU | 非标准 MIT 文本；打包二进制还需核对捆绑组件。 |
| 数组、科学计算、分类/回归 | [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt)、[SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt)、[scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING)，主体 BSD-3-Clause | 源码条款不代表数组库的每个二进制后端。后两项用于部分研究模块。 |
| 图像处理、距离场与几何 | [OpenCV](https://github.com/opencv/opencv/blob/5.x/LICENSE)，Apache-2.0；[opencv-python 包装](https://github.com/opencv/opencv-python/blob/4.x/LICENSE.txt)，MIT | 包装脚本、OpenCV、[wheel 所含第三方组件](https://github.com/opencv/opencv-python/blob/4.x/LICENSE-3RD-PARTY.txt)条款不同。常规与 headless 包二选一。 |
| PDF 采样、图层分离、矢量与批注读取 | [PyMuPDF](https://github.com/pymupdf/PyMuPDF/blob/main/COPYING)，AGPL-3.0 或商业许可 | [Artifex 许可说明](https://artifex.com/licensing)。源码里直接调用其接口；仅设为选装、让读者自行安装或不附 wheel，并不能自动免除集成、分发与网络服务的义务。对外发布结合版本、做闭源应用或网络服务前，请先确认适用条款与自身授权。 |
| OCR 检测与推理 | [RapidOCR](https://github.com/RapidAI/RapidOCR/blob/main/LICENSE)、[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE)，代码 Apache-2.0；[ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE)，MIT | 部分 OCR 路径要使用者本地提供对应版本的模型/字表；运行库的代码许可不等于所有可下载权重或训练数据的许可。 |
| 神经生成与可选研究模型 | [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE)，BSD 风格、附多方声明；[torchvision](https://github.com/pytorch/vision/blob/main/LICENSE)，BSD-3-Clause | 仅可选训练/推理实验；不附运行时、CUDA 或训练权重。GPU、全部实验及输出质量须独立验证。 |

以所安装版本和实际 wheel 内的 LICENSE/NOTICE 为准；这里不是任意平台全部传递依赖的再分发许可，也不等同于测试通过清单。把项目改成可执行安装包、镜像或服务时需要重新审计。

## 不附带的模型、字库与样本

- **GAR-Font**：本项目的 `gar_font.py` 是适配外部推理入口的代码，不是整个上游实现。已核对[所针对的源代码版本](https://github.com/xTryer-s/GAR-Font/tree/5497161dcc991da74cb34bf04747ac3311cee1d2)及[官方模型卡](https://huggingface.co/xTryer/GAR-Font)：未在该源码树找到许可证文件，模型卡未列明确的权重再分发许可。**不随仓附带其实现、权重及衍生产物，不承诺可再分发。** 研究者若自行获得许可并准备兼容依赖，才可测试相应可选路径。
- **SDT 中文模型、内容字形表与训练数据**：不附带 checkpoint、转换过的内容字形数组或原始数据。原模型涉及 CASIA-OLHWDB；[CASIA 的条件](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html)针对其样本限定学术研究等范围。不能拿代码 MIT 替这些资源授权，也不能据此认定每个衍生权重必然适用相同条款；未获明确权利时不转发。
- **OCR 权重、外部字表与本地训练结果**：不附 ONNX、字体栅格训练集、适配权重或编码后的参数。即使格式转换、压缩、拆分或保留校验值，授权问题仍然存在。项目不能保证只有源码就能复现实验质量。
- **字体**：不附系统字体、个人字体或嵌有真实手写的 PDF。Windows 字体能在本机显示不等于可以复制给他人，参见[微软字体再分发说明](https://learn.microsoft.com/en-us/typography/fonts/font-faq)。可自行选用已获授权的字体；例：[霞鹜臻楷](https://github.com/lxgw/LxgwZhenKai)、[霞鹜文楷 GB Lite](https://github.com/lxgw/LxgwWenkaiGB-Lite) 的 OFL-1.1 条款及保留名称要求；[Fandol](https://ctan.org/pkg/fandol) 的 GPLv3 加字体例外。它们在此只有说明与链接，没有分发文件；也不作训练、模型或字体派生产物可任意再分发的保证。
- **外部运行数据**：需要权利人授权才能处理其他书写者的样本；真实扫描件、切片、授权记录、审阅日志、训练/留出划分与学习出的个人模板均不应加入 Git。手绘几何合成示例不代表真实人的笔迹。

## 项目自身许可

本项目中项目权利人有权许可的自有源码、测试、原创合成示例和技术文档采用 [GNU Affero General Public License v3.0 only](../LICENSE)，SPDX 标识 `AGPL-3.0-only`（不自动采用未来版本）。AGPL 允许商业使用与收费分发，不限制使用目的；分发适用 AGPL 的作品需遵循其对应源代码和许可通知义务，修改版向网络用户提供服务时须依第 13 条提供获取对应源代码的机会。软件运行所得输出不会仅因软件采用 AGPL 就自动采用同一许可，具体仍取决于输出包含的受保护作品及输入授权。

`handwriting_factory/sdt_network.py` 内的两份上游 MIT 版权及全文许可继续有效；适用 AGPL 的组合发布并不撤销这些上游代码的 MIT 权利，也不取代其原有声明。其他上游依赖维持各自许可，特别是 PyMuPDF 的 AGPL/商业双许可；如发行额外组件、打包镜像或提供网络服务，应按实际集成方式核对相应义务。本项目的 AGPL 不为第三方字体、模型、权重、训练数据、外部样本或个人手写素材另行授权，以上明确不附带的资源继续不分发。
