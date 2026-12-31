# 本地输入与授权

为了先看效果，请运行 `python -m examples.synthetic_demo`，它不触碰真实资料。

若要测试输入管线，先运行 `python -m handwriting_factory init`，把自己的获准文件放在 `INPUT/demo/`。在该目录新建 `authorization.json`。下面仅为**数据结构示例**：默认值是拒绝，绝非已获得许可。只有许可确实覆盖相应目的时，才可将对应字段改成 true 并填本机真实授权依据。

```json
{"writer_id":"demo","preprocess":false,"reference":"","separate":false,"separation_reference":"","revoked":false}
```

`ingest` 需要预处理权限；PDF 用 `sample-pdf`，图层分离用 `separate`。切字、导出、训练和后续研究需要各自的授权文件及合法来源，并非预处理授权自动覆盖。姓名与联系方式勿用作 writer_id；不要寄送包含个人数据的错误日志、模型或还原包。即便只在本机处理，也应审阅流程、控制访问并按需清理产物。

研究 OCR 的指定 ONNX 文件默认不受信任：用本机可信来源提供它的 SHA-256，并设置 `HF_OCR_MODEL_SHA256`。Linux 中文预览支持部分模块使用 `HF_CJK_FONT` 引用已合法安装的字体路径。研究用 Cursive 预训练通过 `HF_TRAIN_FONTS` 提供具备相应训练许可的本机字体列表，用系统路径分隔符分开。需要特殊左右结构字表时，可配置 `HF_LEFT_RIGHT_CHARS`。涉及旧版 Windows 字体或本地权重的分支不会随公开候选分发相应文件。
