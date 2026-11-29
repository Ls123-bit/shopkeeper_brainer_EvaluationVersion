# 多格式文档导入 + OCR 准确率改造 · 设计文档

> 日期: 2026-11-15
> 范围: `knowledge/processor/import_processor/` 多格式支持 + `parsers/ocr/` OCR 准确率方案
> 方法: grill-me 三轮访谈定稿（27 项决策），四阶段实施

## 一、目标

导入管道从「仅支持 PDF/MD」扩展为支持 **Word (.docx)、Excel (.xlsx)、PPT (.pptx)、TXT、HTML、扫描件图片**，并落地四项 OCR 准确率方案：多引擎对比、图像预处理、公式特殊处理（Mathpix）、后处理校验。

## 二、总体架构（双轨制）

```
                            ┌─ .pdf ────→ pdf_to_md_node（MinerU，含扫描PDF）─┐
entry_node（按后缀三路由）───┼─ .md ─────→ md_to_img_node ─────────────────────┤
                            └─ 其余格式 ─→ parse_to_md_node（Factory）────────┤
                                          docx/xlsx/pptx/txt/html/图片       ↓
                                                    document_split_node
                                                    → item_name_recognition_node
                                                    → embedding_chunks_node
                                                    → import_milvus_node
```

- **PDF 主线不动**：MinerU 本身能解析扫描版 PDF，不重复造轮子
- 新格式全部汇入 `md_to_img_node`（无图 md 自动跳过图片逻辑，下游四节点零改动）
- 旧格式 `.doc/.xls/.ppt` 明确不支持，报错提示「另存为新格式」

## 三、parsers/ 包结构

```
knowledge/processor/import_processor/parsers/
├── base.py            # DocumentParser ABC + ParseResult(md_path, parser_name, warnings)
├── factory.py         # DocumentParserFactory：后缀→解析器；get_parser_factory() 全局单例
├── md_utils.py        # 表格转 MD / 单元格转义 / 空行列裁剪
├── docx_parser.py     # 标题→#、列表→-、表格→MD表、内嵌图片提取
├── xlsx_parser.py     # sheet→##小节、>50行分块（表头+N行）、合并单元格、隐藏sheet跳过
├── pptx_parser.py     # slide→##、形状递归、图片提取、演讲者备注
├── txt_parser.py      # 编码 try 链 utf-8→gb18030→latin-1
├── html_parser.py     # bs4 预清洗 + html2text；本地图片拷贝改写 / data URI 落盘 / 远程URL保留
├── image_parser.py    # 扫描件：拆帧→OCR链路→原图嵌入
└── ocr/
    ├── engine.py          # OCREngine ABC + OCRResult + score_ocr_result
    ├── rapid_engine.py    # 主引擎（onnxruntime，懒加载）
    ├── tesseract_engine.py# 二级引擎（binary 缺失自动跳过）
    ├── preprocess.py      # none/light/full 三档 OpenCV 流水线
    ├── formula.py         # FormulaRecognizer + MathpixRecognizer（整图级 v1）
    └── postprocess.py     # RuleCorrector（必跑）+ LLMCorrector（可选）
```

**接口约定**：
- 解析器 **state-agnostic**：`parse(file_path, output_dir) -> ParseResult`，节点层负责映射回 state
- 产物目录：`{file_dir}/{stem}_parsed/{stem}.md` + `images/` 子目录（精确匹配 `md_to_img_node.py` 的 `md_path.parent/"images"` 约定）
- 工厂未命中 → `UnsupportedFormatError(ValidationError)`；解析失败 → `DocumentParseError(FileProcessingError)`，fail-fast

## 四、OCR 准确率链路

| 方案 | 实现 |
|---|---|
| 多引擎对比 | RapidOCR 必跑 → `score = 0.7×平均置信度 + 0.3×可打印字符占比`（U+FFFD 乱码符计入非打印）→ 低于阈值触发 Tesseract（full 预处理后重试）取高分；`OCR_SECONDARY_ENGINE=off` 可禁用 |
| 图像预处理 | `light`（灰度+高斯去噪）默认；低置信度重试升级 `full`（追加 OTSU 二值化）——预处理参与重试升级 |
| 公式特殊处理 | 数学符号密度（≥3 个或 >2%）触发 → `MATHPIX_API_KEY`（格式 `app_id:app_key`）已配置才调 Mathpix v3/text 整图替换文本；成功后**跳过规则纠错**防误伤 LaTeX；无 key/失败 → warning + 普通 OCR 降级 |
| 后处理校验 | 规则层必跑（字母间 0→O、1→l、rn→m，拉丁字母上下文限定不碰中文）；LLM 纠错 `OCR_LLM_CORRECT=true` 才开，用 `default_model`，失败保留原文 |

## 五、格式转换细节决策

| 格式 | 关键决策 |
|---|---|
| docx | 跨行合并单元格值**复制到每一行**（切片后每行自包含，检索友好）；同行跨列仅首格 |
| xlsx | 隐藏 sheet 跳过+warning；尾部空行列裁剪；分块标题带 Excel 实际行号 |
| pptx | 组合形状递归；备注以 `>` 引用块追加 |
| html | data URI 解码落盘（防巨型 base64 污染切片）；远程 URL 保留（md_to_img 找不到自动跳过） |
| 图片 | 多帧 TIFF 逐页拆 `## 第 N 页`；单帧嵌**原图**（保留原始质量）让下游 VL 总结复用 |

## 六、配置项（全部可在 .env 覆盖）

| 配置 | 默认 | 说明 |
|---|---|---|
| `EXCEL_MAX_TABLE_ROWS` | 50 | Excel 大表分块行数 |
| `OCR_CONFIDENCE_THRESHOLD` | 0.6 | 触发二级引擎的分数线 |
| `OCR_PREPROCESS` | light | none/light/full |
| `OCR_SECONDARY_ENGINE` | auto | auto/off |
| `MATHPIX_API_KEY` | 空 | `app_id:app_key`，空=公式禁用 |
| `OCR_LLM_CORRECT` | false | LLM 纠错层开关 |

新增依赖见 `knowledge/requirements.txt`（python-docx / openpyxl / python-pptx / bs4 / lxml / html2text / Pillow / rapidocr-onnxruntime / pytesseract / opencv-python / pytest）。

## 七、改动文件清单

**新增**：`parsers/` 全部 13 个文件、`nodes/parse_to_md_node.py`、`tests/conftest.py`、`tests/parsers/*`（7 个测试文件）、`tests/test_stage_c_graph.py`、本文档

**修改**：`main_graph.py`（节点注册+三路路由+新边）、`nodes/entry_node.py`（三路由）、`state.py`（+is_parse_enabled/+parser_name）、`config.py`（6 个新配置）、`exceptions.py`（+2 异常）、`service/upload_service.py`（后缀前置校验）、`api/import_router.py`（转 HTTP 400）、`front/import.html`（accept 白名单+文案+进度步数）、`requirements.txt`、`.env`

## 八、测试

- **91 个单测全部通过**（`pytest tests/`，约 40s）
- 覆盖：工厂路由 / 各格式解析器 / 合并单元格 / 大表分块 / 编码链 / 图片分治 / 打分公式 / 预处理 / 公式判定 / image_parser 全分支（引擎 mock）/ 图编译与三路路由 / 六格式节点级烟囱（图片用真实 RapidOCR）
- 未覆盖（需真实服务，人工验证）：完整图链路（embedding/Milvus/MinIO/OpenAI）、Mathpix 真实调用、Tesseract 实机对比

## 九、遗留与后续（v2 候选）

1. 公式识别区域级升级（用 `OCRResult.line_boxes` 裁剪，接口已预留）
2. 远程 HTML 图片下载
3. OCR 结果逐行置信度写入 state 供前端展示
4. Tesseract 需系统安装：`winget install UB-Mannheim.Tesseract`（中文需 chi_sim 语言包）
5. Mathpix 为付费 API：注册后把 `app_id:app_key` 填入 `MATHPIX_API_KEY`
