# 广东广电网络 · 智慧家庭 RAG 问答库（面试项目 PoC）

面向 **广东广电网络 AI 技术工程师（应用开发岗）** 面试的演示项目：
用广东广电官网公开资料 + 友商智能家居手册，做一个**带出处、能拒答**的智慧家庭问答库。

**GitHub**：https://github.com/DarlingDowlin/gd-smart-home-rag

![界面预览](docs/screenshot-home.png)

<details>
<summary>问答结果截图</summary>

![问答结果](docs/screenshot-answer.png)

</details>

> 当前阶段：采集 → 解析 → 切块 → 向量化 → BM25+向量混合检索 → rerank → **LLM 带出处回答/拒答** → **50 题检索评测 + 消融** → **网页 demo**（均已跑通）。
> 生成质量评测（50 题 LLM）：见 `eval/REPORT_GEN.md`。

## 快速开始（克隆后）

```bash
pip install -r requirements.txt
# 可选：复制 .env.example 为 .env，填 DEEPSEEK_API_KEY（不填也能走抽取式兜底）
python app/server.py --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

- 仓库自带 `chunks.jsonl` 与 `index/`，克隆后可直接启动；首次启动会从 hf-mirror 自动下载 embedding / reranker 模型（约 370MB）。
- 仓库**不提交** `raw/`、`corpus/`、`models/`（原始网页/PDF 与大模型文件，约 385MB），可用下面的采集 / 解析 / 向量化脚本重新生成。
- `.env` 已在 `.gitignore` 中，API Key 不会进仓库。

## 目录结构

```
gd-rag/
├─ scripts/
│  ├─ fetch_gcable.py        # 抓广东广电官网公开资料（标准库，零依赖）
│  ├─ fetch_vendor_pdfs.py   # 下载西蒙 / TP-LINK 智能家居手册 PDF
│  ├─ parse_pdfs.py          # PDF 抽文本 + 页级 JSONL（pymupdf）
│  ├─ chunk_corpus.py        # 官网正文 + PDF 页级文本切块
│  ├─ embed_corpus.py        # bge-small-zh-v1.5 (ONNX) 向量化
│  ├─ reranker.py            # bge-reranker-base (ONNX int8) 重排
│  ├─ search.py              # BM25 + 向量 + RRF + rerank 检索 CLI
│  ├─ answer.py              # 检索 → 带出处生成 → 拒答（LLM 可选）
│  ├─ eval.py                # 50 题检索评测 + 消融实验
│  ├─ eval_gen.py            # 50 题生成质量评测（LLM 真调）
│  └─ md_to_docx.py          # 面试同步文档 Markdown → Word
├─ raw/gd/                   # 官网原始 HTML（38 篇）
├─ raw/vendor/               # 友商 PDF 原文件（5 份）
├─ corpus/gd/                # 清洗后的正文 txt（26 篇）
├─ corpus/gd_excluded/       # 图片页/空页（12 篇，留作 OCR 素材）
├─ corpus/vendor/            # PDF 文本 + 页级 pages.jsonl
├─ models/                   # 模型文件（bge-small-zh / bge-reranker-base）
├─ index/                    # embeddings.npy + chunk_ids.json
├─ docs/                     # 面试同步文档（Markdown）
├─ eval/                     # 评测集 + 评测报告 + 结果
├─ app/                      # 网页 demo（server.py + index.html）
├─ chunks.jsonl              # 128 个检索块（带完整元数据）
├─ chunks_stats.json         # 切块统计
├─ manifest.jsonl            # 官网语料清单
├─ manifest_vendor.jsonl     # 友商 PDF 清单
├─ manifest_vendor_text.jsonl# PDF 解析结果清单
└─ requirements.txt
```

## 当前语料

| 来源 | 抓取 | 可用 | 说明 |
|---|---|---|---|
| 官网 · 广电产品 | 8 | 6 | 数字家庭、智能网关、宽带、谷豆… |
| 官网 · 业务指南 | 5 | 0 | 正文是图片，需 OCR |
| 官网 · 公司/弘智科技 | 1 | 0 | 图片页 |
| 官网 · 新闻（AI 电视、鳌鱼平台、AI 专岗…） | 21 | 17 | 公司动态/业务介绍 |
| 官网 · 资费公示 | 3 | 3 | 硬件、数字家庭、增值业务标准资费 |
| **官网合计** | **38** | **26 篇 / 约 3.1 万字** | |
| 友商手册 PDF | 5 | 3 份有文字 | Tapo 摄像头手册、C225/S505D 数据表 |
| 友商手册 PDF（图片型） | 2 | 0 | 西蒙 E6、i6 Air → 需 OCR |

切块：**128 块**（官网 77 / PDF 51），平均 385 字，target=450 / max=700 / 相邻重叠 1 句。

## 检索链路

```
query
 ├─ BM25（jieba 分词，k1=1.5, b=0.75）────────┐
 └─ 向量（bge-small-zh-v1.5, 512 维, CLS）────┴─ RRF(k=60) ─ top20 ─ bge-reranker-base ─ topK
```

- **Embedding**：`BAAI/bge-small-zh-v1.5` ONNX（90MB，512 维，CPU 推理 128 块约 20 秒）
  - query 侧带 BGE 推荐前缀「为这个句子生成表示以用于检索相关文章：」
- **Rerank**：`bge-reranker-base` ONNX int8（266MB）
- 模型从 `hf-mirror.com` 下载（huggingface 直连不通）
- 每条 hit 都带 `chunk_id / title / source_type / vendor / page / url`

## 回答生成与拒答

`scripts/answer.py` 把检索 topK 拼成【资料】交给 LLM，要求只根据资料回答、每个事实标 `[编号]`、资料不足就拒答。
回答里的 `[n]` 会映射回 chunk 的标题 / 厂商 / 页码 / 链接。

- LLM（OpenAI 兼容）：`LLM_API_KEY`（或 `DEEPSEEK_API_KEY`）、`LLM_BASE_URL`（默认 https://api.deepseek.com）、`LLM_MODEL`（默认 deepseek-chat）
- 项目根目录 `.env` 会被自动读取（`DEEPSEEK_API_KEY=...`，已在 `.gitignore`），不写进代码
- 没配 key 时退化为**抽取式回答**（直接返回命中原文 + 引用），离线也能跑通
- 两道拒答闸：
  1. 检索层：top1 rerank 分数 < 0 → 直接拒答（正题实测 4.2–5.3，离题 -1.5 ~ -8.3）
  2. 生成层：LLM 输出"资料不足/无法回答" → 拒答

## 评测结果（50 题：40 可回答 + 10 拒答）

| 方法 | Hit@1 | Hit@3 | Hit@5 | MRR@10 | 关键词覆盖@5 | 平均耗时 |
|---|---|---|---|---|---|---|
| BM25 | 0.82 | 0.93 | 0.95 | 0.876 | 0.82 | 514 ms |
| 向量 | 0.78 | 0.97 | 1.00 | 0.863 | 0.85 | 572 ms |
| 混合(RRF) | 0.90 | 0.97 | 0.97 | 0.942 | 0.88 | 566 ms |
| 混合+Rerank | 0.90 | 0.97 | 1.00 | 0.938 | 0.94 | 11942 ms |

- 混合检索把 Hit@1 从 0.82 / 0.78 提到 0.90；Rerank 把 Hit@5 补到 1.00、关键词覆盖提到 0.94（但 CPU 上约 12 秒/题）
- 拒答（阈值 0）：拒答召回 1.00、误拒 3/40、总准确 0.94；阈值扫描见 `eval/REPORT.md`
- 详细口径与失败案例：`eval/REPORT.md`；原始结果：`eval/results.json`

## 生成质量评测（50 题，LLM 真调）

- 拒答：召回 1.00（10/10）、误拒 5/40（0.125）、总准确 0.90
- 可回答且未拒答的 35 题：关键点覆盖率 0.97（繁简/同义归一后；字面 0.84）、引用命中率 1.00、引用非空 1.00
- 平均耗时约 10.5 秒/题（CPU 重排 top20 + LLM）
- 发现：文档级 Hit 会高估检索（V03 文档对、块错），要补 chunk 级/答案级评测
- 详见 `eval/REPORT_GEN.md`、`eval/gen_results.json`

## 网页 Demo

```bash
python app/server.py --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

- 纯标准库 `http.server`，无第三方 web 依赖
- 功能：提问、切换检索方式（混合+重排 / 混合 / 向量 / BM25）、TopK、示例问题、
  回答 + 引用来源（可点原链接/页码）+ 检索命中面板（chunk_id / 来源 / 分数 / 原文片段）
- 界面：暖纸色 + 钴蓝编辑风（衬线标题、遮罩滑入、滑动 tab 指示、自定义光标）
- 深链：`/?q=问题&mode=bm25` 可直接打开并提问（mode 可省略）
- 启动时后台预热模型；CPU 上重排 top20 约 10 秒，页面显示耗时
- LLM key 通过项目 `.env` 自动读取；没配 key 时自动走抽取式兜底

## 用法

```bash
pip install -r requirements.txt

python scripts/fetch_gcable.py       # 重抓官网（幂等）
python scripts/fetch_vendor_pdfs.py  # 重下手册 PDF
python scripts/parse_pdfs.py         # PDF → 文本 + 页级 jsonl
python scripts/chunk_corpus.py       # 切块 → chunks.jsonl
python scripts/embed_corpus.py       # 向量化 → index/embeddings.npy

python scripts/search.py "数字家庭有哪些业务？" --topk 5 --rerank
python scripts/answer.py "数字家庭有哪些业务？" --topk 5 --json
python scripts/eval.py              # 跑 50 题检索评测 + 消融
python scripts/eval_gen.py --rerank-topn 20   # 生成质量评测（会调 LLM）
python app/server.py --port 8000    # 网页 demo
```

配好 LLM key 后：

```powershell
$env:DEEPSEEK_API_KEY="sk-xxx"
python scripts/answer.py "数字家庭有哪些业务？"
```

`--mode bm25|vector|hybrid` 可切换检索方式；`--json` 输出结构化结果。

## 数据来源与合规

- 全部来自官网公开页面和官网公开下载的手册，**不含内部资料**
- 每条都记了 `source_type`、`vendor`、`url`、`published_at`，检索时可按来源过滤
- 友商资料用于「多源检索 / 来源区分」测试，**默认不参与广电业务问答**

## 已知问题 / 下一步

1. **图片页**：10 篇官网图片页 + 2 份图片型 PDF（西蒙）未 OCR → 可留作「图片文档+OCR」加分项
2. **LLM key**：已放项目 `.env`（不提交），LLM 生成与网页 demo 已跑通
3. **rerank 延迟**：CPU top20 约 12 秒/题；演示可 --rerank-topn 10（约 5.5 秒，但误拒会略多）
4. **下一步**：生成质量评测（答案/引用正确率）结果见 `eval/REPORT_GEN.md`；更多评测题
5. 面试同步文档见 `docs/广东广电智慧家庭RAG面试同步文档.md`（桌面也有 Word 版）
