# 中科大选课问答 RAG

按课程、教师和修读学期检索历史点评，为作业、教材、考核方式等问题提供可定位到原文的依据。此仓库提供项目检索与回答的核心实现、无权重演示、可选本地模型推理和离线实验汇总。

**示例**　查询“示例甲老师的《回声设计实验》2025秋作业要求提交什么？”会检索到合成点评 1。检索结果附有学期、原文、点评编号及字符区间。省略教师但存在同名课程时，系统先澄清。示例课程、教师标签与点评均为专门编写的虚构材料。

## 快速运行

在项目根目录使用 Python 3.12：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/demo.py
python scripts/demo.py --question '《回声设计实验》2025秋的作业要求是什么？'
python scripts/demo.py --expand
PYTHONPATH=src:scripts python -m unittest discover -s tests -v
python scripts/benchmark_scoring.py
```

基础演示采用 BM25 检索，不调用大模型。返回 `evidence_ready` 表示已选出可交给阅读器的材料。若用户范围存在歧义或缺少相关证据，分别返回 `clarify`、`insufficient`。

## 浏览器演示

在项目根目录运行：

```bash
python scripts/serve_course_agent_release_v7.py --port 18877
```

打开 <http://127.0.0.1:18877/>，提交已填好的合成课程问题。点“本地全文”可查看对应点评并高亮命中片段。若按下文配置本地模型，在启动命令后加入 `--generate` 即可查看生成结论及“核对引文”链接，点击会高亮所引的具体句子。网页与命令行复用同一份课程范围、检索及证据处理代码，默认仅监听本机。

## 模型推理

基础环境另装 `python -m pip install -r requirements-reranker.txt`。将可合法获取的 BAAI/bge-small-zh-v1.5 与 BAAI/bge-reranker-base 模型及分词器放到本机目录后，可运行以下命令。模型从指定目录加载。

```bash
python scripts/demo.py --encoder /path/to/bge-small-zh-v1.5 --strategy fixed_fusion
python scripts/demo.py --encoder /path/to/bge-small-zh-v1.5 --reranker /path/to/bge-reranker-base --strategy always_rerank
```

在 Apple Silicon 上，可用单独的 Python 环境运行 MLX 阅读器。历史实验使用 mlx 0.32.4、mlx-lm 0.32.2 和本地 Qwen3-1.7B MLX 4bit 权重。配置如下后，在任一检索命令后增加 `--generate`：

```bash
export COURSE_AGENT_MODEL_PATH=/path/to/Qwen3-1.7B-MLX-4bit
export COURSE_AGENT_MLX_PYTHON=/path/to/mlx-environment/bin/python
```

## 自备语料

只使用自己编写或获准使用的材料。参照 [合成语料](examples/reviews.json) 编写 UTF-8 JSON 数组，用 `--data /path/to/reviews.json` 指定。每条含唯一正整数 `review_id`、区分教师组的 `course_id`、课程 `name`、`teacher_group`、修读 `term`、可回查的 `source` 和已清洗的 `text`。字符位置以该正文为准。内存索引按片段切分、在查询时限制范围，适合研究与小规模演示。原站点数据库、网页、点评原文、训练权重、个人配置不在发行范围内。

## 实现与评测

| 组件 | 实现 |
|---|---|
| 课程范围与动作 | [策略实现](scripts/course_agent_policy_v1.py) 解析教师、课程与学期，判断澄清、取证与缺证 |
| 召回与重排 | [BM25 与 RRF](src/course_rag/hybrid_retrieval_v1.py)、[范围内打分](src/course_rag/scoped_search.py)、[本地交叉编码器](src/course_rag/reranker_v1.py) |
| 逐项作答 | [grounded-v3 阅读器](scripts/course_agent_grounded_generation_v3.py) 拆出问题子项、提名证据、调用本地模型，核对摘录中的具体依据 |
| 引用与上下文 | [字符定位](scripts/ask_course_agent_v1.py)、[同点评扩窗](scripts/course_agent_context_window_v7.py)、[成对引用核验](scripts/course_agent_citation_reliability_v7.py) |

[排序头训练示例](scripts/finetune_course_reranker_head_v1.py) 提供可运行的成对偏好优化对照。[离线证据路由](scripts/course_agent_reopen_evidence_v7.py) 在确认课程范围、字符区间、摘要和字节预算后，检验是否应把命中材料再交给阅读器。

历史对照中，固定融合的前四条已知证据命中为 19/24，重排后为 22/24。独立不足题上逐项作答将缺证仍答由 8/16 降至 1/16。[实验设计、其他指标与适用范围](docs/evaluation.md)
