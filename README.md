# RAGDoctor

面向中文复杂文档的 RAG 评测基准与管线选型系统。规格见 [SPEC.md](SPEC.md)，当前处于 M1（骨架 + P1 管线）阶段。

## 快速开始

```bash
uv sync
uv run pytest            # 153 项测试全部离线，不需要 API key
```

## 试一下 P1 管线

需要一个 [SiliconFlow](https://cloud.siliconflow.cn) 的 API key（bge-m3 向量 + DeepSeek 生成共用同一个）。在项目根建 `.env`：

```
SILICONFLOW_API_KEY=sk-你的key
```

然后在自带的 3 个示例 PDF 上提问：

```bash
uv run ragdoctor ask "2024 年公司研发费用同比增长多少？" --docs examples
```

输出答案、检索命中的出处页码、token 消耗与分阶段延迟。`--pipeline` 可指向内置管线名或自己的 YAML。

## 几点说明

- **只支持 PDF**（v1 范围，见 SPEC §1.3）。
- **缓存必开**：向量与 LLM 响应按内容哈希落盘在 `.ragdoctor_cache/`，重跑同样的问题不再花钱。缓存目录默认相对当前工作目录，换目录运行会另起一份——想固定一处就设 `RAGDOCTOR_CACHE_DIR`。
- **API key 只从环境变量读**，不进任何配置文件。`.env` 出于安全只接受配置类变量名，代理与 TLS 证书类变量会被忽略（需要设代理请在 shell 里 `export`）。
- 换生成模型只需改 `ragdoctor/configs/baseline.yaml` 里的 `base_url` / `model` / `api_key_env` 三行。

## 路线图

M2 评测层（genqa、页对齐检索指标、LLM-as-judge、成本统计）→ M3 P2 管线 + HTML 报告 → M4 P3 视觉管线 + CDocRAG-mini 数据集。详见 [SPEC.md](SPEC.md) §7。
