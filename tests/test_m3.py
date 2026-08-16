"""M3 组件测试：BM25/混合检索、rerank、MinerU 解析、标题切块、HTML 报告。

全部离线。BM25 单测用注入的 splitter stub（设计文档 §4.5 陷阱 3：jieba 首次
加载 0.4 秒会拖慢套件），jieba 真分词器只留一个冒烟用例。
"""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from ragdoctor.chunkers.by_heading import ByHeadingChunker
from ragdoctor.core.schema import Chunk, Document, Page, RetrievedChunk
from ragdoctor.parsers.mineru import MinerUParser, html_table_to_text, parse_content_list
from ragdoctor.rerankers.api_rerank import ApiReranker
from ragdoctor.retrievers.bm25 import BM25Retriever, cjk_bigrams, zh_splitter
from ragdoctor.retrievers.hybrid_rrf import HybridRRFRetriever, rrf_fuse


class CharTokenizer:
    def encode_offsets(self, text):
        return [(i, i + 1) for i in range(len(text))]


def _stub_splitter(text: str) -> list[str]:
    """确定性 stub：按 2 字符切——足以让 BM25 有词可匹配，且跑得飞快。"""
    return [text[i : i + 2] for i in range(0, len(text), 2)]


def _chunks(*texts: str, doc: str = "d.pdf") -> list[Chunk]:
    return [
        Chunk(chunk_id=f"{doc}::c{i:04d}", doc_id=doc, text=t, pages=[1],
              token_count=len(t))
        for i, t in enumerate(texts)
    ]


# --------------------------------------------------------------------------------------
# BM25 与分词
# --------------------------------------------------------------------------------------


class TestZhSplitter:
    def test_cjk_bigrams_only_within_runs(self):
        """二元组只在连续 CJK 段内生成，不横跨标点/数字/拉丁。"""
        assert cjk_bigrams("公司研发") == ["公司", "司研", "研发"]
        assert cjk_bigrams("A公司12.4%费用") == ["公司", "费用"]

    def test_zh_splitter_smoke(self):
        """jieba 真分词器冒烟：数字串完整保留 + bigram 并集（§4.5 的两条核心论据）。"""
        tokens = zh_splitter("研发费用4.56亿元，同比增长18.3%。")
        joined = " ".join(tokens)
        assert "4.56" in joined and "18.3%" in joined  # jieba 保留数字+符号
        assert "研发" in tokens and "费用" in tokens
        assert "研发" in cjk_bigrams("研发费用")  # bigram 补召回


class TestBM25Retriever:
    def test_relevant_chunk_ranked_first(self):
        """字面精确命中必须排到最前——这是 P2 加 BM25 半边的全部理由。"""
        retriever = BM25Retriever(top_k=2, splitter=_stub_splitter)
        retriever.build(_chunks(
            "公司研发费用为4.56亿元",
            "单节点吞吐量12000QPS",
            "补贴按设备投入20%计算",
        ))
        hits = retriever.search(query_text="研发费用多少亿元")
        assert hits[0].chunk.text == "公司研发费用为4.56亿元"
        assert [h.rank for h in hits] == list(range(1, len(hits) + 1))

    def test_empty_query_text_rejected(self):
        retriever = BM25Retriever(top_k=2, splitter=_stub_splitter)
        retriever.build(_chunks("正文"))
        with pytest.raises(ValueError, match="查询文本"):
            retriever.search(query_text="  ")

    def test_not_built_rejected(self):
        with pytest.raises(RuntimeError, match="build"):
            BM25Retriever(splitter=_stub_splitter).search(query_text="q")


# --------------------------------------------------------------------------------------
# RRF 融合与混合检索
# --------------------------------------------------------------------------------------


def _hit(cid: str, rank: int, text: str = "t") -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(chunk_id=cid, doc_id="d.pdf", text=text, pages=[1]), score=0.5, rank=rank
    )


class TestRRFFuse:
    def test_both_sides_agree_ranks_first(self):
        """两侧都排前的 chunk 融合后仍第一；只在单侧出现的靠后。"""
        fused = rrf_fuse(
            ([_hit("a", 1), _hit("b", 2), _hit("c", 3)],
             [_hit("b", 1), _hit("a", 4), _hit("d", 2)]),
            top_k=4,
        )
        # b 两侧均衡（dense 2 + sparse 1）压过单侧冠军 a（dense 1 + sparse 4）——
        # 这正是 RRF 的设计意图：共识比单边强更有说服力
        assert [h.chunk.chunk_id for h in fused][:2] == ["b", "a"]
        assert [h.rank for h in fused] == list(range(1, len(fused) + 1))

    def test_deterministic_tie_break(self):
        """平票按 (首个出现的排名, chunk_id) 定序——可复现性是硬要求。"""
        fused1 = rrf_fuse(([_hit("x", 1)], [_hit("y", 1)]), top_k=2)
        fused2 = rrf_fuse(([_hit("x", 1)], [_hit("y", 1)]), top_k=2)
        assert [h.chunk.chunk_id for h in fused1] == [h.chunk.chunk_id for h in fused2]

    def test_top_k_truncates(self):
        fused = rrf_fuse(([_hit("a", 1), _hit("b", 2), _hit("c", 3)], []), top_k=2)
        assert len(fused) == 2


class TestHybridRetriever:
    def test_dense_and_sparse_fused(self):
        """混合检索 = 向量语义 + 字面精确，两侧候选进同一池融合。"""
        chunks = _chunks(
            "公司研发费用为4.56亿元",
            "单节点吞吐量12000QPS",
            "研发人员1240人占比31.5%",
        )
        # det 向量：让第 0 块在 dense 侧排第一（复用 helpers 的确定性向量）
        from tests.helpers import det_vector

        retriever = HybridRRFRetriever(
            top_k=2, fetch_multiplier=2, splitter=_stub_splitter
        )
        retriever.build(chunks, [det_vector(c.text) for c in chunks])
        hits = retriever.search(det_vector("公司研发费用"), query_text="研发费用亿元")
        assert 1 <= len(hits) <= 2
        # det 向量是假的（按字符和），dense 侧排序随机；融合的价值在于把
        # 两侧共识顶上来：含「研发/费用/亿元」的 c0000 与 c0002 必须占据前二
        top2 = {h.chunk.chunk_id for h in hits}
        assert top2 <= {"d.pdf::c0000", "d.pdf::c0002"}

    def test_missing_query_text_rejected(self):
        retriever = HybridRRFRetriever(top_k=2, splitter=_stub_splitter)
        retriever.build(_chunks("正文"), [[1.0, 0.0]])
        with pytest.raises(ValueError, match="查询文本"):
            retriever.search([1.0, 0.0], query_text="")


# --------------------------------------------------------------------------------------
# rerank
# --------------------------------------------------------------------------------------


def _rerank_handler(calls: list | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if calls is not None:
            calls.append(body)
        # 服务端把第 2 个文档排最前（index=1），只回 top 2
        return httpx.Response(200, json={
            "results": [
                {"index": 1, "relevance_score": 0.97},
                {"index": 0, "relevance_score": 0.41},
            ],
            "usage": {"total_tokens": 210},
        })

    return handler


class TestApiReranker:
    def test_rerank_reorders_renumbers_truncates(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RAGD_RERANK_KEY", "sk-test")
        calls: list = []
        reranker = ApiReranker(
            base_url="https://fake.test/v1", model="rr", api_key_env="RAGD_RERANK_KEY",
            top_n=2, cache_dir=str(tmp_path / "cache"),
            transport=httpx.MockTransport(_rerank_handler(calls)),
        )
        hits = [_hit("a", 1, "文档一"), _hit("b", 2, "文档二"), _hit("c", 3, "文档三")]
        reranked, usage = asyncio.run(reranker.rerank("查询", hits))

        # rank 重排为 1..N（R4：rank 是唯一权威顺序），服务端顺序生效，截断到 top_n
        assert [h.chunk.chunk_id for h in reranked] == ["b", "a"]
        assert [h.rank for h in reranked] == [1, 2]
        assert usage.prompt_tokens == 210 and usage.requests == 1
        assert calls[0]["documents"] == ["文档一", "文档二", "文档三"]

    def test_cache_second_call_zero_requests(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RAGD_RERANK_KEY", "sk-test")
        calls: list = []
        reranker = ApiReranker(
            base_url="https://fake.test/v1", model="rr", api_key_env="RAGD_RERANK_KEY",
            top_n=2, cache_dir=str(tmp_path / "cache"),
            transport=httpx.MockTransport(_rerank_handler(calls)),
        )
        hits = [_hit("a", 1, "x"), _hit("b", 2, "y")]
        asyncio.run(reranker.rerank("查询", hits))
        _, usage = asyncio.run(reranker.rerank("查询", hits))
        assert len(calls) == 1 and usage.requests == 0  # 本地缓存命中

    def test_partial_results_backfilled_in_order(self, tmp_path, monkeypatch):
        """服务端漏回部分文档时按原顺序补齐——静默丢候选等于暗中缩上下文。"""
        monkeypatch.setenv("RAGD_RERANK_KEY", "sk-test")

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"results": [{"index": 2, "relevance_score": 0.9}]})

        reranker = ApiReranker(
            base_url="https://fake.test/v1", model="rr", api_key_env="RAGD_RERANK_KEY",
            top_n=2, cache_dir=str(tmp_path / "cache"),
            transport=httpx.MockTransport(handler),
        )
        hits = [_hit("a", 1, "x"), _hit("b", 2, "y"), _hit("c", 3, "z")]
        reranked, _ = asyncio.run(reranker.rerank("查询", hits))
        assert [h.chunk.chunk_id for h in reranked] == ["c", "a"]

    def test_empty_hits_short_circuit(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RAGD_RERANK_KEY", "sk-test")
        reranker = ApiReranker(
            base_url="https://fake.test/v1", model="rr", api_key_env="RAGD_RERANK_KEY",
            cache_dir=str(tmp_path / "cache"),
            transport=httpx.MockTransport(lambda req: pytest.fail("不应发请求")),
        )
        reranked, usage = asyncio.run(reranker.rerank("查询", []))
        assert reranked == [] and usage.requests == 0


# --------------------------------------------------------------------------------------
# MinerU 解析与标题切块
# --------------------------------------------------------------------------------------


class TestParseContentList:
    def test_items_mapped_to_pages_with_headings(self):
        items = [
            {"type": "title", "text": "第一章 总则", "text_level": 1, "page_idx": 0},
            {"type": "text", "text": "本办法适用于……", "page_idx": 0},
            {"type": "title", "text": "第二章 补贴标准", "text_level": 1, "page_idx": 1},
            {"type": "text", "text": "按设备投入的 20% 补贴。", "page_idx": 2},
        ]
        doc = parse_content_list("policy.pdf", items, num_pages=4)
        assert doc.num_pages == 4  # 物理页数来自 PDF，不依赖 content_list 是否漏尾页
        assert doc.pages[0].text.startswith("# 第一章 总则")
        assert "20%" in doc.pages[2].text
        assert doc.pages[3].text == ""  # 无条目的页保留为空页（页对齐需要物理页存在）

    def test_html_table_preserves_numbers_and_alignment(self):
        html = "<html><body><tr><td>营业收入</td><td>28.76</td></tr><tr><td>同比变动</td><td>+12.4%</td></tr></body></html>"
        text = html_table_to_text(html)
        assert text == "营业收入 | 28.76\n同比变动 | +12.4%"

    def test_mineru_missing_binary_gives_guidance(self, tmp_path, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda name: None)
        parser = MinerUParser(work_dir=tmp_path)
        with pytest.raises(RuntimeError, match="mineru"):
            parser.parse(tmp_path / "任何.pdf")

    def test_cached_content_list_reused_without_cli(self, tmp_path):
        """work_dir 指向预跑输出时不再调 CLI（离线路径）。"""
        cached = tmp_path / "stem" / "auto"
        cached.mkdir(parents=True)
        (cached / "content_list.json").write_text(
            json.dumps([{"type": "text", "text": "缓存的正文", "page_idx": 0}], ensure_ascii=False),
            encoding="utf-8",
        )
        pdf = tmp_path / "stem.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")  # fitz 打不开真 PDF 时 num_pages 会炸——这里只测缓存路径
        parser = MinerUParser(work_dir=tmp_path)
        items = parser._load_content_list(pdf)
        assert items[0]["text"] == "缓存的正文"


class TestByHeadingChunker:
    def _doc(self, pages: dict[int, str], doc_id: str = "d.pdf") -> Document:
        return Document(
            doc_id=doc_id, source_path=f"/tmp/{doc_id}",
            pages=[Page(page_no=n, text=t) for n, t in sorted(pages.items())],
        )

    def test_sections_split_and_pages_tracked(self):
        doc = self._doc({
            1: "前言文字\n# 第一章\n第一章正文",
            2: "第一章跨页正文\n# 第二章\n第二章正文",
        })
        chunks = ByHeadingChunker(CharTokenizer(), max_tokens=500).chunk(doc)
        texts = [c.text for c in chunks]
        assert any(t.startswith("# 第一章") and "跨页正文" in t for t in texts)
        cross = next(c for c in chunks if "跨页正文" in c.text)
        assert cross.pages == [1, 2]  # 跨页块的页归属
        assert all(c.token_count and c.token_count > 0 for c in chunks)

    def test_oversized_section_split_with_heading_repeat(self):
        doc = self._doc({1: "# 大节\n" + "长正文行。\n" * 60})
        chunks = ByHeadingChunker(CharTokenizer(), max_tokens=100).chunk(doc)
        assert len(chunks) > 1
        # 续块也要带节标题当上下文锚
        assert all(c.text.startswith("# 大节") for c in chunks)

    def test_tiny_sections_merged(self):
        doc = self._doc({1: "# 节一\n正文一\n两字\n三字\n"})
        chunks = ByHeadingChunker(CharTokenizer(), max_tokens=500, min_tokens=32).chunk(doc)
        assert len(chunks) == 1  # 过短内容并进标题块

    def test_document_without_headings_single_chunk(self):
        doc = self._doc({1: "没有标题的普通正文。"})
        chunks = ByHeadingChunker(CharTokenizer(), max_tokens=500).chunk(doc)
        assert len(chunks) == 1 and "普通正文" in chunks[0].text


# --------------------------------------------------------------------------------------
# strong.yaml 组装
# --------------------------------------------------------------------------------------


class TestStrongConfig:
    def test_strong_preset_builds_offline(self, tmp_path, monkeypatch):
        """strong 预设必须能完整组装（tokenizer 与 rerank 的 key 打桩，不打网络）。"""
        from ragdoctor.core.config import load_pipeline
        from ragdoctor.pipeline import Pipeline, build_pipeline
        from ragdoctor.parsers.mineru import MinerUParser
        from ragdoctor.chunkers.by_heading import ByHeadingChunker
        from ragdoctor.retrievers.hybrid_rrf import HybridRRFRetriever
        from ragdoctor.rerankers.api_rerank import ApiReranker

        monkeypatch.setattr("ragdoctor.pipeline.load_tokenizer", lambda model: CharTokenizer())
        pipe = build_pipeline(load_pipeline("strong"))
        assert isinstance(pipe, Pipeline)
        assert isinstance(pipe.parser, MinerUParser)
        assert isinstance(pipe.chunker, ByHeadingChunker)
        assert isinstance(pipe.retriever, HybridRRFRetriever)
        assert isinstance(pipe.reranker, ApiReranker)
        assert pipe.reranker.top_n == 5

    def test_baseline_still_has_no_reranker(self, monkeypatch):
        from ragdoctor.core.config import load_pipeline
        from ragdoctor.pipeline import build_pipeline

        monkeypatch.setattr("ragdoctor.pipeline.load_tokenizer", lambda model: CharTokenizer())
        assert build_pipeline(load_pipeline("baseline")).reranker is None


# --------------------------------------------------------------------------------------
# P2 形态端到端：混合检索 + rerank 进 Pipeline 契约
# --------------------------------------------------------------------------------------


EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def h_offline_config(name: str):
    from ragdoctor.core.config import ComponentConfig, PipelineConfig

    return PipelineConfig(
        name=name,
        parser=ComponentConfig(name="pymupdf"),
        chunker=ComponentConfig(name="by_heading"),
        embedder=ComponentConfig(
            name="api_embed",
            params={"provider": "p", "base_url": "https://x/v1", "model": "m", "api_key_env": "K"},
        ),
        retriever=ComponentConfig(name="hybrid_rrf"),
        generator=ComponentConfig(
            name="deepseek",
            params={"provider": "p", "base_url": "https://x/v1", "model": "m", "api_key_env": "K"},
        ),
    )


def h_offline_embedder(tmp_path):
    from ragdoctor.embedders.api_embed import ApiEmbedder

    return ApiEmbedder(
        provider="p", base_url="https://fake.test/v1", model="m",
        api_key_env="RAGD_E2E_KEY", cache_dir=str(tmp_path / "cache"),
        transport=httpx.MockTransport(_embedding_handler()),
    )


def _embedding_handler():
    from tests.helpers import make_embedding_handler

    return make_embedding_handler()


def h_offline_generator(tmp_path):
    from ragdoctor.generators.deepseek import DeepSeekGenerator
    from tests.helpers import chat_response

    return DeepSeekGenerator(
        base_url="https://fake.test/v1", model="m", api_key_env="RAGD_E2E_KEY",
        provider="p", cache_dir=str(tmp_path / "cache"),
        transport=httpx.MockTransport(lambda req: chat_response("假答案（《x.pdf》第 1 页）")),
    )


class TestP2PipelineContract:
    def test_rerank_stage_recorded_and_ranks_renumbered(self, tmp_path, monkeypatch):
        """rerank 之后的 RunRecord：usage/latency 多出 rerank 阶段，hits 按
        服务端顺序重排 rank=1..N 并截断到 top_n，meta 记录实际送生成的顺序。"""
        import asyncio as _asyncio

        from ragdoctor.parsers.pymupdf import PyMuPDFParser
        from ragdoctor.pipeline import Pipeline

        monkeypatch.setenv("RAGD_E2E_KEY", "sk-test")

        calls: list = []

        def rerank_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            calls.append(body)
            return httpx.Response(200, json={
                "results": [
                    {"index": 2, "relevance_score": 0.99},
                    {"index": 0, "relevance_score": 0.5},
                ],
                "usage": {"total_tokens": 180},
            })

        pipe = Pipeline(
            config=h_offline_config("p2"),
            parser=PyMuPDFParser(),
            chunker=ByHeadingChunker(CharTokenizer(), max_tokens=512),
            embedder=h_offline_embedder(tmp_path),
            retriever=HybridRRFRetriever(top_k=4, fetch_multiplier=2, splitter=_stub_splitter),
            generator=h_offline_generator(tmp_path),
            reranker=ApiReranker(
                base_url="https://fake.test/v1", model="rr", api_key_env="RAGD_E2E_KEY",
                top_n=2, cache_dir=str(tmp_path / "cache"),
                transport=httpx.MockTransport(rerank_handler),
            ),
        )

        async def run():
            await pipe.index(EXAMPLES_DIR)
            return await pipe.ask("2024 年公司研发费用同比增长多少？", qid="q001", qa_type="text")

        record = _asyncio.run(run())
        assert "rerank" in record.usage and record.usage["rerank"].requests == 1
        assert set(record.latency_ms) >= {"embed_query", "retrieve", "rerank", "generate", "total"}
        # 截断到 top_n=2 且 rank 连续（page_run_of 的 strict 断言依赖这条）
        assert len(record.retrieval.hits) == 2
        assert [h.rank for h in record.retrieval.hits] == [1, 2]
        # 服务端把检索第 3 名排到最前
        assert record.retrieval.hits[0].score == 0.99
        assert record.meta["generator_context_chunk_ids"] == [
            h.chunk.chunk_id for h in record.retrieval.hits
        ]
        # rerank 收到的是检索侧完整候选（top_k=4 池深的融合结果）
        assert len(calls[0]["documents"]) == 4
