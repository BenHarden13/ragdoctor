"""typer CLI 入口：ask / genqa / run / report / recost / agree / doctor / demo。

重量级依赖一律函数内 import：`ragdoctor version` / `--help` 不该为 faiss/numpy 买单。
"""

import asyncio
from pathlib import Path
from typing import Annotated

import typer

from ragdoctor import __version__

app = typer.Typer(
    help="RAGDoctor：面向中文复杂文档的 RAG 评测基准与管线选型系统",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """typer 在只有单个命令时会把它提升为根命令；空 callback 固定为子命令模式。"""


# CLI 侧统一把库层异常翻译成「友好错误 + exit 1」：字典取键、错误映射这些接线
# 打错字时，库层测试全绿也拦不住用户崩在裸 traceback 上
import yaml  # noqa: E402 —— 只为把 YAMLError 纳入统一错误映射（纯 Python，极轻）

_ERROR_TYPES = (
    FileNotFoundError,
    NotImplementedError,
    ValueError,
    RuntimeError,  # tokenizer 下载失败、索引未构建等已带用户指引的错误
    yaml.YAMLError,  # 用户自定义管线/genqa YAML 语法错误（非 ValueError 子类）
)


def _fail(exc: Exception) -> None:
    typer.secho(f"错误：{exc}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1) from exc


@app.command()
def version() -> None:
    """打印版本号。"""
    typer.echo(f"ragdoctor {__version__}")


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="要问的问题")],
    docs: Annotated[Path, typer.Option(help="PDF 文档目录")] = Path("examples"),
    pipeline: Annotated[str, typer.Option(help="内置管线名（如 baseline）或 YAML 路径")] = "baseline",
) -> None:
    """用指定管线在一批 PDF 上回答一个问题（M1：P1 端到端）。

    重量级依赖（faiss/numpy/pymupdf）在函数内 import：保证 `ragdoctor version`
    这类轻命令不用为它们买单。
    """
    from ragdoctor.core.api import ApiError
    from ragdoctor.core.config import load_pipeline
    from ragdoctor.core.env import load_env_file
    from ragdoctor.pipeline import build_pipeline

    if not question.strip():
        # 必须在建索引前拦下：否则先付一轮 embedding 的钱才发现问题是空的
        typer.secho("错误：问题为空，请提供要查询的问题", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    try:
        load_env_file()  # .env 只补充缺失的环境变量，不覆盖已导出的
        pipe = build_pipeline(load_pipeline(pipeline))

        async def _run():
            try:
                index = await pipe.index(docs)
                embed = index.usage.get("embed_docs")
                emb_tok = embed.prompt_tokens if embed is not None else 0
                typer.echo(
                    f"已索引 {len(index.docs)} 份文档 / {index.total_pages} 页 → "
                    f"{index.total_chunks} 个块（embed {emb_tok} token，"
                    f"{index.latency_ms['total']:.0f}ms，缓存命中不计费）"
                )
                for skipped in index.skipped_docs:
                    typer.secho(f"  跳过：{skipped}", fg=typer.colors.YELLOW, err=True)
                return await pipe.ask(question)
            finally:
                close_fn = getattr(pipe, "aclose", None)
                if callable(close_fn):
                    await close_fn()

        record = asyncio.run(_run())
    except (ApiError, *_ERROR_TYPES) as e:
        _fail(e)

    typer.echo("\n【答案】")
    typer.echo(record.answer)
    pages = record.retrieval.page_hits()[:5]
    typer.echo("\n【检索出处页 Top5】")
    typer.echo("  " + "；".join(f"《{ev.doc}》第 {ev.page} 页" for ev in pages))
    gen = record.usage["generate"]
    eq = record.usage.get("embed_query")
    eq_tok = eq.prompt_tokens if eq is not None else 0
    typer.echo(
        f"\n【消耗】查询 embed {eq_tok} token | "
        f"生成 {gen.prompt_tokens}+{gen.completion_tokens} token"
    )
    typer.echo(
        f"【延迟】检索 {record.latency_ms['retrieve']:.0f}ms | "
        f"生成 {record.latency_ms['generate']:.0f}ms"
    )


@app.command()
def genqa(
    docs: Annotated[Path, typer.Option(help="PDF 文档目录")] = Path("examples"),
    out: Annotated[Path, typer.Option(help="输出 qa.jsonl（已存在且 --resume 时合并续写）")] = Path("qa.jsonl"),
    k: Annotated[int | None, typer.Option(help="每页出题数，缺省用配置文件的值")] = None,
    concurrency: Annotated[int | None, typer.Option(help="窗口并发数")] = None,
    no_critic: Annotated[bool, typer.Option("--no-critic", help="关掉 critic 质控层")] = False,
    no_roundtrip: Annotated[bool, typer.Option("--no-roundtrip", help="关掉 round-trip 验证层")] = False,
    unanswerable_ratio: Annotated[float, typer.Option(help="不可回答题比例（v1 默认 0，M4 再开）")] = 0.0,
    resume: Annotated[bool, typer.Option("--resume/--no-resume", help="读入已有 qa.jsonl，qid 冻结只补新页")] = True,
    config: Annotated[Path | None, typer.Option(help="genqa 角色配置 YAML，缺省用包内 configs/genqa.yaml")] = None,
    report_out: Annotated[Path | None, typer.Option(help="漏斗表 GenQAReport 的落盘路径")] = None,
) -> None:
    """从 PDF 自动合成带出处页码的 QA 测试集（评测的起点：没有测试集就先造一个）。"""
    import json as _json

    from ragdoctor.core.config import load_prices
    from ragdoctor.core.env import load_env_file
    from ragdoctor.core.schema import load_qa
    from ragdoctor.eval.cost import stage_cost_rmb
    from ragdoctor.genqa import GenQAOptions, build_genqa_clients, load_genqa_config, synthesize, write_qa_jsonl
    from ragdoctor.parsers.pymupdf import PyMuPDFParser

    try:
        load_env_file()
        settings = load_genqa_config(config)
        pdf_paths = sorted(docs.glob("*.pdf"))
        if not pdf_paths:
            raise FileNotFoundError(f"目录 {docs} 下没有 PDF 文件（v1 只支持 PDF）")
        parsed = [PyMuPDFParser().parse(p) for p in pdf_paths]
        for doc, path in zip(parsed, pdf_paths, strict=True):
            typer.echo(f"已解析 {doc.doc_id}：{doc.num_pages} 页")

        old = load_qa(out) if resume and out.is_file() else []
        generator, critic, verifier, equiv = build_genqa_clients(settings)
        options = GenQAOptions(
            k=k if k is not None else settings.k,
            concurrency=concurrency if concurrency is not None else settings.concurrency,
            use_critic=not no_critic,
            use_roundtrip=not no_roundtrip,
            unanswerable_ratio=unanswerable_ratio,
        )

        async def _run():
            return await synthesize(
                parsed,
                generator=generator,
                critic=critic if options.use_critic else None,
                verifier=verifier if options.use_roundtrip else None,
                equiv=equiv if options.use_roundtrip else None,
                options=options,
                existing_qids=[q.qid for q in old],
                existing_questions=[q.question for q in old],
            )

        queries, genqa_report = asyncio.run(_run())
        write_qa_jsonl(out, [*old, *queries])
        if report_out is not None:
            report_out.write_text(
                _json.dumps(genqa_report.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    except _ERROR_TYPES as e:  # ApiError 会被 synthesize 的窗口级失败隔离吞掉，不会到这里
        _fail(e)
        return

    prices = load_prices()
    overhead = 0.0
    for usage in genqa_report.usage.values():
        price = prices.lookup(usage.model, usage.provider)
        if price is not None:
            overhead += stage_cost_rmb(usage, price)
    typer.echo(
        f"\n新增 {len(queries)} 题（原有 {len(old)} 题）→ {out}"
        f"｜窗口 {genqa_report.windows_planned} 个，候选 {genqa_report.candidates_generated} 条"
    )
    top_rejects = sorted(genqa_report.rejects.items(), key=lambda kv: -kv[1])[:5]
    if top_rejects:
        typer.echo("漏斗主要拒绝原因: " + "，".join(f"{k}×{v}" for k, v in top_rejects))
    if genqa_report.window_errors:
        typer.secho(
            f"警告：{len(genqa_report.window_errors)} 个窗口失败（已隔离，详见 report）",
            fg=typer.colors.YELLOW,
            err=True,
        )
    typer.echo(f"评测开销（eval_overhead，不进管线成本）：约 ¥{overhead:.4f}")
    typer.echo("下一步：人工筛改 qa.jsonl 后 → ragdoctor run --qa " + str(out))


@app.command()
def run(
    docs: Annotated[Path, typer.Option(help="PDF 文档目录")] = Path("examples"),
    qa: Annotated[Path, typer.Option(help="qa.jsonl 路径")] = Path("qa.jsonl"),
    pipelines: Annotated[str, typer.Option(help="逗号分隔的管线名或 YAML 路径")] = "baseline",
    out: Annotated[Path, typer.Option(help="结果目录")] = Path("runs/exp1"),
    no_judge: Annotated[bool, typer.Option("--no-judge", help="只跑检索指标与成本，不评答案")] = False,
    no_faithfulness: Annotated[bool, typer.Option("--no-faithfulness", help="不评忠实度")] = False,
    limit: Annotated[int | None, typer.Option(help="只跑前 N 题（调试）")] = None,
    concurrency: Annotated[int | None, typer.Option(help="问题并发数（进 manifest，延迟只在相同并发度下可比）")] = None,
    force: Annotated[bool, typer.Option("--force", help="丢弃已有结果目录重跑")] = False,
    judge_config: Annotated[Path | None, typer.Option(help="judge 配置 YAML")] = None,
) -> None:
    """跑评测：同一批文档 + 同一套问题，过指定管线，落盘全套结果（SPEC §1.1）。"""
    from ragdoctor.core.api import ApiError
    from ragdoctor.core.config import load_pipeline
    from ragdoctor.core.env import load_env_file
    from ragdoctor.core.schema import load_qa
    from ragdoctor.eval.judge import CorrectnessJudge, FaithfulnessJudge
    from ragdoctor.eval.runner import run_suite
    from ragdoctor.pipeline import build_pipeline

    try:
        load_env_file()
        queries = load_qa(qa)
        if limit is not None:
            queries = queries[:limit]
        pipes = [
            build_pipeline(load_pipeline(name.strip()))
            for name in pipelines.split(",")
            if name.strip()
        ]
        judge: CorrectnessJudge | None = None
        faithfulness: FaithfulnessJudge | None = None
        if not no_judge:
            from ragdoctor.eval.judge import load_judge_config

            settings = load_judge_config(judge_config)
            # J12 机器校验：同名硬拦截，同家族给出相关误差告警
            def _family(m: str) -> str:
                low = m.lower()
                for fam in ("deepseek", "qwen", "glm", "kimi", "moonshot", "claude", "gpt", "gemini"):
                    if fam in low:
                        return fam
                return ""

            judge_fam = _family(settings.model)
            for pipe in pipes:
                generator_model = str(pipe.config.generator.params.get("model", ""))
                if settings.model == generator_model:
                    raise ValueError(
                        f"judge 模型 {settings.model} 与管线 '{pipe.config.name}' 的生成模型相同："
                        "judge 必须与回答模型跨家族（J12），请改 configs/judge.yaml"
                    )
                gen_fam = _family(generator_model)
                if judge_fam and gen_fam and judge_fam == gen_fam:
                    typer.secho(
                        f"注意（J12）：管线 '{pipe.config.name}' 生成模型 ({generator_model}) 与 judge ({settings.model}) "
                        f"同属 {judge_fam} 家族，可能引入同族读表相关误差",
                        fg=typer.colors.YELLOW,
                        err=True,
                    )
            judge = CorrectnessJudge.from_settings(settings)
            if not no_faithfulness:
                faithfulness = FaithfulnessJudge.from_settings(settings)
        summary = asyncio.run(
            run_suite(
                pipes,
                queries,
                docs,
                out,
                qa_path=qa,
                judge=judge,
                faithfulness=faithfulness,
                concurrency=concurrency if concurrency is not None else 8,
                force=force,
            )
        )
    except (ApiError, *_ERROR_TYPES) as e:
        _fail(e)
        return

    typer.echo(f"\n完成：{summary.n_queries} 题 × {len(summary.pipelines)} 条管线 → {out}")
    for name in summary.pipelines:
        done = summary.n_done.get(name, 0)
        errors = summary.n_errors.get(name, 0)
        line = f"  {name}: 成功 {done}/{summary.n_queries}"
        if errors:
            line += f"，失败 {errors}（已隔离，详见 runs.jsonl 的 error 字段）"
        typer.echo(line)
    if summary.judged:
        typer.echo("  judge: 已评" + ("（含忠实度）" if summary.faithfulness else ""))
    for warning in summary.warnings[:5]:
        typer.secho(f"  ⚠ {warning}", fg=typer.colors.YELLOW, err=True)
    typer.echo(f"\n看报告：uv run ragdoctor report {out}")


@app.command()
def report(
    run_dir: Annotated[Path, typer.Argument(help="run 的结果目录")],
    html: Annotated[Path | None, typer.Option(help="同时导出单文件 HTML 报告到该路径")] = None,
    md: Annotated[Path | None, typer.Option("--md", help="同时导出 GitHub Flavored Markdown 摘要表到该路径")] = None,
    main_metric: Annotated[str | None, typer.Option("--main-metric", help="切换主指标展示（如 ndcg@10 / correctness / citation_f1）")] = None,
) -> None:
    """出终端体检报告：分域对比表 + 失败归因 + 结论句 + 溯源信息；支持同时导出 HTML 与 Markdown。"""
    from ragdoctor.report.terminal import render_markdown, render_report

    try:
        render_report(run_dir, main_metric=main_metric)
        if html is not None:
            from ragdoctor.report.html import render_html

            content = render_html(run_dir, main_metric=main_metric)
            html.parent.mkdir(parents=True, exist_ok=True)
            html.write_text(content, encoding="utf-8")
            typer.echo(f"\nHTML 报告已写入 {html}（单文件零外部依赖，双击即可在浏览器打开）")
        if md is not None:
            md_content = render_markdown(run_dir, main_metric=main_metric)
            md.parent.mkdir(parents=True, exist_ok=True)
            md.write_text(md_content, encoding="utf-8")
            typer.echo(f"Markdown 报告已写入 {md}（可直接粘贴至 GitHub PR / CI Summary）")
    except (*_ERROR_TYPES,) as e:
        _fail(e)


@app.command()
def rejudge(
    run_dir: Annotated[Path, typer.Argument(help="已有 run 的结果目录（不重跑管线与索引）")],
    judge_config: Annotated[Path | None, typer.Option(help="新 judge 配置 YAML（缺省读 configs/judge.yaml）")] = None,
    qa: Annotated[Path | None, typer.Option(help="覆盖题库路径（缺省读 manifest 中的 qa_path）")] = None,
    no_faithfulness: Annotated[bool, typer.Option("--no-faithfulness", help="只重评正确性，不评忠实度")] = False,
    html: Annotated[Path | None, typer.Option(help="重评后顺带刷新单文件 HTML 报告")] = None,
) -> None:
    """不重跑任何管线，用新 Judge 对已有 runs.jsonl 重新评分并刷新聚合报告。"""
    from ragdoctor.core.api import ApiError
    from ragdoctor.core.env import load_env_file
    from ragdoctor.eval.judge import CorrectnessJudge, FaithfulnessJudge, load_judge_config
    from ragdoctor.eval.runner import load_manifest, rejudge_suite
    from ragdoctor.report.terminal import render_report

    try:
        load_env_file()
        manifest = load_manifest(run_dir)
        settings = load_judge_config(judge_config)
        for pname, pcfg in (manifest.get("pipeline_configs") or {}).items():
            gen_model = str(pcfg.get("generator") or "")
            if gen_model and settings.model == gen_model:
                raise ValueError(
                    f"judge 模型 {settings.model} 与管线 '{pname}' 的生成模型相同（违反 J12 跨家族铁律）"
                )
        judge = CorrectnessJudge.from_settings(settings)
        faith = None if no_faithfulness else FaithfulnessJudge.from_settings(settings)
        asyncio.run(rejudge_suite(run_dir, judge=judge, faithfulness=faith, qa_path=qa))
        render_report(run_dir)
        if html is not None:
            from ragdoctor.report.html import render_html

            html.parent.mkdir(parents=True, exist_ok=True)
            html.write_text(render_html(run_dir), encoding="utf-8")
            typer.echo(f"\nHTML 报告已刷新：{html}")
    except (ApiError, *_ERROR_TYPES) as e:
        _fail(e)


@app.command()
def compare(
    run_a: Annotated[Path, typer.Argument(help="基线实验目录 A（如改动前 runs/exp_v1）")],
    run_b: Annotated[Path, typer.Argument(help="候选实验目录 B（如改动后 runs/exp_v2）")],
    pipeline_a: Annotated[str | None, typer.Option("--pipeline-a", help="实验 A 中的管线名（缺省取首条）")] = None,
    pipeline_b: Annotated[str | None, typer.Option("--pipeline-b", help="实验 B 中的管线名（缺省同名或取首条）")] = None,
    metric: Annotated[str, typer.Option("--metric", help="对比指标：ndcg@10 / recall@5 / correctness / citation_f1")] = "ndcg@10",
) -> None:
    """跨实验目录配对回归对比：检验改切块/改模型/改 Prompt 前后的指标与成本变化是否统计显著。"""
    from ragdoctor.eval.runner import compare_runs
    from ragdoctor.report.terminal import render_compare_report

    try:
        diff = compare_runs(
            run_a, run_b, pipeline_a=pipeline_a, pipeline_b=pipeline_b, metric=metric
        )
        render_compare_report(diff)
    except (*_ERROR_TYPES,) as e:
        _fail(e)


@app.command()
def recost(
    run_dir: Annotated[Path, typer.Argument(help="run 的结果目录")],
    prices: Annotated[Path | None, typer.Option(help="新价格表 YAML（缺省用归档快照）")] = None,
    basis: Annotated[str, typer.Option(help="list=标准成本 / billed=本次账单 / if_paid=免费模型影子成本")] = "list",
) -> None:
    """离线重算成本：不联网、不花钱，用价格快照复算每个数字。"""
    from ragdoctor.core.config import PriceTable, load_prices
    from ragdoctor.eval.cost import recost as recost_run

    try:
        if basis not in ("list", "billed", "if_paid"):
            raise ValueError(f"未知 basis '{basis}'，可选: list / billed / if_paid")
        import yaml

        table = (
            PriceTable.model_validate(yaml.safe_load(prices.read_text(encoding="utf-8")))
            if prices is not None
            else load_prices()
        )
        result = recost_run(run_dir, table, basis=basis)
    except _ERROR_TYPES as e:
        _fail(e)
        return

    typer.echo(f"成本重算（basis={basis}）· {run_dir}")
    for name, summary in sorted(result.items()):
        missing = f"，缺价格: {summary.missing_prices}" if summary.missing_prices else ""
        typer.echo(
            f"  {name}: 共 ¥{summary.total_rmb:.4f}（均 ¥{summary.mean_rmb:.6f}/题，"
            f"账单口径 ¥{summary.billed_total_rmb:.4f}{missing}）"
        )


@app.command()
def agree(
    run_dir: Annotated[Path, typer.Argument(help="run 的结果目录")],
    sample: Annotated[int, typer.Option(help="导出模式：分层抽样条数（默认 30）")] = 30,
    out: Annotated[Path | None, typer.Option(help="导出待标注表到该路径")] = None,
    annotations: Annotated[Path | None, typer.Option(help="回填模式：读标注表出一致率报告")] = None,
    pipeline: Annotated[str | None, typer.Option(help="用哪条管线的判定（缺省取第一条）")] = None,
) -> None:
    """judge 与人工的一致率（SPEC §3.4）：--out 导出分层样本；--annotations 回填出报告。"""
    import json as _json

    from ragdoctor.core.schema import load_qa
    from ragdoctor.eval.agreement import (
        annotation_rows,
        correctness_agreement,
        stratified_sample,
    )
    from ragdoctor.eval.cost import load_records
    from ragdoctor.eval.judge import JudgeVerdict
    from ragdoctor.eval.runner import load_manifest

    if (out is None) == (annotations is None):
        typer.secho(
            "错误：--out（导出待标注样本）与 --annotations（回填出报告）必须二选一",
            fg=typer.colors.RED, err=True,
        )
        raise typer.Exit(code=1)

    try:
        manifest = load_manifest(run_dir)
        judge_path = run_dir / "judge.jsonl"
        if not judge_path.is_file():
            raise FileNotFoundError(f"{judge_path} 不存在：本轮没有 judge 结果，先跑 run（不带 --no-judge）")
        verdicts = [
            JudgeVerdict.model_validate(_json.loads(line))
            for line in judge_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        names = sorted({v.pipeline for v in verdicts})
        chosen = pipeline or names[0]
        if chosen not in names:
            raise ValueError(f"run 里没有管线 '{chosen}' 的判定，可选: {names}")
        verdicts = [v for v in verdicts if v.pipeline == chosen]
        qa_path = manifest.get("qa_path")
        if not qa_path or not Path(qa_path).is_file():
            raise FileNotFoundError(
                f"manifest 里的 qa_path（{qa_path}）不可读——标注表需要 question/reference_answer"
            )
        queries = {q.qid: q for q in load_qa(qa_path)}
        records = [r for r in load_records(run_dir / "runs.jsonl") if r.pipeline == chosen]
    except _ERROR_TYPES as e:
        _fail(e)
        return

    if out is not None:
        qids = stratified_sample(verdicts, queries, n=sample)
        rows = annotation_rows(records, queries, qids)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(_json.dumps(row, ensure_ascii=False) + "\n")
        typer.echo(f"已导出 {len(rows)} 条待标注样本 → {out}（管线 {chosen}）")
        typer.echo(
            "标注须知：表里只有 question / reference_answer / answer 与空的 human_label 列——"
            "judge 的判定与理由被刻意屏蔽（锚定效应）；human_label 填 "
            "CORRECT / PARTIAL / INCORRECT / ABSTAIN。"
        )
        if len(rows) < sample:
            typer.secho(
                f"注意：样本池不足，只抽到 {len(rows)}/{sample} 条（不重复抽、不放宽标签约束）",
                fg=typer.colors.YELLOW, err=True,
            )
        return

    # ---- 回填模式：出一致率报告（四件套缺一不可） ----
    try:
        rows = [
            _json.loads(line)
            for line in annotations.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        verdict_by_qid = {v.qid: v for v in verdicts}
        human: list[str] = []
        judge: list[str] = []
        skipped = 0
        for row in rows:
            label = str(row.get("human_label", "")).strip().upper()
            if not label:
                skipped += 1
                continue
            verdict = verdict_by_qid.get(row.get("qid"))
            if verdict is None or verdict.label == "UNPARSABLE":
                skipped += 1
                continue
            human.append(label)
            judge.append(verdict.label)
        if len(human) < 2:
            raise ValueError(f"有效标注不足 2 条（跳过 {skipped} 条），无法计算一致率")
    except _ERROR_TYPES as e:
        _fail(e)
        return

    report = correctness_agreement(human, judge)
    typer.echo(f"\njudge-人工一致率（管线 {chosen}，n={report.n}，跳过 {skipped} 条未标注/无法配对）")
    header = "人工\\judge".ljust(14) + "".join(name[:8].rjust(10) for name in report.levels)
    typer.echo(header)
    for name, row in zip(report.levels, report.confusion, strict=True):
        typer.echo(name[:13].ljust(14) + "".join(str(c).rjust(10) for c in row))
    typer.echo(
        f"\naccuracy = {report.accuracy:.4f}"
        + (f"｜相邻一致率 = {report.adjacent_accuracy:.4f}" if report.adjacent_accuracy is not None else "")
    )
    for weight, value in report.kappa.items():
        typer.echo(f"{weight} κ = {value:.4f}" if value == value else f"{weight} κ = NaN（退化）")
    if report.kappa_ci is not None:
        typer.echo(
            f"κ 的 bootstrap 95% CI = [{report.kappa_ci[0]:.4f}, {report.kappa_ci[1]:.4f}]"
            f"（{report.kappa_ci_weight}，B=10000，seed=0，丢弃退化重抽 {report.kappa_ci_degenerate_frac:.1%}）"
        )
    recalls = "，".join(
        f"{k}={v:.2f}" if v is not None else f"{k}=n/a" for k, v in report.class_recall.items()
    )
    typer.echo(f"按人工类别的召回: {recalls}")
    typer.echo(
        "\n注意：n=30 的 CI 宽度普遍超过 ±0.2，这个数字只用于说明 judge 达到可用水平，"
        "不足以支撑 judge 模型间比较或分域结论；分层样本上的 κ 不是总体 κ 的无偏估计。"
    )


@app.command()
def doctor(
    ping: Annotated[bool, typer.Option("--ping", help="向已配置密钥的网关发起 /models 连通与鉴权实测")] = False,
) -> None:
    """环境、依赖、本地资产与 API Key 就绪自检（参考 AutoRAG / Flutter doctor）。"""
    from ragdoctor.demo import run_doctor

    try:
        run_doctor(ping=ping)
    except (*_ERROR_TYPES,) as e:
        _fail(e)


@app.command()
def demo(
    out: Annotated[Path, typer.Option(help="演示评测归档目录")] = Path("runs/demo"),
    html: Annotated[Path, typer.Option(help="交互式单文件 HTML 体检报告输出路径")] = Path("runs/demo_report.html"),
    live: Annotated[bool, typer.Option("--live", help="使用 .env 中的真实云端 API 跑 baseline,strong,visual,smart")] = False,
    pipelines: Annotated[str, typer.Option(help="--live 模式下的管线列表")] = "baseline,strong,visual,smart",
    open_browser: Annotated[bool, typer.Option("--open", help="生成后自动用系统浏览器打开 HTML 报告")] = False,
) -> None:
    """一键跑通 P1/P2/P3/P4 四域评测演示（默认零 API Key 离线即跑，生成完整终端与交互式 HTML 报告）。"""
    import webbrowser

    from ragdoctor.core.api import ApiError
    from ragdoctor.demo import _ensure_cdocrag_mini, run_offline_showcase
    from ragdoctor.report.html import render_html
    from ragdoctor.report.terminal import render_report

    try:
        if live:
            ds_dir = _ensure_cdocrag_mini()
            run(
                docs=ds_dir,
                qa=ds_dir / "qa.jsonl",
                pipelines=pipelines,
                out=out,
                force=True,
            )
        else:
            typer.echo("正在 CDocRAG-mini（8 份复杂中文 PDF · 40 道四域题）上运行 P1/P2/P3/P4 四管线离线真实解析与检索评测...")
            asyncio.run(run_offline_showcase(out_dir=out))
        render_report(out)
        content = render_html(out)
        html.parent.mkdir(parents=True, exist_ok=True)
        html.write_text(content, encoding="utf-8")
        typer.secho(f"\n✔ 交互式单文件体检报告已生成：{html}", fg=typer.colors.GREEN)
        if open_browser:
            webbrowser.open(html.resolve().as_uri())
    except (ApiError, *_ERROR_TYPES) as e:
        _fail(e)


@app.command()
def studio(
    host: Annotated[str, typer.Option(help="监听地址")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="监听端口（0 为自动分配空闲端口）")] = 7860,
    open_browser: Annotated[bool, typer.Option("--open/--no-open", help="启动后自动在系统浏览器打开工作台")] = True,
) -> None:
    """启动本地交互式 Web Studio 产品工作台与生产级 /api/v1/ask 微服务。"""
    from ragdoctor.studio import run_studio

    try:
        run_studio(host=host, port=port, open_browser=open_browser)
    except (*_ERROR_TYPES,) as e:
        _fail(e)


@app.command()
def tco(
    run_dir: Annotated[Path | None, typer.Argument(help="可选实验目录（如 runs/demo，缺省使用内置四域基准参考值）")] = None,
    corpus_pages: Annotated[int, typer.Option("--pages", help="企业存量 PDF 总页数")] = 10_000,
    monthly_new_pages: Annotated[int, typer.Option("--monthly-pages", help="每月新增入库页数")] = 2_000,
    daily_queries: Annotated[int, typer.Option("--daily-queries", help="日均业务提问次数")] = 500,
    quality_floor: Annotated[float, typer.Option("--quality-floor", help="最低可接受加权正确率（0~1）")] = 0.80,
    export_yaml: Annotated[Path | None, typer.Option("--export-yaml", help="将推荐最优管线的生产配置导出到指定 YAML 路径")] = None,
) -> None:
    """企业生产投产 TCO 预算测算与最优落地管线处方生成（支持一键导出生产 YAML）。"""
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    from ragdoctor.core.config import load_pipeline
    from ragdoctor.eval.tco import recommend_deployment

    try:
        rec = recommend_deployment(
            run_dir,
            corpus_pages=corpus_pages,
            monthly_new_pages=monthly_new_pages,
            daily_queries=daily_queries,
            quality_floor=quality_floor,
        )
        console = Console()
        table = Table(
            title=f"RAGDoctor 企业生产投产 TCO 预算对比（存量 {corpus_pages:,} 页 · 月增 {monthly_new_pages:,} 页 · 日均 {daily_queries:,} 问）",
            box=box.SIMPLE_HEAVY,
            pad_edge=False,
        )
        table.add_column("管线", no_wrap=True)
        table.add_column("加权预期正确率", justify="right", no_wrap=True)
        table.add_column("质量达标", justify="center", no_wrap=True)
        table.add_column("首月建库(¥)", justify="right", no_wrap=True)
        table.add_column("月度问答(¥)", justify="right", no_wrap=True)
        table.add_column("首年总TCO(¥)", justify="right", no_wrap=True)

        winner = rec["recommended_pipeline"]
        for name in rec["ranking"]:
            p = rec["pipelines"][name]
            is_win = name == winner
            tag = f"[bold green]★ {name}[/bold green]" if is_win else name
            ok_badge = "[green]✔ 达标[/green]" if p["meets_quality_floor"] else "[yellow]✘ 未达标[/yellow]"
            table.add_row(
                tag,
                f"{p['weighted_accuracy']*100:.1f}%",
                ok_badge,
                f"¥{p['initial_index_rmb']:,.2f}",
                f"¥{p['monthly_query_rmb']:,.2f}",
                f"[bold]¥{p['annual_tco_rmb']:,.2f}[/bold]" if is_win else f"¥{p['annual_tco_rmb']:,.2f}",
            )
        console.print(table)
        console.print(
            Panel(
                f"[bold green]处方结论[/bold green]：{rec['reason']}\n"
                f"[bold]快速接入[/bold]：[cyan]{rec['recommended_command']}[/cyan]\n"
                f"[bold]启动服务[/bold]：[cyan]uv run ragdoctor studio[/cyan]（提供可视化工作台与 POST /api/v1/ask 生产接口）",
                border_style="green",
            )
        )
        if export_yaml is not None:
            cfg = load_pipeline(winner)
            export_yaml.parent.mkdir(parents=True, exist_ok=True)
            export_yaml.write_text(
                yaml.safe_dump(cfg.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            typer.secho(f"✔ 已导出推荐管线 '{winner}' 的生产配置至：{export_yaml}", fg=typer.colors.GREEN)
    except (*_ERROR_TYPES,) as e:
        _fail(e)


@app.command()
def chat(
    docs: Annotated[Path, typer.Option(help="PDF 文档目录（默认用 CDocRAG-mini 四域数据集）")] = Path("datasets/cdocrag-mini"),
    pipeline: Annotated[str, typer.Option(help="初始管线名或 YAML 路径")] = "smart",
    offline: Annotated[bool, typer.Option("--offline", help="零 API Key 离线体验模式（支持 /switch 热切 baseline/strong/visual/smart）")] = False,
) -> None:
    """交互式连续问答台（REPL）：索引一次连续追问，支持 /switch 热切换四条管线横向比对。"""
    from ragdoctor.core.api import ApiError
    from ragdoctor.demo import _ensure_cdocrag_mini, run_interactive_chat

    try:
        if docs == Path("datasets/cdocrag-mini"):
            docs = _ensure_cdocrag_mini()
        asyncio.run(run_interactive_chat(docs_dir=docs, pipeline_name=pipeline, offline=offline))
    except (ApiError, *_ERROR_TYPES) as e:
        _fail(e)


@app.command()
def quickstart() -> None:
    """新手交互式引导向导：免记命令参数，按数字键一步直达 Web 工作台、演示看板、问答台或 TCO 测算。"""
    from rich.console import Console
    from rich.panel import Panel
    from rich.prompt import Prompt

    console = Console()
    console.print(
        Panel(
            "[bold cyan]RAGDoctor · 中文复杂文档 RAG 评测基准与产品级选型工作台[/bold cyan]\n\n"
            "  [bold]1[/bold] · 跑一遍四域四管线对比演示并打开旗舰交互看板（零 API Key · 5 秒完成）\n"
            "  [bold]2[/bold] · 进入终端连续问答台 REPL（索引一次，支持 [cyan]/switch[/cyan] 实时切换 P1~P4）\n"
            "  [bold]3[/bold] · 环境依赖与云端 API 密钥/账户余额实测体检（[cyan]doctor --ping[/cyan]）\n"
            "  [bold]4[/bold] · 查看评测自定义 PDF 目录的四步标准命令模板\n"
            "  [bold]5[/bold] · 启动本地可视化 Web Studio 产品工作台与生产 API 服务（[cyan]studio[/cyan]）",
            title="快速上手向导 (quickstart)",
            border_style="cyan",
        )
    )
    choice = Prompt.ask("请选择操作编号", choices=["1", "2", "3", "4", "5"], default="5")
    if choice == "1":
        demo(open_browser=True)
    elif choice == "2":
        chat(offline=True)
    elif choice == "3":
        doctor(ping=True)
    elif choice == "5":
        studio(open_browser=True)
    else:
        console.print(
            "\n[bold]自定义 PDF 选型四步法：[/bold]\n"
            "  1) 准备密钥：复制 [cyan].env.example[/cyan] 为 [cyan].env[/cyan]，填入 [cyan]SILICONFLOW_API_KEY[/cyan]\n"
            "  2) 合成测试集：[cyan]uv run ragdoctor genqa --docs ./my_pdfs --out my_qa.jsonl[/cyan]\n"
            "  3) 多管线评测：[cyan]uv run ragdoctor run --docs ./my_pdfs --qa my_qa.jsonl --pipelines baseline,strong,visual,smart --out runs/my_exp[/cyan]\n"
            "  4) 导出看板：  [cyan]uv run ragdoctor report runs/my_exp --html runs/my_exp/report.html[/cyan]\n"
        )


if __name__ == "__main__":
    app()
