"""typer CLI 入口。genqa / run / report / ask 各命令随里程碑逐步接入。"""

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
    import yaml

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
            index = await pipe.index(docs)
            embed = index.usage["embed_docs"]
            typer.echo(
                f"已索引 {len(index.docs)} 份文档 / {index.total_pages} 页 → "
                f"{index.total_chunks} 个块（embed {embed.prompt_tokens} token，"
                f"{index.latency_ms['total']:.0f}ms，缓存命中不计费）"
            )
            for skipped in index.skipped_docs:
                typer.secho(f"  跳过：{skipped}", fg=typer.colors.YELLOW, err=True)
            return await pipe.ask(question)

        record = asyncio.run(_run())
    except (
        ApiError,
        FileNotFoundError,
        NotImplementedError,
        ValueError,
        RuntimeError,  # tokenizer 下载失败、索引未构建等已带用户指引的错误
        yaml.YAMLError,  # 用户自定义管线 YAML 语法错误（非 ValueError 子类）
    ) as e:
        typer.secho(f"错误：{e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from e

    typer.echo("\n【答案】")
    typer.echo(record.answer)
    pages = record.retrieval.page_hits()[:5]
    typer.echo("\n【检索出处页 Top5】")
    typer.echo("  " + "；".join(f"《{ev.doc}》第 {ev.page} 页" for ev in pages))
    gen = record.usage["generate"]
    typer.echo(
        f"\n【消耗】查询 embed {record.usage['embed_query'].prompt_tokens} token | "
        f"生成 {gen.prompt_tokens}+{gen.completion_tokens} token"
    )
    typer.echo(
        f"【延迟】检索 {record.latency_ms['retrieve']:.0f}ms | "
        f"生成 {record.latency_ms['generate']:.0f}ms"
    )


if __name__ == "__main__":
    app()
