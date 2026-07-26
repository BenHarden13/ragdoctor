"""typer CLI 入口。genqa / run / report / ask 各命令随里程碑逐步接入。"""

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


if __name__ == "__main__":
    app()
