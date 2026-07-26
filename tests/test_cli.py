"""CLI 入口冒烟测试：锁住可导入性、version 命令与子命令模式。"""

from typer.testing import CliRunner

from ragdoctor import __version__
from ragdoctor.cli import app

runner = CliRunner()


def test_version_command():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_no_args_shows_help():
    """no_args_is_help：裸调用列出可用命令而非报错退出。"""
    result = runner.invoke(app, [])
    assert "Usage" in result.output
    assert "version" in result.output
