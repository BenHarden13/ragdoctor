@echo off
chcp 65001 >nul
cd /d "%~dp0"
title RAGDoctor Studio

if not exist ".venv\Scripts\python.exe" (
    where uv >nul 2>nul
    if %errorlevel% neq 0 (
        echo [错误] 未检测到 .venv 虚拟环境且未安装 uv。请先安装 uv: https://docs.astral.sh/uv/
        pause
        exit /b 1
    )
    echo [初始化] 首次运行，正在使用 uv sync 安装依赖...
    uv sync
    if %errorlevel% neq 0 (
        echo [错误] 依赖安装失败，请检查网络连接。
        pause
        exit /b 1
    )
)

echo 正在启动 RAGDoctor Web 工作台 (http://127.0.0.1:7860) ...
echo 关闭本窗口即可停止服务。
".venv\Scripts\python.exe" -m ragdoctor.cli studio
if %errorlevel% neq 0 (
    echo.
    echo [提示] 服务异常退出，请查看上方日志。
    pause
)
