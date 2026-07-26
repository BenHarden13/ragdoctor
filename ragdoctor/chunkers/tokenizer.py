"""HuggingFace tokenizer 加载与封装。

切块的 token 计数以 embedding 模型（bge-m3）自己的 tokenizer 为准——
「512 token」对齐的是检索模型的输入口径，而不是某个无关 BPE 的近似值。

tokenizer.json 首次使用时自动下载（默认走 hf-mirror，国内可达），缓存在
磁盘缓存目录的 assets/ 下；离线环境可手动放置同名文件。
"""

from __future__ import annotations

import os
import tempfile
import warnings
from pathlib import Path

import httpx
from tokenizers import Tokenizer

from ragdoctor.core.cache import resolve_cache_dir

# 依次尝试：环境变量 HF_ENDPOINT > hf-mirror（国内） > 官方
_DEFAULT_ENDPOINTS = ["https://hf-mirror.com", "https://huggingface.co"]

# 切块 token 口径的默认模型 = P1 的 embedding 模型（唯一默认值来源）
DEFAULT_TOKENIZER = "BAAI/bge-m3"


class HFTokenizer:
    """对 tokenizers.Tokenizer 的薄封装，只暴露切块需要的两个操作。"""

    def __init__(self, inner: Tokenizer) -> None:
        self._inner = inner

    def encode_offsets(self, text: str) -> list[tuple[int, int]]:
        """返回每个 token 在原文中的 (start, end) 字符区间，不加特殊 token。"""
        return self._inner.encode(text, add_special_tokens=False).offsets

    def count(self, text: str) -> int:
        return len(self.encode_offsets(text))


def tokenizer_asset_path(model: str, cache_dir: str | Path | None = None) -> Path:
    root = Path(cache_dir) if cache_dir else Path(resolve_cache_dir())
    return root / "assets" / model.replace("/", "--") / "tokenizer.json"


def _endpoint_from_env() -> str | None:
    """读 HF_ENDPOINT，只接受 https。

    这个变量可以来自当前目录的 .env（见 core.env 的安全边界），而它决定
    tokenizer.json 从哪下载——tokenizer 决定「512 token」的口径，被换掉会
    静默改变切块结果与 API 花费。要求 https 至少排除明文重定向。
    """
    endpoint = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if not endpoint:
        return None
    if not endpoint.startswith("https://"):
        warnings.warn(
            f"HF_ENDPOINT 必须是 https:// 地址（当前 {endpoint}），已忽略并改用默认镜像。",
            stacklevel=3,
        )
        return None
    return endpoint


def load_tokenizer(model: str | None = None, cache_dir: str | Path | None = None) -> HFTokenizer:
    """加载指定模型的 tokenizer，本地没有则自动下载并缓存。

    model=None 用 DEFAULT_TOKENIZER——默认值只此一处，调用方（如 pipeline
    组装 chunker）传 None 即可跟随，不再各自硬编码模型名。
    """
    path = tokenizer_asset_path(model := model or DEFAULT_TOKENIZER, cache_dir)
    if not path.is_file():
        _download_tokenizer(model, path)
    try:
        return HFTokenizer(Tokenizer.from_file(str(path)))
    except Exception as e:
        # tokenizers 抛的是裸 Exception，不转换会绕过 CLI 的错误处理直接 traceback
        raise RuntimeError(
            f"{path} 不是有效的 tokenizer 文件（下载中断或被替换）。"
            f"删除该文件后重新运行会自动下载。原始错误: {e}"
        ) from e


def _download_tokenizer(model: str, dest: Path) -> None:
    endpoints = list(_DEFAULT_ENDPOINTS)
    endpoints_from_env = _endpoint_from_env()
    if endpoints_from_env:
        endpoints.insert(0, endpoints_from_env)

    dest.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for endpoint in endpoints:
        url = f"{endpoint}/{model}/resolve/main/tokenizer.json"
        tmp: str | None = None  # mkstemp 本身失败时 except 里才有的判依据
        try:
            fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".tmp")
            with os.fdopen(fd, "wb") as f, httpx.stream(
                "GET", url, follow_redirects=True, timeout=120
            ) as resp:
                resp.raise_for_status()
                for data in resp.iter_bytes():
                    f.write(data)
            os.replace(tmp, dest)
            return
        except (httpx.HTTPError, OSError) as e:
            errors.append(f"{url}: {e}")
            if tmp is not None:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
    raise RuntimeError(
        f"下载 {model} 的 tokenizer.json 失败（可设 HF_ENDPOINT 换镜像，"
        f"或手动放置到 {dest}）。尝试过：\n" + "\n".join(errors)
    )
