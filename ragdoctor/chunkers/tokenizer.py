"""HuggingFace tokenizer 加载与封装。

切块的 token 计数以 embedding 模型（bge-m3）自己的 tokenizer 为准——
「512 token」对齐的是检索模型的输入口径，而不是某个无关 BPE 的近似值。

tokenizer.json 首次使用时自动下载（默认走 hf-mirror，国内可达），缓存在
磁盘缓存目录的 assets/ 下；离线环境可手动放置同名文件。
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import httpx
from tokenizers import Tokenizer

from ragdoctor.core.cache import DEFAULT_CACHE_DIR

# 依次尝试：环境变量 HF_ENDPOINT > hf-mirror（国内） > 官方
_DEFAULT_ENDPOINTS = ["https://hf-mirror.com", "https://huggingface.co"]


class HFTokenizer:
    """对 tokenizers.Tokenizer 的薄封装，只暴露切块需要的两个操作。"""

    def __init__(self, inner: Tokenizer) -> None:
        self._inner = inner

    def encode_offsets(self, text: str) -> list[tuple[int, int]]:
        """返回每个 token 在原文中的 (start, end) 字符区间，不加特殊 token。"""
        return self._inner.encode(text, add_special_tokens=False).offsets

    def count(self, text: str) -> int:
        return len(self.encode_offsets(text))


def tokenizer_asset_path(model: str, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> Path:
    return Path(cache_dir) / "assets" / model.replace("/", "--") / "tokenizer.json"


def load_tokenizer(
    model: str = "BAAI/bge-m3", cache_dir: str | Path = DEFAULT_CACHE_DIR
) -> HFTokenizer:
    """加载指定模型的 tokenizer，本地没有则自动下载并缓存。"""
    path = tokenizer_asset_path(model, cache_dir)
    if not path.is_file():
        _download_tokenizer(model, path)
    return HFTokenizer(Tokenizer.from_file(str(path)))


def _download_tokenizer(model: str, dest: Path) -> None:
    endpoints = list(_DEFAULT_ENDPOINTS)
    if os.environ.get("HF_ENDPOINT"):
        endpoints.insert(0, os.environ["HF_ENDPOINT"].rstrip("/"))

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
