"""内容哈希磁盘缓存（SPEC §4：embedding 与 LLM 响应全部缓存，必做）。

key = sha256(canonical_json(payload))。payload 必须放齐「决定输出的全部
因素」——provider、模型名、输入文本、关键参数——换模型或改参数即自动
失效，不会读到脏结果。

存储布局：``root/<namespace>/<hash 前两位>/<hash>.json``，两级目录防止
单目录文件数爆炸。写入走「临时文件 + os.replace」原子替换；Windows 上
目标文件被并发读者（get/杀毒/索引器）持有句柄时 replace 会被拒绝，此时
放弃本次写入（best-effort）——key 是内容哈希，值确定，丢一次写入无害，
绝不让缓存写失败中断一轮花钱的评测。
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_CACHE_DIR = ".ragdoctor_cache"


class DiskCache:
    """按 namespace 分区的 JSON 磁盘缓存。值必须可 JSON 序列化。"""

    def __init__(self, root: str | Path = DEFAULT_CACHE_DIR) -> None:
        self.root = Path(root)

    @staticmethod
    def make_key(payload: Any) -> str:
        """对 payload 做 canonical JSON（键排序、紧凑分隔符）后取 sha256。"""
        canonical = json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _path(self, namespace: str, key: str) -> Path:
        return self.root / namespace / key[:2] / f"{key}.json"

    def get(self, namespace: str, key: str) -> Any | None:
        """命中返回缓存值，未命中返回 None。损坏的缓存文件视为未命中。"""
        path = self._path(namespace, key)
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except (json.JSONDecodeError, OSError):
            return None

    def set(self, namespace: str, key: str, value: Any) -> None:
        path = self._path(namespace, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(value, f, ensure_ascii=False)
            try:
                os.replace(tmp, path)
            except PermissionError:
                # Windows：目标正被其他句柄读取时 replace 抛 WinError 5。
                # 同 key 值确定，放弃本次写入即可，不向上抛。
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
