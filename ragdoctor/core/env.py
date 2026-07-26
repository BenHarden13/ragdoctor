"""极简 .env 加载（避免为此引入 python-dotenv 依赖）。

约定与 core.config 一致：API key 只存在于环境变量，YAML 配置里只写变量名。
.env 是本地开发的便利入口——CLI 启动时把它并入 os.environ，**绝不覆盖**
已存在的环境变量（显式 export 的值优先级最高）。

安全边界（必读）：.env 按当前工作目录解析，而工作目录可能是别人给的文档
目录（`ragdoctor ask --docs .`）。因此拒绝三类变量名——网络代理、TLS 证书、
解释器与动态库搜索路径：否则一份随文档分发的 .env 就能把 API key 经攻击者
代理送出去（HTTPS_PROXY + SSL_CERT_FILE 可让 TLS 校验对伪造证书通过）。
键名同时限定为全大写形式，这样小写变体（httpx 读代理变量时大小写不敏感）
一并被挡住。用户确实要设代理，就在 shell 里 export：本模块不覆盖已有变量，
显式 export 永远优先。

注意这不是完整沙箱：项目自有的 RAGDOCTOR_CACHE_DIR / HF_ENDPOINT 是**有意
放行**的（用户要能在 .env 里配缓存位置与镜像），它们的值另有校验——
见 core.cache.resolve_cache_dir 与 chunkers.tokenizer 对 endpoint 的处理。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

# 只允许常规环境变量名（大写字母/数字/下划线，字母或下划线开头）
_KEY_PATTERN = re.compile(r"^[A-Z_][A-Z0-9_]*$")

# 拒绝名单：能劫持网络出口、TLS 信任链或代码加载路径的变量。
# 前缀匹配覆盖 HTTP_PROXY / http_proxy 之外的同族变量（如 *_PROXY）。
_DENIED_EXACT = frozenset(
    {
        "PATH",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONSTARTUP",
        "PYTHONWARNINGS",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "SSLKEYLOGFILE",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS",
    }
)
_DENIED_SUFFIXES = ("_PROXY",)


def is_allowed_key(key: str) -> bool:
    """键名是否允许从 .env 注入。见模块 docstring 的安全边界说明。"""
    if not _KEY_PATTERN.fullmatch(key):  # fullmatch：尾随换行等不能绕过锚点
        return False
    if key in _DENIED_EXACT:
        return False
    return not key.endswith(_DENIED_SUFFIXES)


def load_env_file(path: str | Path = ".env") -> dict[str, str]:
    """把 .env 中的 KEY=VALUE 并入 os.environ，返回本次实际生效的键值。

    - 文件不存在：静默返回空 dict（.env 是可选的）
    - 跳过空行与 # 注释行；容忍 shell 风格的 ``export KEY=VALUE``
    - 未加引号的值截断行内注释（`KEY=v  # 说明`）；加引号的值原样保留
    - VALUE 允许为空但空值不写入（视为未配置）
    - 不覆盖 os.environ 已有的键；键名不在允许范围内则跳过
    - utf-8-sig 容忍 BOM，容忍 CRLF；非 UTF-8 编码抛 ValueError 说明原因
    """
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as e:
        # 中文 Windows 上记事本可能存成 GBK——报明确原因，不要抛 UnicodeDecodeError
        raise ValueError(f"{path} 不是 UTF-8 编码，请另存为 UTF-8: {e}") from e
    applied: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, raw_value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):  # shell 风格 .env 的常见写法
            key = key[len("export ") :].strip()
        value = _clean_value(raw_value)
        if not key or not value or key in os.environ or not is_allowed_key(key):
            continue
        os.environ[key] = value
        applied[key] = value
    return applied


def _clean_value(raw: str) -> str:
    """解析 KEY= 右侧的值：引号内原样，引号外截断行内注释。

    先看开头是否为引号并找配对的闭合引号——不能反过来「先判首尾同引号」，
    否则 `KEY="sk-x"  # 注释` 的末字符是注释文字，引号分支不命中，
    引号就被当成值的一部分带进 Authorization 头，换来一个无从排查的 401。
    """
    value = raw.strip()
    if not value or value.startswith("#"):  # `KEY=  # 待填` 视为未配置
        return ""
    if value[0] in "'\"":
        closing = value.find(value[0], 1)
        if closing != -1:
            return value[1:closing]  # 引号内含 # 也原样保留，引号后的内容丢弃
        # 引号未闭合：按未加引号处理，别把半个引号塞进值里
    # 行内注释必须以空白分隔，避免误伤值内部的 #（如 key#123）
    return re.split(r"\s+#", value, maxsplit=1)[0].strip()
