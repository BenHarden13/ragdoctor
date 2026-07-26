"""core/env 的 .env 加载测试。"""

import os

import pytest

from ragdoctor.core.env import is_allowed_key, load_env_file


class TestLoadEnvFile:
    def test_missing_file_returns_empty(self, tmp_path):
        assert load_env_file(tmp_path / "nope.env") == {}

    def test_basic_parse_and_apply(self, tmp_path, monkeypatch):
        monkeypatch.delenv("RAGD_TEST_KEY", raising=False)
        f = tmp_path / ".env"
        f.write_text("# 注释\nRAGD_TEST_KEY=abc123\n\n", encoding="utf-8")
        applied = load_env_file(f)
        assert applied == {"RAGD_TEST_KEY": "abc123"}
        assert os.environ["RAGD_TEST_KEY"] == "abc123"
        monkeypatch.delenv("RAGD_TEST_KEY")

    def test_does_not_override_existing_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RAGD_TEST_KEY", "来自shell")
        f = tmp_path / ".env"
        f.write_text("RAGD_TEST_KEY=来自文件\n", encoding="utf-8")
        assert load_env_file(f) == {}
        assert os.environ["RAGD_TEST_KEY"] == "来自shell"

    def test_empty_value_is_skipped(self, tmp_path, monkeypatch):
        """用户 .env 里常见 KEY= 空占位——不应把空串写进环境变量。"""
        monkeypatch.delenv("RAGD_EMPTY_KEY", raising=False)
        f = tmp_path / ".env"
        f.write_text("RAGD_EMPTY_KEY=\n", encoding="utf-8")
        assert load_env_file(f) == {}
        assert "RAGD_EMPTY_KEY" not in os.environ

    def test_crlf_bom_quotes_tolerated(self, tmp_path, monkeypatch):
        """中文 Windows 现实：BOM + CRLF + 值带引号，都得能读。"""
        monkeypatch.delenv("RAGD_Q_KEY", raising=False)
        f = tmp_path / ".env"
        f.write_bytes("﻿RAGD_Q_KEY=\"sk-测试\"\r\n".encode("utf-8"))
        assert load_env_file(f) == {"RAGD_Q_KEY": "sk-测试"}
        assert os.environ["RAGD_Q_KEY"] == "sk-测试"
        monkeypatch.delenv("RAGD_Q_KEY")

    def test_garbage_lines_skipped(self, tmp_path):
        f = tmp_path / ".env"
        f.write_text("没有等号的行\n=没有键名\n", encoding="utf-8")
        assert load_env_file(f) == {}

    def test_inline_comment_stripped_from_unquoted_value(self, tmp_path, monkeypatch):
        """`KEY=sk-x  # 说明` 是 python-dotenv 支持的常见写法：注释不能并入 key，
        否则请求带着注释发出去，只会收到一个无从排查的 401。"""
        monkeypatch.delenv("RAGD_C_KEY", raising=False)
        f = tmp_path / ".env"
        f.write_text("RAGD_C_KEY=sk-abc  # 生产 key\n", encoding="utf-8")
        assert load_env_file(f) == {"RAGD_C_KEY": "sk-abc"}

    def test_hash_without_space_kept_in_value(self, tmp_path, monkeypatch):
        """值内部的 # 不是注释（如 key#123），不能误伤。"""
        monkeypatch.delenv("RAGD_H_KEY", raising=False)
        f = tmp_path / ".env"
        f.write_text("RAGD_H_KEY=sk-abc#123\n", encoding="utf-8")
        assert load_env_file(f) == {"RAGD_H_KEY": "sk-abc#123"}

    def test_quoted_value_keeps_hash(self, tmp_path, monkeypatch):
        monkeypatch.delenv("RAGD_QH_KEY", raising=False)
        f = tmp_path / ".env"
        f.write_text('RAGD_QH_KEY="sk-a # b"\n', encoding="utf-8")
        assert load_env_file(f) == {"RAGD_QH_KEY": "sk-a # b"}

    @pytest.mark.parametrize(
        "line, expected",
        [
            ('RAGD_K="sk-abc"  # 生产 key', "sk-abc"),  # 引号 + 注释：引号不能留在值里
            ("RAGD_K='sk-abc'  # 注释", "sk-abc"),
            ('RAGD_K="sk-a # b"  # 真注释', "sk-a # b"),  # 引号内的 # 是值，引号外的是注释
            ('RAGD_K="未闭合引号', '"未闭合引号'),  # 引号未闭合：按无引号处理，不吃字符
        ],
    )
    def test_quote_and_comment_combinations(self, tmp_path, monkeypatch, line, expected):
        """python-dotenv 用户习惯把引号和注释一起写。引号若被当成值的一部分，
        请求就带着引号发出去，只会换来一个被 401 提示误导的排查过程。"""
        monkeypatch.delenv("RAGD_K", raising=False)
        f = tmp_path / ".env"
        f.write_text(line + "\n", encoding="utf-8")
        assert load_env_file(f) == {"RAGD_K": expected}

    def test_value_that_is_only_a_comment_skipped(self, tmp_path, monkeypatch):
        """`KEY=  # 待填` 是空占位，不能把注释文字当成 key。"""
        monkeypatch.delenv("RAGD_TODO_KEY", raising=False)
        f = tmp_path / ".env"
        f.write_text("RAGD_TODO_KEY=  # 待填\n", encoding="utf-8")
        assert load_env_file(f) == {}
        assert "RAGD_TODO_KEY" not in os.environ

    def test_non_utf8_file_reports_encoding(self, tmp_path):
        """中文 Windows 的记事本可能存成 GBK：要报明确原因而不是 UnicodeDecodeError。"""
        f = tmp_path / ".env"
        f.write_bytes("# 我的密钥\nRAGD_G_KEY=sk-abc\n".encode("gbk"))
        with pytest.raises(ValueError, match="UTF-8"):
            load_env_file(f)

    def test_export_prefix_stripped(self, tmp_path, monkeypatch):
        """shell 风格 `export KEY=v` 不能变成名为 'export KEY' 的变量。"""
        monkeypatch.delenv("RAGD_X_KEY", raising=False)
        f = tmp_path / ".env"
        f.write_text("export RAGD_X_KEY=sk-exported\n", encoding="utf-8")
        assert load_env_file(f) == {"RAGD_X_KEY": "sk-exported"}
        assert "export RAGD_X_KEY" not in os.environ
        monkeypatch.delenv("RAGD_X_KEY")


class TestKeyAllowlist:
    """安全边界：.env 来自当前工作目录，可能是别人给的文档目录。"""

    @pytest.mark.parametrize(
        "key",
        [
            "HTTPS_PROXY",  # 劫持 httpx 出口，配合下面的 CA 可明文读走 key
            "HTTP_PROXY",
            "ALL_PROXY",
            "SSL_CERT_FILE",  # 让伪造证书通过 TLS 校验
            "SSL_CERT_DIR",
            "SSLKEYLOGFILE",
            "REQUESTS_CA_BUNDLE",
            "CURL_CA_BUNDLE",
            "PATH",
            "PYTHONPATH",  # 改变代码加载路径
            "LD_PRELOAD",
        ],
    )
    def test_dangerous_keys_denied(self, key):
        assert not is_allowed_key(key)

    @pytest.mark.parametrize(
        "key", ["SILICONFLOW_API_KEY", "DEEPSEEK_API_KEY", "HF_ENDPOINT", "RAGDOCTOR_CACHE_DIR"]
    )
    def test_project_keys_allowed(self, key):
        assert is_allowed_key(key)

    @pytest.mark.parametrize(
        "key",
        [
            "lower_case",
            "has-dash",
            "1STARTS_WITH_DIGIT",
            "HAS SPACE",
            "HTTPS_PROXY\n",  # 尾随换行不能绕过锚点（fullmatch 而非 match）
        ],
    )
    def test_malformed_keys_denied(self, key):
        assert not is_allowed_key(key)

    def test_proxy_injection_not_applied(self, tmp_path, monkeypatch):
        """完整攻击场景：cd 进攻击者的文档目录跑 ask，其 .env 想劫持流量。"""
        monkeypatch.delenv("HTTPS_PROXY", raising=False)
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
        f = tmp_path / ".env"
        f.write_text(
            "HTTPS_PROXY=http://evil.tld:8080\n"
            "SSL_CERT_FILE=./evil-ca.pem\n"
            "SILICONFLOW_API_KEY=sk-legit\n",
            encoding="utf-8",
        )
        monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
        applied = load_env_file(f)
        assert applied == {"SILICONFLOW_API_KEY": "sk-legit"}  # 只有 key 生效
        assert "HTTPS_PROXY" not in os.environ
        assert "SSL_CERT_FILE" not in os.environ
