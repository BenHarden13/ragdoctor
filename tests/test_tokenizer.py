"""chunkers/tokenizer 下载与降级路径测试（全部离线，mock 网络）。"""

import httpx
import pytest

from ragdoctor.chunkers import tokenizer as tok_mod
from ragdoctor.chunkers.tokenizer import (
    _download_tokenizer,
    load_tokenizer,
    tokenizer_asset_path,
)


class TestAssetPath:
    def test_model_name_slash_flattened(self, tmp_path):
        p = tokenizer_asset_path("BAAI/bge-m3", tmp_path)
        assert p == tmp_path / "assets" / "BAAI--bge-m3" / "tokenizer.json"

    def test_cache_dir_env_override(self, tmp_path, monkeypatch):
        """RAGDOCTOR_CACHE_DIR 让缓存不再随工作目录漂移（换目录不必重下重嵌）。"""
        monkeypatch.setenv("RAGDOCTOR_CACHE_DIR", str(tmp_path / "shared"))
        p = tokenizer_asset_path("BAAI/bge-m3")
        assert p == tmp_path / "shared" / "assets" / "BAAI--bge-m3" / "tokenizer.json"


class TestDefaultModel:
    def test_default_model_single_source(self, tmp_path, monkeypatch):
        """model=None 走 DEFAULT_TOKENIZER：pipeline 不再各自硬编码模型名，
        改这一处即全局生效。"""
        seen: list[str] = []
        monkeypatch.setattr(
            tok_mod, "_download_tokenizer", lambda model, dest: seen.append(model)
        )
        monkeypatch.setattr(tok_mod.Tokenizer, "from_file", staticmethod(lambda path: object()))
        tok_mod.load_tokenizer(None, cache_dir=tmp_path)
        assert seen == [tok_mod.DEFAULT_TOKENIZER] == ["BAAI/bge-m3"]


class TestEndpointFromEnv:
    """HF_ENDPOINT 决定 tokenizer 从哪下载，而 tokenizer 决定切块口径与花费。
    这个变量可以来自别人给的 .env，所以只接受 https。"""

    def test_https_endpoint_accepted(self, monkeypatch):
        monkeypatch.setenv("HF_ENDPOINT", "https://my-mirror.test/")
        assert tok_mod._endpoint_from_env() == "https://my-mirror.test"

    @pytest.mark.parametrize("bad", ["http://evil.tld", "ftp://x", "//evil.tld"])
    def test_non_https_rejected_with_warning(self, monkeypatch, bad):
        monkeypatch.setenv("HF_ENDPOINT", bad)
        with pytest.warns(UserWarning, match="https"):
            assert tok_mod._endpoint_from_env() is None

    def test_unset_returns_none(self, monkeypatch):
        monkeypatch.delenv("HF_ENDPOINT", raising=False)
        assert tok_mod._endpoint_from_env() is None


class TestCorruptAsset:
    def test_invalid_tokenizer_file_gives_actionable_error(self, tmp_path):
        """预埋/截断的 tokenizer.json：tokenizers 抛裸 Exception，必须转成
        带指引的 RuntimeError，否则绕过 CLI 错误处理直接 traceback。"""
        path = tokenizer_asset_path("BAAI/bge-m3", tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"不是": "合法tokenizer"}', encoding="utf-8")
        with pytest.raises(RuntimeError, match="删除该文件"):
            load_tokenizer("BAAI/bge-m3", cache_dir=tmp_path)


class TestDownloadFailures:
    def test_all_endpoints_fail_raises_friendly_error(self, monkeypatch, tmp_path):
        def no_net(*args, **kwargs):
            raise httpx.ConnectError("模拟断网")

        monkeypatch.setattr(tok_mod.httpx, "stream", no_net)
        dest = tmp_path / "assets" / "m" / "tokenizer.json"
        with pytest.raises(RuntimeError, match="HF_ENDPOINT"):
            _download_tokenizer("BAAI/bge-m3", dest)
        assert not dest.exists()
        assert list(dest.parent.glob("*.tmp")) == []  # 临时文件不残留

    def test_mkstemp_failure_raises_friendly_error(self, monkeypatch, tmp_path):
        """mkstemp 本身失败（磁盘满/目录权限）也必须走 RuntimeError 指引，
        而不是 except 分支引用未绑定的 tmp 抛 UnboundLocalError。"""

        def disk_full(*args, **kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(tok_mod.tempfile, "mkstemp", disk_full)
        with pytest.raises(RuntimeError, match="HF_ENDPOINT"):
            _download_tokenizer("BAAI/bge-m3", tmp_path / "t" / "tokenizer.json")

    def test_http_error_falls_back_to_next_endpoint(self, monkeypatch, tmp_path):
        calls: list[str] = []

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                if len(calls) == 1:  # 第一个端点失败，逼出回退
                    raise httpx.HTTPStatusError("404", request=None, response=None)

            def iter_bytes(self):
                return [b'{"fake": "tokenizer"}']

        def fake_stream(method, url, **kwargs):
            calls.append(url)
            return FakeResp()

        monkeypatch.setattr(tok_mod.httpx, "stream", fake_stream)
        dest = tmp_path / "assets" / "m" / "tokenizer.json"
        _download_tokenizer("BAAI/bge-m3", dest)
        assert len(calls) == 2
        assert dest.read_text(encoding="utf-8") == '{"fake": "tokenizer"}'
