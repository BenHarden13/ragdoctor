"""chunkers/tokenizer 下载与降级路径测试（全部离线，mock 网络）。"""

import httpx
import pytest

from ragdoctor.chunkers import tokenizer as tok_mod
from ragdoctor.chunkers.tokenizer import _download_tokenizer, tokenizer_asset_path


class TestAssetPath:
    def test_model_name_slash_flattened(self, tmp_path):
        p = tokenizer_asset_path("BAAI/bge-m3", tmp_path)
        assert p == tmp_path / "assets" / "BAAI--bge-m3" / "tokenizer.json"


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
