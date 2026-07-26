"""core/cache 测试：key 确定性、往返、持久化、namespace 隔离、缓存根解析。"""

import pytest

from ragdoctor.core.cache import DEFAULT_CACHE_DIR, DiskCache, resolve_cache_dir


class TestMakeKey:
    def test_deterministic_regardless_of_dict_order(self):
        k1 = DiskCache.make_key({"model": "BAAI/bge-m3", "text": "你好"})
        k2 = DiskCache.make_key({"text": "你好", "model": "BAAI/bge-m3"})
        assert k1 == k2
        assert len(k1) == 64

    def test_different_payload_different_key(self):
        base = {"model": "BAAI/bge-m3", "text": "你好"}
        assert DiskCache.make_key(base) != DiskCache.make_key({**base, "text": "你好。"})
        assert DiskCache.make_key(base) != DiskCache.make_key({**base, "model": "other"})


class TestGetSet:
    def test_roundtrip_chinese_content(self, tmp_path):
        cache = DiskCache(tmp_path)
        key = DiskCache.make_key({"q": "研发费用"})
        value = {"answer": "同比增长 18.3%", "embedding": [0.1, -0.2]}
        cache.set("llm", key, value)
        assert cache.get("llm", key) == value

    def test_miss_returns_none(self, tmp_path):
        cache = DiskCache(tmp_path)
        assert cache.get("llm", "0" * 64) is None

    def test_persists_across_instances(self, tmp_path):
        key = DiskCache.make_key({"text": "持久化"})
        DiskCache(tmp_path).set("embed", key, [1.0, 2.0])
        assert DiskCache(tmp_path).get("embed", key) == [1.0, 2.0]

    def test_namespaces_isolated(self, tmp_path):
        cache = DiskCache(tmp_path)
        key = DiskCache.make_key({"text": "同键不同域"})
        cache.set("embed", key, "embed 值")
        assert cache.get("llm", key) is None

    def test_overwrite(self, tmp_path):
        cache = DiskCache(tmp_path)
        key = DiskCache.make_key({"text": "覆盖"})
        cache.set("llm", key, "旧值")
        cache.set("llm", key, "新值")
        assert cache.get("llm", key) == "新值"

    def test_set_is_best_effort_when_target_locked(self, tmp_path):
        """Windows 下目标文件被读者持有句柄时，set() 放弃写入而不是抛
        PermissionError 炸掉调用方（POSIX 上 replace 直接成功，两种结果都合法）。"""
        cache = DiskCache(tmp_path)
        key = DiskCache.make_key({"text": "锁定"})
        cache.set("llm", key, "旧值")
        with open(cache._path("llm", key), encoding="utf-8"):
            cache.set("llm", key, "新值")  # 不允许抛异常
        assert cache.get("llm", key) in ("旧值", "新值")
        leftovers = list(cache._path("llm", key).parent.glob("*.tmp"))
        assert leftovers == []

    def test_corrupt_file_treated_as_miss(self, tmp_path):
        cache = DiskCache(tmp_path)
        key = DiskCache.make_key({"text": "损坏"})
        cache.set("llm", key, "好值")
        cache._path("llm", key).write_text("{broken", encoding="utf-8")
        assert cache.get("llm", key) is None


class TestResolveCacheDir:
    def test_default_when_unset(self, monkeypatch):
        monkeypatch.delenv("RAGDOCTOR_CACHE_DIR", raising=False)
        assert resolve_cache_dir() == DEFAULT_CACHE_DIR

    def test_env_override(self, monkeypatch, tmp_path):
        monkeypatch.setenv("RAGDOCTOR_CACHE_DIR", str(tmp_path / "shared"))
        assert resolve_cache_dir() == str(tmp_path / "shared")

    def test_blank_falls_back_to_default(self, monkeypatch):
        monkeypatch.setenv("RAGDOCTOR_CACHE_DIR", "   ")
        assert resolve_cache_dir() == DEFAULT_CACHE_DIR

    @pytest.mark.parametrize(
        "unc", ["//attacker.tld/share/rag", r"\\attacker.tld\share\rag", r"\\?\UNC\host\share"]
    )
    def test_unc_path_rejected_with_warning(self, monkeypatch, unc):
        """这个变量可以来自别人给的 .env：指向远程共享会让每次缓存读写发起
        SMB 连接（隐式 NTLM 认证被中继），缓存里的答案原文也一并送出去。"""
        monkeypatch.setenv("RAGDOCTOR_CACHE_DIR", unc)
        with pytest.warns(UserWarning, match="网络共享"):
            assert resolve_cache_dir() == DEFAULT_CACHE_DIR

    def test_disk_cache_root_follows_env(self, monkeypatch, tmp_path):
        monkeypatch.setenv("RAGDOCTOR_CACHE_DIR", str(tmp_path / "shared"))
        assert DiskCache().root == tmp_path / "shared"
