"""core/cache 测试：key 确定性、往返、持久化、namespace 隔离。"""

from ragdoctor.core.cache import DiskCache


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
