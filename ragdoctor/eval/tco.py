"""企业生产投产 TCO（总拥有成本）测算与管线选型处方引擎。

纯函数层（零网络、零外部依赖）：
- 支持直接读取 ``summary.json`` 实测档案中的 ``cost_per_1k_pages_rmb``、``mean_rmb`` 与分域
  ``correctness``；未传 ``summary`` 时回退至 CDocRAG-mini 四域实测基准参考值（含 ``baseline``、
  ``strong``、``smart``、``visual`` 四条内置管线）；
- 结合企业真实业务规模参数（存量页数 ``corpus_pages``、月增页数 ``monthly_new_pages``、
  日均问量 ``daily_queries``、业务文档模态分布 ``domain_weights`` 与质量红线 ``quality_floor``），
  核算首月建库成本、月度增量索引成本、月度问答成本与首年 TCO；
- 在满足 ``weighted_accuracy >= quality_floor`` 的达标管线中优选 **年度 TCO 最低** 的处方
  （若全部未达标则回退至预期正确率最高的管线并显式告警），输出中文处方理由与可落地 CLI 命令。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

TCO_SPEC_VERSION = "tco-v1"
DAYS_PER_MONTH = 30
MONTHS_PER_YEAR = 12
OVERALL_BUCKET = "总体"

DEFAULT_DOMAIN_WEIGHTS: dict[str, float] = {
    "text": 0.40,
    "table": 0.30,
    "scan": 0.15,
    "formula": 0.15,
}

# 内置基准参考值（锚定 CDocRAG-mini 39 页 / 40 题标准 list 价格表口径）
BUILTIN_REFERENCE_PROFILES: dict[str, dict[str, Any]] = {
    "baseline": {
        "cost_per_1k_pages_rmb": 0.015915,
        "mean_rmb": 0.003366,
        "correctness": {"text": 0.95, "table": 0.00, "scan": 0.00, "formula": 0.60},
    },
    "strong": {
        "cost_per_1k_pages_rmb": 0.014888,
        "mean_rmb": 0.001917,
        "correctness": {"text": 0.95, "table": 1.00, "scan": 0.00, "formula": 0.60},
    },
    "smart": {
        "cost_per_1k_pages_rmb": 0.487179,
        "mean_rmb": 0.002932,
        "correctness": {"text": 0.95, "table": 1.00, "scan": 0.85, "formula": 1.00},
    },
    "visual": {
        "cost_per_1k_pages_rmb": 1.841632,
        "mean_rmb": 0.005975,
        "correctness": {"text": 0.95, "table": 1.00, "scan": 0.80, "formula": 1.00},
    },
}

_PIPELINE_LABELS: dict[str, str] = {
    "baseline": "P1 baseline（纯文本滑窗基线）",
    "strong": "P2 strong（免GPU几何表格结构化 + 混合检索重排）",
    "smart": "P4 smart（页面级自适应多模态路由管线）",
    "visual": "P3 visual（全量页面渲染 + 全程 VLM 视觉管线）",
}


def _normalize_weights(domain_weights: Mapping[str, float] | None) -> dict[str, float]:
    raw = dict(DEFAULT_DOMAIN_WEIGHTS if domain_weights is None else domain_weights)
    if not raw:
        raise ValueError("domain_weights 不能为空字典")
    for k, v in raw.items():
        if float(v) < 0:
            raise ValueError(f"domain_weights['{k}'] 不能为负数，得到 {v}")
    total = sum(float(v) for v in raw.values())
    if total <= 0:
        raise ValueError("domain_weights 权重之和必须大于 0")
    return {str(k): float(v) / total for k, v in raw.items()}


def _load_summary_mapping(summary: Mapping[str, Any] | str | Path | None) -> Mapping[str, Any] | None:
    if summary is None:
        return None
    if isinstance(summary, Mapping):
        return summary
    path = Path(summary)
    if path.is_dir():
        path = path / "summary.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_profiles_from_summary(summary: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    buckets = summary.get("buckets") or []
    costs_by_pipe = summary.get("costs_by_pipeline") or {}
    index_by_pipe = summary.get("index") or {}

    pipeline_names: list[str] = []
    for item in buckets:
        p = item.get("pipeline")
        if isinstance(p, str) and p not in pipeline_names:
            pipeline_names.append(p)
    for mapping in (costs_by_pipe, index_by_pipe):
        for p in mapping:
            if isinstance(p, str) and p not in pipeline_names:
                pipeline_names.append(p)

    profiles: dict[str, dict[str, Any]] = {}
    for name in pipeline_names:
        ref = BUILTIN_REFERENCE_PROFILES.get(name, {})
        domain_acc: dict[str, float] = {}
        overall_acc: float | None = None
        overall_cost_fallback: float | None = None

        for b in buckets:
            if b.get("pipeline") != name:
                continue
            b_name = str(b.get("bucket") or "")
            corr_obj = b.get("correctness") or {}
            val = corr_obj.get("mean") if isinstance(corr_obj, dict) else None
            if val is None:
                # 未开启 Judge（--no-judge）时回退读取 ndcg@10 或 recall@5 检索得分
                ret = b.get("retrieval") or {}
                ndcg = ret.get("ndcg@10") or ret.get("recall@5") or {}
                val = ndcg.get("mean") if isinstance(ndcg, dict) else None
            if isinstance(val, (int, float)):
                if b_name == OVERALL_BUCKET:
                    overall_acc = float(val)
                else:
                    domain_acc[b_name] = float(val)
            if b_name == OVERALL_BUCKET and isinstance(b.get("mean_cost_rmb"), (int, float)):
                overall_cost_fallback = float(b["mean_cost_rmb"])

        cost_entry = costs_by_pipe.get(name) or {}
        mean_rmb = cost_entry.get("mean_rmb")
        if not isinstance(mean_rmb, (int, float)):
            mean_rmb = overall_cost_fallback
        if not isinstance(mean_rmb, (int, float)):
            mean_rmb = float(ref.get("mean_rmb", 0.0))

        idx_entry = index_by_pipe.get(name) or {}
        idx_per_1k = idx_entry.get("cost_per_1k_pages_rmb")
        if not isinstance(idx_per_1k, (int, float)):
            idx_per_1k = float(ref.get("cost_per_1k_pages_rmb", 0.0))

        profiles[name] = {
            "cost_per_1k_pages_rmb": float(idx_per_1k),
            "mean_rmb": float(mean_rmb),
            "correctness": domain_acc,
            "overall_accuracy": overall_acc,
        }
    return profiles


def _compute_weighted_accuracy(
    profile: Mapping[str, Any], weights: Mapping[str, float]
) -> float:
    domain_map = profile.get("correctness") or {}
    overall = profile.get("overall_accuracy")
    matched_weight = 0.0
    weighted_sum = 0.0
    for domain, w in weights.items():
        if w <= 0:
            continue
        if domain in domain_map and domain_map[domain] is not None:
            weighted_sum += w * float(domain_map[domain])
            matched_weight += w
        elif isinstance(overall, (int, float)):
            weighted_sum += w * float(overall)
            matched_weight += w
    if matched_weight > 0:
        return weighted_sum / matched_weight
    if isinstance(overall, (int, float)):
        return float(overall)
    vals = [float(v) for v in domain_map.values() if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else 0.0


def _build_reason_and_command(
    winner: Mapping[str, Any],
    all_items: Mapping[str, Mapping[str, Any]],
    *,
    quality_floor: float,
    docs_dir: str = "./docs",
) -> tuple[str, str]:
    name = str(winner["pipeline"])
    label = _PIPELINE_LABELS.get(name, name)
    acc_pct = winner["weighted_accuracy"] * 100.0
    floor_pct = quality_floor * 100.0
    annual_rmb = winner["annual_tco_rmb"]
    meets = bool(winner["meets_quality_floor"])

    visual_item = all_items.get("visual")
    strong_item = all_items.get("strong")

    if not meets:
        reason = (
            f"当前所有参评管线均未达到 {floor_pct:.0f}% 的质量红线；已按质量优先兜底推荐预期正确率最高的 "
            f"「{label}」（加权预期正确率 {acc_pct:.1f}%，首年 TCO 约 ¥{annual_rmb:,.2f}），"
            f"建议针对薄弱文档分域补充版面解析或微调行业 Prompt。"
        )
    elif name == "smart":
        save_clause = ""
        if visual_item and visual_item["annual_tco_rmb"] > annual_rmb:
            saved = visual_item["annual_tco_rmb"] - annual_rmb
            pct = saved / visual_item["annual_tco_rmb"] * 100.0
            save_clause = f"，相比全量视觉管线 visual 每年节省 ¥{saved:,.2f}（降本 {pct:.1f}%）"
        strong_clause = ""
        if strong_item and not strong_item["meets_quality_floor"]:
            strong_clause = (
                f"（纯文本/表格管线 strong 因扫描与光栅公式分域失分，加权正确率仅 "
                f"{strong_item['weighted_accuracy'] * 100:.1f}% 未过线）"
            )
        reason = (
            f"推荐部署「{label}」：按页面物理特征自动将普通文本/多栏报表走免 GPU 结构化解析与 DeepSeek 生成，"
            f"仅对无字扫描页与光栅公式页按需触发 150dpi 视觉索引与 VLM 看图作答；加权预期正确率达 {acc_pct:.1f}% "
            f"（跨越 {floor_pct:.0f}% 质量红线）{strong_clause}，首年 TCO 仅 ¥{annual_rmb:,.2f}{save_clause}。"
        )
    elif name == "strong":
        save_clause = ""
        if visual_item and visual_item["annual_tco_rmb"] > annual_rmb:
            pct = (1.0 - annual_rmb / visual_item["annual_tco_rmb"]) * 100.0
            save_clause = f"，较全量视觉管线节省 {pct:.1f}% 成本"
        reason = (
            f"推荐部署「{label}」：当前业务文档以原生电子文本与多栏报表为主（扫描件占比低），"
            f"免 GPU 几何表格恢复 + 混合检索重排即可实现 {acc_pct:.1f}% 加权预期正确率（≥ {floor_pct:.0f}% 红线），"
            f"首年 TCO 低至 ¥{annual_rmb:,.2f}{save_clause}，无需承担多模态视觉开销。"
        )
    elif name == "baseline":
        reason = (
            f"推荐部署「{label}」：业务语料以纯文本条款为主，轻量滑窗基线即达 {acc_pct:.1f}% "
            f"加权预期正确率（≥ {floor_pct:.0f}% 红线），首年 TCO 仅 ¥{annual_rmb:,.2f}，架构最简。"
        )
    elif name == "visual":
        smart_hint = (
            "（若语料中仍含大量原生文本/报表页，可进一步评估 `--pipeline smart` 按页自适应路由以削减约 50%~75% 视觉开销）"
            if "smart" not in all_items
            else ""
        )
        reason = (
            f"推荐部署「{label}」：高比例无文本层扫描件/复杂图表场景下，全页视觉检索与 VLM 看图作答取得 "
            f"{acc_pct:.1f}% 加权预期正确率（满足 {floor_pct:.0f}% 红线），首年 TCO 约 ¥{annual_rmb:,.2f}{smart_hint}。"
        )
    else:
        reason = (
            f"推荐部署管线「{name}」：在满足 {floor_pct:.0f}% 质量红线的前提下（加权预期正确率 {acc_pct:.1f}%），"
            f"取得最低首年 TCO ¥{annual_rmb:,.2f}。"
        )

    cmd = f'uv run ragdoctor ask "请输入业务问题" --docs {docs_dir} --pipeline {name}'
    return reason, cmd


def estimate_production_tco(
    summary: Mapping[str, Any] | str | Path | None = None,
    *,
    corpus_pages: int = 10_000,
    monthly_new_pages: int = 2_000,
    daily_queries: int = 500,
    domain_weights: Mapping[str, float] | None = None,
    quality_floor: float = 0.80,
    docs_dir: str = "./docs",
) -> dict[str, Any]:
    """测算各管线在目标企业生产规模下的分项与首年总拥有成本（TCO）。"""
    if corpus_pages < 0:
        raise ValueError(f"corpus_pages 不能为负数，得到 {corpus_pages}")
    if monthly_new_pages < 0:
        raise ValueError(f"monthly_new_pages 不能为负数，得到 {monthly_new_pages}")
    if daily_queries < 0:
        raise ValueError(f"daily_queries 不能为负数，得到 {daily_queries}")
    if not 0.0 <= quality_floor <= 1.0:
        raise ValueError(f"quality_floor 必须在 [0.0, 1.0] 之间，得到 {quality_floor}")

    weights = _normalize_weights(domain_weights)
    loaded = _load_summary_mapping(summary)
    if loaded is not None:
        raw_profiles = _extract_profiles_from_summary(loaded)
        source = "measured"
    else:
        raw_profiles = {}
        source = "reference_benchmark"

    if not raw_profiles:
        raw_profiles = {
            k: {
                "cost_per_1k_pages_rmb": v["cost_per_1k_pages_rmb"],
                "mean_rmb": v["mean_rmb"],
                "correctness": dict(v["correctness"]),
                "overall_accuracy": None,
            }
            for k, v in BUILTIN_REFERENCE_PROFILES.items()
        }
        source = "reference_benchmark"

    monthly_queries = daily_queries * DAYS_PER_MONTH
    pipelines_out: dict[str, dict[str, Any]] = {}

    for name, prof in raw_profiles.items():
        w_acc = _compute_weighted_accuracy(prof, weights)
        idx_per_1k = float(prof["cost_per_1k_pages_rmb"])
        mean_q_rmb = float(prof["mean_rmb"])

        initial_index_rmb = (corpus_pages / 1000.0) * idx_per_1k
        monthly_index_rmb = (monthly_new_pages / 1000.0) * idx_per_1k
        monthly_query_rmb = monthly_queries * mean_q_rmb
        annual_index_rmb = initial_index_rmb + MONTHS_PER_YEAR * monthly_index_rmb
        annual_query_rmb = MONTHS_PER_YEAR * monthly_query_rmb
        annual_tco_rmb = initial_index_rmb + MONTHS_PER_YEAR * (
            monthly_index_rmb + monthly_query_rmb
        )
        meets_floor = w_acc + 1e-9 >= quality_floor

        pipelines_out[name] = {
            "pipeline": name,
            "weighted_accuracy": round(w_acc, 6),
            "meets_quality_floor": meets_floor,
            "domain_accuracy": dict(prof.get("correctness") or {}),
            "cost_per_1k_pages_rmb": round(idx_per_1k, 6),
            "mean_rmb": round(mean_q_rmb, 6),
            "initial_index_rmb": round(initial_index_rmb, 4),
            "monthly_index_rmb": round(monthly_index_rmb, 4),
            "monthly_query_rmb": round(monthly_query_rmb, 4),
            "annual_index_rmb": round(annual_index_rmb, 4),
            "annual_query_rmb": round(annual_query_rmb, 4),
            "annual_tco_rmb": round(annual_tco_rmb, 4),
        }

    eligible = [p for p in pipelines_out.values() if p["meets_quality_floor"]]
    ineligible = [p for p in pipelines_out.values() if not p["meets_quality_floor"]]
    eligible.sort(key=lambda p: (p["annual_tco_rmb"], -p["weighted_accuracy"], p["pipeline"]))
    ineligible.sort(key=lambda p: (-p["weighted_accuracy"], p["annual_tco_rmb"], p["pipeline"]))

    ordered = [*eligible, *ineligible]
    winner = ordered[0]
    reason, cmd = _build_reason_and_command(
        winner, pipelines_out, quality_floor=quality_floor, docs_dir=docs_dir
    )

    return {
        "spec_version": TCO_SPEC_VERSION,
        "source": source,
        "assumptions": {
            "corpus_pages": corpus_pages,
            "monthly_new_pages": monthly_new_pages,
            "daily_queries": daily_queries,
            "monthly_queries": monthly_queries,
            "domain_weights": weights,
            "quality_floor": quality_floor,
        },
        "pipelines": pipelines_out,
        "ranking": [p["pipeline"] for p in ordered],
        "recommended_pipeline": winner["pipeline"],
        "meets_quality_floor": winner["meets_quality_floor"],
        "reason": reason,
        "recommended_command": cmd,
    }


def recommend_deployment(
    summary: Mapping[str, Any] | str | Path | None = None,
    *,
    corpus_pages: int = 10_000,
    monthly_new_pages: int = 2_000,
    daily_queries: int = 500,
    domain_weights: Mapping[str, float] | None = None,
    quality_floor: float = 0.80,
    docs_dir: str = "./docs",
) -> dict[str, Any]:
    """输出企业生产落地选型处方（最优管线 + 预期正确率 + TCO 拆解 + 中文处方理由 + 推荐 CLI 命令）。"""
    tco = estimate_production_tco(
        summary,
        corpus_pages=corpus_pages,
        monthly_new_pages=monthly_new_pages,
        daily_queries=daily_queries,
        domain_weights=domain_weights,
        quality_floor=quality_floor,
        docs_dir=docs_dir,
    )
    winner_name = tco["recommended_pipeline"]
    winner = tco["pipelines"][winner_name]
    visual = tco["pipelines"].get("visual")

    savings_rmb = 0.0
    savings_pct = 0.0
    if visual and visual["annual_tco_rmb"] > winner["annual_tco_rmb"]:
        savings_rmb = round(visual["annual_tco_rmb"] - winner["annual_tco_rmb"], 4)
        if visual["annual_tco_rmb"] > 0:
            savings_pct = round(savings_rmb / visual["annual_tco_rmb"], 4)

    pipe_list = ",".join(tco["pipelines"].keys())
    eval_cmd = (
        f"uv run ragdoctor run --docs {docs_dir} --qa qa.jsonl "
        f"--pipelines {pipe_list} --out runs/prod_eval"
    )

    return {
        "spec_version": TCO_SPEC_VERSION,
        "source": tco["source"],
        "recommended_pipeline": winner_name,
        "meets_quality_floor": winner["meets_quality_floor"],
        "weighted_accuracy": winner["weighted_accuracy"],
        "initial_index_rmb": winner["initial_index_rmb"],
        "monthly_index_rmb": winner["monthly_index_rmb"],
        "monthly_query_rmb": winner["monthly_query_rmb"],
        "annual_tco_rmb": winner["annual_tco_rmb"],
        "savings_vs_visual_rmb": savings_rmb,
        "savings_vs_visual_pct": savings_pct,
        "reason": tco["reason"],
        "recommended_command": tco["recommended_command"],
        "eval_command": eval_cmd,
        "assumptions": tco["assumptions"],
        "pipelines": tco["pipelines"],
        "ranking": tco["ranking"],
    }
