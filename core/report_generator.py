"""
报告生成器
将分析引擎的结构化输出渲染为投资结论优先的 Markdown 报告。
"""

from datetime import datetime
from pathlib import Path
from typing import Optional

OUTPUT_DIR = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

SCORE_LABELS = {
    (8.0, 10.0): ("强烈买入", "🟢"),
    (6.5, 7.9):  ("买入",     "🟢"),
    (5.0, 6.4):  ("观望",     "🟡"),
    (3.0, 4.9):  ("回避",     "🔴"),
    (0.0, 2.9):  ("强烈回避", "🔴"),
}

MOAT_ZH = {
    "wide": "宽护城河",
    "narrow": "窄护城河",
    "none": "无明显护城河",
    "unknown": "待评估",
}

PRICING_ZH = {
    "strong": "强（可自主定价）",
    "moderate": "中（有一定议价权）",
    "weak": "弱（价格接受者）",
    "unknown": "待评估",
}

HOLDING_ZH = {
    "long": "长期（5年+）",
    "medium": "中期（2-3年）",
    "short": "短期（1年内）",
}


def _score_label(score: Optional[float]) -> tuple:
    if score is None:
        return "待评估", "⬜"
    for (lo, hi), (label, icon) in SCORE_LABELS.items():
        if lo <= score <= hi:
            return label, icon
    return "待评估", "⬜"


def _signal_table(bulls: list, bears: list) -> str:
    if not bulls and not bears:
        return "_暂无足够财务数据自动生成信号，请补充指标后重新分析_"
    lines = ["| 信号 | 类型 |", "|------|------|"]
    for b in bulls:
        lines.append(f"| {b} | ✅ 利多 |")
    for b in bears:
        lines.append(f"| {b} | ⚠️ 利空 |")
    return "\n".join(lines)


def _valuation_table(result: dict, fetched: dict) -> str:
    """用实际获取的财务数据生成估值诊断表"""
    cls = result.get("classification", {})
    comp_analysis = result.get("competitive_analysis", {})

    # 从 bull/bear 信号中反推数值（已格式化）
    rows = []
    all_signals = result.get("bull_signals", []) + result.get("bear_signals", [])
    metrics_found = set()
    signal_map = {}
    for sig in all_signals:
        for prefix in ["PE=", "PB=", "ROE=", "负债率=", "营收增速=", "PEG="]:
            if prefix in sig:
                key = prefix.rstrip("=")
                if key not in signal_map:
                    signal_map[key] = sig
                    metrics_found.add(key)

    guidance = {
        "PE":   "< 15 合理，< 10 低估",
        "PB":   "< 1.5 安全，> 5 需强护城河",
        "ROE":  "> 15% 良好，> 25% 优秀",
        "负债率": "< 50% 稳健，> 70% 需警惕",
        "营收增速": "> 10% 成长，< 0% 收缩",
        "PEG":  "< 1 低估，> 1.5 偏贵",
    }

    for key in ["PE", "PB", "ROE", "负债率", "营收增速", "PEG"]:
        if key in signal_map:
            sig = signal_map[key]
            is_bull = sig in result.get("bull_signals", [])
            icon = "✅" if is_bull else "⚠️"
            val_part = sig.split("，")[0] if "，" in sig else sig.split("（")[0]
            rows.append(f"| {key} | {guidance.get(key,'—')} | {val_part} | {icon} |")
        elif key in fetched:
            rows.append(f"| {key} | {guidance.get(key,'—')} | {fetched[key]} | ⬜ 已录入 |")

    if not rows:
        return "_请提供财务指标以生成估值诊断（PE/PB/ROE/负债率/营收增速）_"

    header = "| 指标 | 参考标准 | 当前值 | 信号 |\n|------|---------|--------|------|\n"
    return header + "\n".join(rows)


def _safe_margin_bar(margin: float) -> str:
    pct = int(margin * 100)
    filled = pct // 5
    bar = "█" * filled + "░" * (20 - filled)
    return f"`{bar}` {pct}%"


class ReportGenerator:
    def __init__(self):
        self.output_dir = OUTPUT_DIR

    def generate(
        self,
        analysis_result: dict,
        score: Optional[float] = None,
        fetched_values: dict = None,
        save: bool = True,
    ) -> str:
        fetched_values = fetched_values or {}

        company = analysis_result.get("company", "未知公司")
        ticker  = analysis_result.get("ticker", "")
        # 优先使用 engine 计算的评分
        final_score = score if score is not None else analysis_result.get("score")
        bull_signals = analysis_result.get("bull_signals", [])
        bear_signals = analysis_result.get("bear_signals", [])
        cls          = analysis_result.get("classification", {})
        comp         = analysis_result.get("competitive_analysis", {})
        conflicts    = analysis_result.get("conflict_resolutions", {})
        analysis_text = analysis_result.get("analysis", "")
        metrics      = analysis_result.get("key_metrics_to_check", [])
        val_methods  = analysis_result.get("valuation_methods", [])

        label, icon  = _score_label(final_score)
        score_str    = f"{final_score:.1f}" if final_score is not None else "—"
        timestamp    = datetime.now().strftime("%Y-%m-%d %H:%M")
        date_str     = datetime.now().strftime("%Y%m%d_%H%M%S")
        title_ticker = f"（{ticker}）" if ticker else ""

        # ── 安全边际 ──
        req_margin = comp.get("adjusted_safety_margin", 0.30)
        margin_bar = _safe_margin_bar(req_margin)

        # ── 护城河 / 定价权 ──
        moat_raw   = comp.get("moat_width", "unknown")
        moat_type  = comp.get("moat_type", "")
        moat_label = MOAT_ZH.get(moat_raw, moat_raw)
        if moat_type and moat_type not in ("unknown", ""):
            moat_label = f"{moat_label}（{moat_type}）"
        pricing    = PRICING_ZH.get(comp.get("pricing_power", "unknown"), "待评估")
        holding    = HOLDING_ZH.get(comp.get("holding_period_bias", "medium"), "中期")
        key_risk   = comp.get("key_risk", "")

        # ── 冲突调和中的操作建议（仅取关键3条） ──
        op_lines = []
        key_map = {
            "valuation_approach": "估值方法",
            "sell_decision":      "卖出纪律",
            "cash_management":    "仓位管理",
        }
        for key, label_cn in key_map.items():
            if key in conflicts:
                rec = conflicts[key].get("recommendation", "")
                reason = conflicts[key].get("reasoning", "")[:55]
                op_lines.append(f"| {label_cn} | {rec} | {reason}… |")

        op_table = (
            "| 维度 | 建议 | 依据 |\n|------|------|------|\n" + "\n".join(op_lines)
            if op_lines else "_暂无_"
        )

        # ── Scuttlebutt 调研重点 ──
        scuttlebutt = comp.get("scuttlebutt_focus", [])

        # ── 警告 ──
        all_warnings = cls.get("warnings", []) + comp.get("warnings", [])

        # ── 框架 ──
        frameworks_str = " / ".join(cls.get("primary_frameworks", []))

        lines = [
            f"# 投资分析报告：{company}{title_ticker}",
            f"",
            f"> {timestamp}  ·  {cls.get('industry_name', cls.get('industry', '—'))}  "
            f"·  市场环境：{cls.get('market_env', '—')}  "
            f"·  数据：规则引擎" + ("+ LLM" if "LLM" in analysis_text[:20] else ""),
            f"",
            f"---",
            f"",
            # ════ 一、核心结论 ════
            f"## 一、核心结论",
            f"",
            f"| {icon} 投资建议 | 评分 | 安全边际要求 | 护城河 |",
            f"|-----------|------|-------------|--------|",
            f"| **{label}** | **{score_str} / 10** | {margin_bar} | {moat_label} |",
            f"",
        ]

        if all_warnings:
            lines.append("### ⚠️ 风险警示")
            for w in all_warnings:
                lines.append(f"- {w}")
            lines.append("")

        lines += [
            f"---",
            f"",
            # ════ 二、估值诊断 ════
            f"## 二、估值诊断",
            f"",
            _valuation_table(analysis_result, fetched_values),
            f"",
        ]

        if bull_signals or bear_signals:
            lines += [
                f"### 量化信号",
                f"",
                _signal_table(bull_signals, bear_signals),
                f"",
            ]

        lines += [
            f"---",
            f"",
            # ════ 三、竞争护城河 ════
            f"## 三、竞争护城河",
            f"",
            f"| 维度 | 评估 |",
            f"|------|------|",
            f"| 护城河宽度 | {moat_label} |",
            f"| 定价权 | {pricing} |",
            f"| 持仓周期偏向 | {holding} |",
        ]

        if comp.get("industry_attractiveness"):
            attract_zh = {"high": "高（好行业）", "medium": "中等", "low": "低（难行业）"}
            lines.append(
                f"| 行业吸引力 | {attract_zh.get(comp['industry_attractiveness'], comp['industry_attractiveness'])} |"
            )
        if comp.get("generic_strategy"):
            strat_zh = {
                "cost_leadership": "成本领先",
                "differentiation": "差异化",
                "focus_cost": "聚焦成本",
                "focus_diff": "聚焦差异化",
                "unclear": "战略定位不清晰",
            }
            lines.append(f"| 竞争战略 | {strat_zh.get(comp['generic_strategy'], comp['generic_strategy'])} |")

        lines.append("")
        if key_risk:
            lines.append(f"**主要竞争风险：** {key_risk}")
            lines.append("")

        if scuttlebutt:
            lines.append("**深度调研重点（费雪框架）：**")
            for s in scuttlebutt:
                lines.append(f"- {s}")
            lines.append("")

        lines += [
            f"---",
            f"",
            # ════ 四、操作框架 ════
            f"## 四、操作框架",
            f"",
            op_table,
            f"",
            f"---",
            f"",
            # ════ 五、推荐估值方法 ════
            f"## 五、推荐估值方法",
            f"",
        ]
        for i, m in enumerate(val_methods, 1):
            lines.append(f"{i}. **{m}**")
        if not val_methods:
            lines.append("_由LLM根据行业特性给出_")
        lines.append("")

        lines += [
            f"---",
            f"",
            # ════ 六、待核查关键指标 ════
            f"## 六、待核查关键指标",
            f"",
        ]
        if metrics:
            for metric in metrics:
                val = fetched_values.get(metric, "—")
                icon_m = "✅" if val != "—" else "⬜"
                lines.append(f"- {icon_m} **{metric}**：{val}")
        else:
            lines.append("_无_")
        lines.append("")

        # ════ 七、输入数据核查 ════
        # 过滤掉内部控制键，只展示实际财务指标
        display_data = {k: v for k, v in fetched_values.items() if not k.startswith("_")}
        data_source = fetched_values.get("_data_source", "未知")
        macro_source = fetched_values.get("_macro_source", "未知")

        company_fields = [k for k in display_data if k not in (
            "上证整体PE（CAPE）", "十年期国债收益率", "CPI通胀率"
        )]
        macro_fields = [k for k in display_data if k in (
            "上证整体PE（CAPE）", "十年期国债收益率", "CPI通胀率"
        )]

        data_rows = []
        for k in company_fields:
            data_rows.append(f"| {k} | {display_data[k]} | ✅ |")

        # 列出常见指标中未获取到的字段
        expected = ["PE（市盈率）", "PB（市净率）", "ROE（净资产收益率）",
                    "资产负债率", "营收增速（3年CAGR）", "毛利率", "净利率",
                    "股息率", "EPS增速（3年CAGR）"]
        missing = [f for f in expected if f not in display_data]
        for k in missing:
            data_rows.append(f"| {k} | — | ⬜ 未获取 |")

        macro_rows = []
        for k in macro_fields:
            macro_rows.append(f"| {k} | {display_data[k]} | ✅ |")
        if not macro_rows:
            macro_rows.append("| 上证PE / 国债 / CPI | — | ⬜ 未获取 |")

        lines += [
            f"---",
            f"",
            f"## 七、输入数据核查",
            f"",
            f"> 数据来源：**{data_source}**（公司）｜ **{macro_source}**（宏观）"
            f"{'　⚠️ 部分指标未获取，分析基于有限数据' if missing else '　✅ 主要指标齐全'}",
            f"",
            f"**公司财务指标**",
            f"",
            f"| 指标 | 值 | 状态 |",
            f"|------|-----|------|",
        ] + data_rows + [
            f"",
            f"**宏观市场数据**",
            f"",
            f"| 指标 | 值 | 状态 |",
            f"|------|-----|------|",
        ] + macro_rows + [f""]

        # ════ 八、深度分析（LLM 输出） ════
        if analysis_text:
            lines += [
                f"---",
                f"",
                f"## 八、深度分析",
                f"",
                analysis_text,
                f"",
            ]

        # ════ 八、方法论说明（附录，书籍参考）════
        lines += [
            f"---",
            f"",
            f"## 附录：分析方法论",
            f"",
            f"本报告综合应用以下七本经典著作的核心框架：",
            f"",
            f"| 书名 | 层次 | 主要贡献 |",
            f"|------|------|---------|",
            f"| 《竞争战略》《竞争优势》| 竞争层 | 波特五力、护城河评估 |",
            f"| 《证券分析》《聪明的投资者》| 财务层 | 估值基准、安全边际 |",
            f"| 《怎样选择成长股》| 成长层 | 定性调研、成长持有 |",
            f"| 《安全边际》| 决策层 | 下行保护、买入纪律 |",
            f"| 《沃尔特·施洛斯文集》| 财务层 | 分散防御、净资产保护 |",
            f"",
            f"当前适用框架：**{frameworks_str}**",
            f"",
            f"---",
            f"",
            f"*本报告为辅助分析工具，不构成投资建议。投资决策请结合个人风险承受能力和最新市场信息。*",
        ]

        report = "\n".join(lines)

        if save:
            safe_name = company.replace("/", "_").replace(" ", "_")
            filename = f"{date_str}_{safe_name}.md"
            filepath = self.output_dir / filename
            filepath.write_text(report, encoding="utf-8")
            print(f"✅ 报告已保存：{filepath}")

        return report
