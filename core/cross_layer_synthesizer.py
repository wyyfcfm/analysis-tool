"""
跨层合成器
将竞争层（波特）的输出翻译为投资层可用的参数，
并更新 CompanyContext（供 conflict_resolver 使用）和 ClassificationResult（供 analysis_engine 使用）。

核心逻辑：竞争层是前提，财务层是验证，成长层是确认，决策层是结论。
"""

from dataclasses import dataclass, field
from typing import Optional

from competitive_analyzer import CompetitiveResult
from conflict_resolver import CompanyContext


# ------------------------------------------------------------------ #
#  合成结果数据结构
# ------------------------------------------------------------------ #

@dataclass
class SynthesisResult:
    """跨层合成后的统一投资参数"""

    # 来自竞争层的核心输出
    moat_width: str                         # 'wide' | 'narrow' | 'none' | 'unknown'
    moat_type: str                          # 'brand_switching_cost' | 'cost_advantage' | 'network_effect' | ...
    pricing_power: str                      # 'strong' | 'moderate' | 'weak' | 'none'
    industry_attractiveness: str            # 'high' | 'medium' | 'low' | 'very_low'
    generic_strategy: str
    holding_period_bias: str               # 'long' | 'medium' | 'short' | 'event_driven_only'

    # 调整后的投资参数
    adjusted_safety_margin: float          # 最终要求安全边际（基准30% + 竞争调整 + 市场调整）
    adjusted_terminal_growth: float        # DCF终值成长率调整值
    company_quality: str                   # 'top' | 'good' | 'ordinary'（供 conflict_resolver 使用）

    # 框架适用性（调整冲突调和的权重）
    fisher_applicability: str              # 'high' | 'medium' | 'low'
    graham_applicability: str
    klarman_applicability: str
    schloss_applicability: str

    # 竞争层向成长层的传递
    fisher_scuttlebutt_focus: list = field(default_factory=list)  # 重点调研哪些环节
    key_risk_from_competition: str = ""

    # 跨层冲突记录
    cross_layer_conflicts: list = field(default_factory=list)

    # 完整推理摘要
    synthesis_reasoning: str = ""
    competitive_warnings: list = field(default_factory=list)


# ------------------------------------------------------------------ #
#  主合成器
# ------------------------------------------------------------------ #

class CrossLayerSynthesizer:

    BASE_SAFETY_MARGIN = 0.30          # 基准安全边际 30%
    BASE_TERMINAL_GROWTH = 0.03        # 基准DCF终值增长率 3%

    def synthesize(
        self,
        competitive: CompetitiveResult,
        market_cape: Optional[float] = None,
        market_sentiment: Optional[str] = None,
        analysis_stage: str = "deep_research",
    ) -> SynthesisResult:
        """
        competitive: CompetitiveAnalyzer.analyze() 的输出
        market_cape: 市场整体席勒PE（影响安全边际基准）
        market_sentiment: 'panic' | 'neutral' | 'euphoria'
        """

        # ---- 1. 基础参数从竞争层直接传递 ----
        moat_width = competitive.moat_width
        pricing_power = competitive.pricing_power
        holding_bias = competitive.holding_period_bias

        # ---- 2. 安全边际计算：基准 + 竞争调整 + 市场调整 ----
        sm = self.BASE_SAFETY_MARGIN
        sm += competitive.required_safety_margin_adj

        market_adj = self._calc_market_safety_margin_adj(market_cape, market_sentiment)
        sm += market_adj
        sm = round(max(0.15, min(0.60, sm)), 2)  # 限制在 15%-60%

        # ---- 3. DCF终值调整 ----
        tg = self.BASE_TERMINAL_GROWTH + competitive.dcf_terminal_growth_adj
        tg = round(max(0.01, min(0.05, tg)), 3)

        # ---- 4. 公司质量推断 ----
        company_quality = self._infer_company_quality(competitive)

        # ---- 5. 框架适用性调整 ----
        applicability = self._calc_framework_applicability(competitive)

        # ---- 6. Scuttlebutt重点 ----
        scuttlebutt_focus = self._build_scuttlebutt_focus(competitive)

        # ---- 7. 主要竞争风险 ----
        key_risk = self._identify_key_risk(competitive)

        # ---- 8. 跨层冲突检测 ----
        cross_conflicts = self._detect_cross_layer_conflicts(competitive, sm)

        # ---- 9. 推理摘要 ----
        reasoning = self._build_reasoning(
            competitive, sm, market_adj, tg, company_quality, applicability
        )

        return SynthesisResult(
            moat_width=moat_width,
            moat_type=competitive.moat_type,
            pricing_power=pricing_power,
            industry_attractiveness=competitive.industry_attractiveness,
            generic_strategy=competitive.generic_strategy,
            holding_period_bias=holding_bias,
            adjusted_safety_margin=sm,
            adjusted_terminal_growth=tg,
            company_quality=company_quality,
            fisher_applicability=applicability["fisher"],
            graham_applicability=applicability["graham"],
            klarman_applicability=applicability["klarman"],
            schloss_applicability=applicability["schloss"],
            fisher_scuttlebutt_focus=scuttlebutt_focus,
            key_risk_from_competition=key_risk,
            cross_layer_conflicts=cross_conflicts,
            synthesis_reasoning=reasoning,
            competitive_warnings=competitive.warnings,
        )

    # ------------------------------------------------------------------ #
    #  内部计算方法
    # ------------------------------------------------------------------ #

    def _calc_market_safety_margin_adj(
        self, cape: Optional[float], sentiment: Optional[str]
    ) -> float:
        adj = 0.0
        if cape:
            if cape > 30:
                adj += 0.10
            elif cape > 25:
                adj += 0.05
            elif cape < 15:
                adj -= 0.05
        if sentiment == "euphoria":
            adj += 0.05
        elif sentiment == "panic":
            adj -= 0.05
        return adj

    def _infer_company_quality(self, cr: CompetitiveResult) -> str:
        """
        综合五力吸引力 + 战略类型 + 护城河宽度推断公司质量等级。
        用于 conflict_resolver 的卖出决策。
        """
        if (cr.industry_attractiveness == "high"
                and cr.moat_width == "wide"
                and cr.generic_strategy in ("differentiation", "focus_differentiation")):
            return "top"
        elif (cr.industry_attractiveness in ("high", "medium")
              and cr.moat_width in ("wide", "narrow")
              and cr.generic_strategy != "stuck_in_middle"):
            return "good"
        else:
            return "ordinary"

    def _calc_framework_applicability(self, cr: CompetitiveResult) -> dict:
        """根据竞争结论调整各书框架的适用程度"""
        strategy = cr.generic_strategy
        attractiveness = cr.industry_attractiveness

        # 费雪最适用于：差异化战略 + 高吸引力行业
        fisher = (
            "high" if strategy in ("differentiation", "focus_differentiation")
                       and attractiveness in ("high", "medium")
            else "medium" if strategy == "cost_leadership"
            else "low"
        )

        # 格雷厄姆适用于：任何行业，但在低吸引力行业更需要他的保守估值
        graham = (
            "high" if attractiveness in ("low", "very_low") or strategy == "stuck_in_middle"
            else "medium"
        )

        # 卡拉曼在：夹在中间 + 需要催化剂 + 低吸引力行业最为关键
        klarman = (
            "high" if strategy == "stuck_in_middle" or attractiveness == "very_low"
            else "medium" if attractiveness == "low"
            else "medium"  # 始终保留卡拉曼的风险管理视角
        )

        # 施洛斯最适用于：成本领先 + 资产密集 + 无需深度理解竞争优势
        schloss = (
            "high" if strategy == "cost_leadership" and attractiveness in ("medium", "low")
            else "medium" if attractiveness == "very_low"  # 极差行业反而适合施洛斯的资产清算逻辑
            else "low" if strategy in ("differentiation", "focus_differentiation")
            else "medium"
        )

        return {
            "fisher": fisher,
            "graham": graham,
            "klarman": klarman,
            "schloss": schloss,
        }

    def _build_scuttlebutt_focus(self, cr: CompetitiveResult) -> list:
        """根据价值链强点和竞争战略，生成费雪Scuttlebutt调研的重点方向"""
        focus = []
        strengths = cr.value_chain_strengths

        if "brand_channel" in strengths:
            focus.extend(["品牌溢价率是否可持续", "渠道控制力变化趋势", "客户净推荐值(NPS)"])
        if "technology_patent" in strengths:
            focus.extend(["研发/收入比趋势", "竞争者技术追赶速度", "专利到期风险"])
        if "cost_advantage" in strengths:
            focus.extend(["规模是否仍可继续扩大", "成本领先地位是否有新挑战者"])
        if "switching_cost" in strengths:
            focus.extend(["客户留存率/续费率", "迁移成本是否在上升还是下降"])
        if "network_effect" in strengths:
            focus.extend(["用户增速是否仍处于网络效应临界点以上", "多边平台各方满意度"])

        # 基于五力补充
        if cr.substitute_risk and "快速发展" in cr.substitute_risk:
            focus.append("替代品技术路线是否已确定，用户迁移速度")
        if cr.buyer_power_level and "主导" in cr.buyer_power_level:
            focus.append("关键大客户续约意愿，是否有多元化计划")

        return focus[:6]  # 最多6个，避免调研过于分散

    def _identify_key_risk(self, cr: CompetitiveResult) -> str:
        strategy = cr.generic_strategy
        strengths = cr.value_chain_strengths

        if strategy == "stuck_in_middle":
            return "战略模糊是最大风险：既无成本优势也无差异化，业绩可能持续恶化"
        if "brand_channel" in strengths:
            return "品牌老化或渠道被数字化颠覆"
        if "technology_patent" in strengths:
            return "技术代际更迭或专利到期后竞争优势骤降"
        if "cost_advantage" in strengths:
            return "市场份额见顶后规模优势消失，或低成本新进入者出现"
        if cr.industry_attractiveness in ("low", "very_low"):
            return "行业结构性衰退，即使个股优秀也面临天花板"
        return "竞争格局恶化（替代品快速渗透或新进入者强势入场）"

    def _detect_cross_layer_conflicts(
        self, cr: CompetitiveResult, adjusted_sm: float
    ) -> list:
        """检测竞争层结论与投资层原则的潜在冲突"""
        conflicts = []

        # 冲突1：高吸引力行业但需要超高安全边际（市场给出了折价）
        if cr.industry_attractiveness == "high" and adjusted_sm > 0.40:
            conflicts.append({
                "type": "CLC_market_vs_competitive",
                "description": "行业结构优秀（波特高评分）但市场估值给出了大幅折价，可能存在市场尚未发现的风险或巨大机会",
                "recommendation": "深度核查是否有未被市场定价的风险；如基本面确实健康，这可能是卡拉曼式的最佳买入窗口"
            })

        # 冲突2：差异化战略但波特评分显示买方议价力强（内部矛盾）
        if (cr.generic_strategy == "differentiation"
                and cr.buyer_power_level
                and "主导" in cr.buyer_power_level):
            conflicts.append({
                "type": "CLC_strategy_vs_buyer_power",
                "description": "公司声称差异化战略，但买方集中且议价力强，差异化溢价实际受限",
                "recommendation": "重点核查定价权：毛利率是否稳定？大客户集中度是否上升？"
            })

        # 冲突3：极低行业吸引力但费雪框架被高度使用
        if cr.industry_attractiveness == "very_low" and cr.generic_strategy != "stuck_in_middle":
            conflicts.append({
                "type": "CLC_fisher_in_bad_industry",
                "description": "行业五力结构极差，使用费雪长期持有框架需谨慎",
                "recommendation": "即使公司本身优秀，行业天花板会限制长期复利空间；考虑卡拉曼的催化剂退出策略"
            })

        return conflicts

    def _build_reasoning(
        self, cr: CompetitiveResult, sm: float,
        market_adj: float, tg: float,
        quality: str, applicability: dict
    ) -> str:
        lines = [
            f"【竞争层 → 投资层 传递摘要】",
            f"",
            f"行业吸引力：{cr.industry_attractiveness}（五力总分 {cr.five_forces_total}，置信度：{cr.confidence}）",
            f"通用战略：{cr.generic_strategy} → 护城河类型：{cr.moat_type}，宽度：{cr.moat_width}",
            f"定价权：{cr.pricing_power}",
            f"",
            f"安全边际计算：",
            f"  基准 30% + 行业调整 {cr.required_safety_margin_adj:+.0%} + 市场调整 {market_adj:+.0%}",
            f"  = 最终要求安全边际：{sm:.0%}",
            f"",
            f"DCF终值增长率调整：{self.BASE_TERMINAL_GROWTH:.1%} {cr.dcf_terminal_growth_adj:+.3f} → {tg:.1%}",
            f"公司质量等级：{quality}（影响卖出决策）",
            f"持仓周期偏向：{cr.holding_period_bias}",
            f"",
            f"框架适用性调整：",
            f"  费雪(成长层)：{applicability['fisher']}  |  格雷厄姆(财务层)：{applicability['graham']}",
            f"  卡拉曼(决策层)：{applicability['klarman']}  |  施洛斯(财务层)：{applicability['schloss']}",
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    #  快捷方法：将合成结果更新到 CompanyContext
    # ------------------------------------------------------------------ #

    def update_company_context(
        self, ctx: CompanyContext, synthesis: SynthesisResult
    ) -> CompanyContext:
        """用竞争层合成结论覆盖 CompanyContext 中的未知字段"""
        if ctx.moat_width == "unknown":
            ctx.moat_width = synthesis.moat_width
        if ctx.company_quality == "ordinary" and synthesis.company_quality != "ordinary":
            ctx.company_quality = synthesis.company_quality
        return ctx


def demo():
    from competitive_analyzer import CompetitiveAnalyzer, build_competitive_input

    analyzer = CompetitiveAnalyzer()
    synthesizer = CrossLayerSynthesizer()

    # 茅台类消费品龙头
    ci = build_competitive_input(
        rivalry=2, new_entrants=1, substitutes=2, buyer_power=1, supplier_power=2,
        generic_strategy="differentiation",
        brand_channel=True,
        gross_margin_vs_industry="above",
        market_share_trend="stable",
    )
    comp_result = analyzer.analyze(ci)
    synthesis = synthesizer.synthesize(
        comp_result,
        market_cape=22.0,
        market_sentiment="neutral",
    )

    print(synthesis.synthesis_reasoning)
    print(f"\n费雪Scuttlebutt重点：{synthesis.fisher_scuttlebutt_focus}")
    print(f"主要竞争风险：{synthesis.key_risk_from_competition}")
    if synthesis.cross_layer_conflicts:
        print(f"\n跨层冲突：")
        for c in synthesis.cross_layer_conflicts:
            print(f"  [{c['type']}] {c['description']}")


if __name__ == "__main__":
    demo()
