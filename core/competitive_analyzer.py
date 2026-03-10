"""
竞争层分析引擎（波特框架）
实现五力模型评分、价值链强点识别、通用战略判断。
输出 CompetitiveResult，供 cross_layer_synthesizer.py 翻译为投资层输入。

使用方式：
  1. 用户手动评分（最准确）
  2. 传入关键财务指标，系统自动推断（粗估）
  3. 结合LLM对行业描述做评分（需API Key）
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

KB_DIR = Path(__file__).parent.parent / "knowledge_base"


# ------------------------------------------------------------------ #
#  数据结构
# ------------------------------------------------------------------ #

@dataclass
class FiveForceScores:
    """五力评分，每项1-5（1=对企业有利，5=不利）"""
    rivalry: Optional[float] = None         # 现有竞争者激烈程度
    new_entrants: Optional[float] = None    # 潜在进入者威胁
    substitutes: Optional[float] = None     # 替代品威胁
    buyer_power: Optional[float] = None     # 买方议价能力
    supplier_power: Optional[float] = None  # 供方议价能力

    def total(self) -> Optional[float]:
        filled = [v for v in [self.rivalry, self.new_entrants,
                               self.substitutes, self.buyer_power,
                               self.supplier_power] if v is not None]
        return round(sum(filled), 1) if filled else None

    def filled_count(self) -> int:
        return sum(1 for v in [self.rivalry, self.new_entrants,
                                self.substitutes, self.buyer_power,
                                self.supplier_power] if v is not None)


@dataclass
class ValueChainStrengths:
    """价值链强点（用户标记或推断）"""
    brand_channel: bool = False      # 品牌+渠道优势
    technology_rd: bool = False      # 技术+研发优势
    scale_cost: bool = False         # 规模+成本优势
    supply_chain: bool = False       # 供应链整合优势
    service_lock_in: bool = False    # 服务/转换成本优势
    network_effect: bool = False     # 网络效应

    def primary_strength(self) -> str:
        """返回最主要的优势类型"""
        mapping = {
            "brand_channel": self.brand_channel,
            "technology_patent": self.technology_rd,
            "cost_advantage": self.scale_cost,
            "supply_chain": self.supply_chain,
            "switching_cost": self.service_lock_in,
            "network_effect": self.network_effect,
        }
        active = [k for k, v in mapping.items() if v]
        if not active:
            return "none"
        return active[0]

    def all_strengths(self) -> list:
        mapping = {
            "brand_channel": self.brand_channel,
            "technology_patent": self.technology_rd,
            "cost_advantage": self.scale_cost,
            "supply_chain": self.supply_chain,
            "switching_cost": self.service_lock_in,
            "network_effect": self.network_effect,
        }
        return [k for k, v in mapping.items() if v]


@dataclass
class CompetitiveInput:
    """用户传入的竞争分析输入"""
    # 五力评分（可部分填写）
    five_forces: FiveForceScores = field(default_factory=FiveForceScores)

    # 通用战略（可手动指定，否则推断）
    generic_strategy: Optional[str] = None
    # 'cost_leadership' | 'differentiation' | 'focus_cost' |
    # 'focus_differentiation' | 'stuck_in_middle' | None（自动推断）

    # 价值链强点
    value_chain: ValueChainStrengths = field(default_factory=ValueChainStrengths)

    # 辅助推断用的财务信号（当五力未全部填写时使用）
    gross_margin_vs_industry: Optional[str] = None   # 'above' | 'at' | 'below'
    market_share_trend: Optional[str] = None          # 'growing' | 'stable' | 'declining'
    top5_customer_pct: Optional[float] = None         # 前5大客户收入占比 %
    top5_supplier_pct: Optional[float] = None         # 前5大供应商采购占比 %
    new_competitor_count_5y: Optional[int] = None     # 近5年新进入竞争者数量
    industry_cr5: Optional[float] = None              # 行业CR5集中度 %


@dataclass
class CompetitiveResult:
    """竞争层分析输出"""
    five_forces_total: Optional[float]
    industry_attractiveness: str            # 'high' | 'medium' | 'low' | 'very_low'
    generic_strategy: str
    moat_type: str                          # 与 competitive_layer.json 映射
    value_chain_strengths: list
    confidence: str                         # 'high' | 'medium' | 'low'（评分完整度）

    # 关键定性结论
    rivalry_level: str = ""
    entry_barrier: str = ""
    substitute_risk: str = ""
    buyer_power_level: str = ""
    supplier_power_level: str = ""

    warnings: list = field(default_factory=list)
    reasoning: str = ""

    # 向投资层传递的调整参数（由 cross_layer_synthesizer 填充）
    required_safety_margin_adj: float = 0.0
    dcf_terminal_growth_adj: float = 0.0
    pricing_power: str = "unknown"          # 'strong' | 'moderate' | 'weak' | 'none'
    moat_width: str = "unknown"             # 'wide' | 'narrow' | 'none'
    holding_period_bias: str = "medium"    # 'long' | 'medium' | 'short' | 'event_driven_only'


# ------------------------------------------------------------------ #
#  主分析器
# ------------------------------------------------------------------ #

class CompetitiveAnalyzer:
    def __init__(self):
        with open(KB_DIR / "competitive_layer.json", "r", encoding="utf-8") as f:
            self.kb = json.load(f)
        self.five_forces_kb = self.kb["five_forces_scoring"]
        self.strategies_kb = self.kb["generic_strategies"]
        self.mapping_kb = self.kb["concept_mapping_to_investment"]["mappings"]

    # ------------------------------------------------------------------ #
    #  五力评分与行业吸引力
    # ------------------------------------------------------------------ #

    def _infer_missing_forces(self, ci: CompetitiveInput) -> FiveForceScores:
        """用财务信号推断未填写的力量评分"""
        ff = ci.five_forces

        if ff.rivalry is None:
            if ci.gross_margin_vs_industry == "above":
                ff.rivalry = 2.0
            elif ci.gross_margin_vs_industry == "below":
                ff.rivalry = 4.0
            elif ci.market_share_trend == "declining":
                ff.rivalry = 4.0
            else:
                ff.rivalry = 3.0

        if ff.new_entrants is None:
            if ci.new_competitor_count_5y is not None:
                ff.new_entrants = min(5, 1 + ci.new_competitor_count_5y * 0.5)
            elif ci.industry_cr5 and ci.industry_cr5 > 70:
                ff.new_entrants = 2.0
            else:
                ff.new_entrants = 3.0

        if ff.buyer_power is None:
            if ci.top5_customer_pct and ci.top5_customer_pct > 50:
                ff.buyer_power = 4.0
            elif ci.top5_customer_pct and ci.top5_customer_pct < 20:
                ff.buyer_power = 2.0
            else:
                ff.buyer_power = 3.0

        if ff.supplier_power is None:
            if ci.top5_supplier_pct and ci.top5_supplier_pct > 60:
                ff.supplier_power = 4.0
            elif ci.top5_supplier_pct and ci.top5_supplier_pct < 30:
                ff.supplier_power = 2.0
            else:
                ff.supplier_power = 3.0

        if ff.substitutes is None:
            ff.substitutes = 3.0  # 默认中性

        return ff

    def _score_industry_attractiveness(self, total: float) -> str:
        for range_key, data in self.five_forces_kb["industry_attractiveness"].items():
            low, high = map(int, range_key.split("_to_"))
            if low <= total <= high:
                return data["label"].split("吸引力")[0] + "吸引力", data
        return "未知吸引力", {}

    def _attractiveness_id(self, total: float) -> str:
        if total <= 10:
            return "high"
        elif total <= 15:
            return "medium"
        elif total <= 20:
            return "low"
        return "very_low"

    # ------------------------------------------------------------------ #
    #  通用战略判断
    # ------------------------------------------------------------------ #

    def _infer_generic_strategy(self, ci: CompetitiveInput) -> str:
        if ci.generic_strategy:
            return ci.generic_strategy

        vc = ci.value_chain
        gm = ci.gross_margin_vs_industry
        ms = ci.market_share_trend

        # 差异化信号：高毛利 + 品牌/技术优势
        if gm == "above" and (vc.brand_channel or vc.technology_rd or vc.service_lock_in):
            return "differentiation"

        # 成本领先信号：规模优势 + 市场份额稳定或增长 + 毛利率不高但净利率尚可
        if vc.scale_cost and ms in ("stable", "growing"):
            return "cost_leadership"

        # 专注差异化：市场份额小但毛利高
        if gm == "above" and ci.top5_customer_pct and ci.top5_customer_pct > 30:
            return "focus_differentiation"

        # 夹在中间：没有明显信号
        if gm == "below" and ms == "declining":
            return "stuck_in_middle"

        return "differentiation"  # 默认乐观假设，需用户验证

    # ------------------------------------------------------------------ #
    #  力量定性描述
    # ------------------------------------------------------------------ #

    def _describe_force(self, force_name: str, score: float) -> str:
        guide = self.five_forces_kb["forces"].get(force_name, {}).get("scoring_guide", {})
        key = str(round(score))
        return guide.get(key, f"评分{score:.1f}")

    # ------------------------------------------------------------------ #
    #  主分析入口
    # ------------------------------------------------------------------ #

    def analyze(self, ci: CompetitiveInput, industry_id: str = "") -> CompetitiveResult:
        # 推断未填写的力量
        ff = self._infer_missing_forces(ci)
        total = ff.total()
        filled = ff.filled_count()
        confidence = "high" if filled == 5 else ("medium" if filled >= 3 else "low")

        # 行业吸引力
        attractiveness_id = self._attractiveness_id(total)
        attr_data = self.five_forces_kb["industry_attractiveness"].get(
            {
                "high": "5_to_10",
                "medium": "11_to_15",
                "low": "16_to_20",
                "very_low": "21_to_25",
            }.get(attractiveness_id, "11_to_15"), {}
        )

        # 通用战略
        strategy = self._infer_generic_strategy(ci)
        strategy_data = self.strategies_kb.get(strategy, {})

        # 护城河类型和定价权
        moat_type = strategy_data.get("moat_type", "none")
        vc_strengths = ci.value_chain.all_strengths()

        # 定价权推断
        if strategy == "differentiation" or strategy == "focus_differentiation":
            pricing_power = "strong"
        elif strategy == "cost_leadership":
            pricing_power = "moderate"
        elif strategy == "stuck_in_middle":
            pricing_power = "none"
        else:
            pricing_power = "moderate"

        # 护城河宽度
        if attractiveness_id == "high" and strategy in ("differentiation", "focus_differentiation"):
            moat_width = "wide"
        elif attractiveness_id == "very_low" or strategy == "stuck_in_middle":
            moat_width = "none"
        else:
            moat_width = "narrow"

        # 安全边际调整
        sm_adj = attr_data.get("required_safety_margin_adj", 0.0)
        tg_adj = attr_data.get("dcf_terminal_growth_adjustment", 0.0)

        # 持仓周期偏向
        holding = {
            "high": "long",
            "medium": "medium",
            "low": "short",
            "very_low": "event_driven_only",
        }.get(attractiveness_id, "medium")

        # 警告
        warnings = []
        if strategy == "stuck_in_middle":
            warnings.append("⚠ [竞争层] 公司战略模糊（夹在中间），缺乏持续竞争优势，需要更大安全边际(+20%)")
        if attractiveness_id in ("low", "very_low"):
            warnings.append(f"⚠ [竞争层] 行业五力总分{total}，结构吸引力低，即使个股优秀也面临行业天花板")
        if ff.buyer_power and ff.buyer_power >= 4:
            warnings.append("⚠ [竞争层] 买方议价能力强，定价权受压，警惕毛利率持续下行")
        if ff.substitutes and ff.substitutes >= 4:
            warnings.append("⚠ [竞争层] 替代品威胁高，长期需求可能被侵蚀，费雪长期持有逻辑需重新验证")

        # 推理描述
        reasoning = (
            f"五力分析（{filled}/5项评分）：总分{total}，{attractiveness_id}行业吸引力。\n"
            f"通用战略：{strategy_data.get('name', strategy)}。"
            f"护城河类型：{moat_type}，宽度：{moat_width}。\n"
            f"价值链强点：{', '.join(vc_strengths) if vc_strengths else '未识别'}。"
        )

        return CompetitiveResult(
            five_forces_total=total,
            industry_attractiveness=attractiveness_id,
            generic_strategy=strategy,
            moat_type=moat_type,
            value_chain_strengths=vc_strengths,
            confidence=confidence,
            rivalry_level=self._describe_force("rivalry", ff.rivalry or 3),
            entry_barrier=self._describe_force("new_entrants", ff.new_entrants or 3),
            substitute_risk=self._describe_force("substitutes", ff.substitutes or 3),
            buyer_power_level=self._describe_force("buyer_power", ff.buyer_power or 3),
            supplier_power_level=self._describe_force("supplier_power", ff.supplier_power or 3),
            warnings=warnings,
            reasoning=reasoning,
            required_safety_margin_adj=sm_adj,
            dcf_terminal_growth_adj=tg_adj,
            pricing_power=pricing_power,
            moat_width=moat_width,
            holding_period_bias=holding,
        )


# ------------------------------------------------------------------ #
#  便捷构建函数
# ------------------------------------------------------------------ #

def build_competitive_input(
    rivalry: float = None,
    new_entrants: float = None,
    substitutes: float = None,
    buyer_power: float = None,
    supplier_power: float = None,
    generic_strategy: str = None,
    brand_channel: bool = False,
    technology_rd: bool = False,
    scale_cost: bool = False,
    service_lock_in: bool = False,
    network_effect: bool = False,
    supply_chain: bool = False,
    gross_margin_vs_industry: str = None,
    market_share_trend: str = None,
    top5_customer_pct: float = None,
    top5_supplier_pct: float = None,
    new_competitor_count_5y: int = None,
    industry_cr5: float = None,
) -> CompetitiveInput:
    return CompetitiveInput(
        five_forces=FiveForceScores(
            rivalry=rivalry,
            new_entrants=new_entrants,
            substitutes=substitutes,
            buyer_power=buyer_power,
            supplier_power=supplier_power,
        ),
        generic_strategy=generic_strategy,
        value_chain=ValueChainStrengths(
            brand_channel=brand_channel,
            technology_rd=technology_rd,
            scale_cost=scale_cost,
            service_lock_in=service_lock_in,
            network_effect=network_effect,
            supply_chain=supply_chain,
        ),
        gross_margin_vs_industry=gross_margin_vs_industry,
        market_share_trend=market_share_trend,
        top5_customer_pct=top5_customer_pct,
        top5_supplier_pct=top5_supplier_pct,
        new_competitor_count_5y=new_competitor_count_5y,
        industry_cr5=industry_cr5,
    )


def demo():
    analyzer = CompetitiveAnalyzer()

    # 示例：消费品龙头（茅台类）
    ci = build_competitive_input(
        rivalry=2,          # 寡头格局，竞争有序
        new_entrants=1,     # 极高进入壁垒（品牌+许可）
        substitutes=2,      # 替代品存在但粘性强
        buyer_power=1,      # 消费者高度分散
        supplier_power=2,   # 原材料多元
        generic_strategy="differentiation",
        brand_channel=True,
        gross_margin_vs_industry="above",
        market_share_trend="stable",
    )
    result = analyzer.analyze(ci, industry_id="consumer_staples")
    print(f"五力总分: {result.five_forces_total}")
    print(f"行业吸引力: {result.industry_attractiveness}")
    print(f"通用战略: {result.generic_strategy}")
    print(f"护城河宽度: {result.moat_width}")
    print(f"定价权: {result.pricing_power}")
    print(f"安全边际调整: {result.required_safety_margin_adj:+.0%}")
    print(f"持仓周期偏向: {result.holding_period_bias}")
    print(f"\n推理: {result.reasoning}")
    if result.warnings:
        for w in result.warnings:
            print(w)


if __name__ == "__main__":
    demo()
