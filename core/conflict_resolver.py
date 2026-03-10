"""
冲突检测与调和器
当多本书的原则对同一问题给出不同建议时，
根据投资情境、投资者类型和市场环境，选出最适用的框架并解释原因。
"""

import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional


KB_DIR = Path(__file__).parent.parent / "knowledge_base"


@dataclass
class InvestorProfile:
    investor_type: str        # 'professional' | 'ordinary'
    time_availability: str    # 'sufficient' | 'limited'
    goal: str                 # 'absolute_return' | 'relative_return' | 'capital_preservation'
    risk_tolerance: str       # 'high' | 'medium' | 'low'


@dataclass
class MarketContext:
    cape_ratio: Optional[float] = None      # 市场整体席勒PE
    rate_environment: str = "neutral"       # 'rising' | 'falling' | 'neutral'
    inflation: str = "normal"              # 'high' | 'normal' | 'low'
    market_sentiment: str = "neutral"      # 'panic' | 'neutral' | 'euphoria'


@dataclass
class CompanyContext:
    industry: str
    peg_ratio: Optional[float] = None
    moat_width: str = "unknown"           # 'wide' | 'narrow' | 'none' | 'unknown'
    company_quality: str = "ordinary"    # 'top' | 'good' | 'ordinary'
    analysis_stage: str = "screening"   # 'screening' | 'deep_research'
    price_to_iv: Optional[float] = None  # 当前价格 / 内在价值


class ConflictResolver:
    def __init__(self):
        with open(KB_DIR / "conflicts_map.json", "r", encoding="utf-8") as f:
            self.conflicts_data = json.load(f)
        self.conflicts = {c["id"]: c for c in self.conflicts_data["conflicts"]}

    def resolve_concentration_vs_diversification(
        self, investor: InvestorProfile
    ) -> dict:
        """C_01: 集中持仓 vs 广泛分散"""
        conflict = self.conflicts["C_01"]
        if (
            investor.investor_type == "professional"
            and investor.time_availability == "sufficient"
        ):
            return {
                "recommendation": "集中策略（费雪框架）",
                "primary_books": ["怎样选择成长股"],
                "max_positions": "10-20只",
                "reasoning": "具备深度调研能力时，集中在充分了解的优秀公司优于统计分散",
                "conflict_id": "C_01",
            }
        else:
            return {
                "recommendation": "分散策略（施洛斯框架）",
                "primary_books": ["沃尔特·施洛斯文集"],
                "max_positions": "80-100只",
                "reasoning": "时间或能力有限时，广泛分散+低PB筛选是更可靠的风险控制",
                "conflict_id": "C_01",
            }

    def resolve_growth_premium(
        self, company: CompanyContext, market: MarketContext
    ) -> dict:
        """C_02: 成长溢价 vs 严格低估"""
        conflict = self.conflicts["C_02"]
        peg = company.peg_ratio

        if peg is not None and peg < 1 and company.moat_width == "wide":
            return {
                "recommendation": "接受适度估值溢价",
                "primary_books": ["怎样选择成长股"],
                "reasoning": f"PEG={peg:.2f}<1 且拥有宽护城河，成长股估值合理，费雪框架适用",
                "conflict_id": "C_02",
            }
        elif peg is not None and peg > 1.5 or company.moat_width == "none":
            return {
                "recommendation": "严格安全边际",
                "primary_books": ["证券分析", "聪明的投资者", "沃尔特·施洛斯文集"],
                "reasoning": f"PEG={peg} 偏高或缺乏护城河，格雷厄姆/卡拉曼严格低估标准适用",
                "conflict_id": "C_02",
            }
        else:
            return {
                "recommendation": "折中：要求催化剂确认",
                "primary_books": ["安全边际"],
                "reasoning": "中间地带（PEG 1-1.5，窄护城河），需要识别价值催化剂再建仓",
                "conflict_id": "C_02",
            }

    def resolve_sell_timing(
        self, company: CompanyContext
    ) -> dict:
        """C_03: 卖出标准"""
        conflict = self.conflicts["C_03"]
        price_to_iv = company.price_to_iv

        if company.company_quality == "top" and (
            price_to_iv is None or price_to_iv < 1.5
        ):
            return {
                "recommendation": "不卖出",
                "primary_books": ["怎样选择成长股"],
                "reasoning": "顶级公司估值仍合理，继续持有享受长期复利",
                "conflict_id": "C_03",
            }
        elif company.company_quality == "top" and price_to_iv and price_to_iv > 2.0:
            return {
                "recommendation": "减仓30-50%",
                "primary_books": ["怎样选择成长股", "安全边际"],
                "reasoning": f"顶级公司但价格={price_to_iv:.1f}x内在价值，极度高估时降低回撤风险",
                "conflict_id": "C_03",
            }
        elif price_to_iv and price_to_iv >= 1.0:
            return {
                "recommendation": "全部卖出",
                "primary_books": ["证券分析", "安全边际"],
                "reasoning": "普通质量公司已达公允价值，无理由继续持有",
                "conflict_id": "C_03",
            }
        else:
            return {
                "recommendation": "继续持有，监控基本面",
                "primary_books": ["证券分析"],
                "reasoning": "价格仍低于内在价值，安全边际未消失",
                "conflict_id": "C_03",
            }

    def resolve_quant_vs_qual(self, company: CompanyContext) -> dict:
        """C_04: 定量 vs 定性分析权重"""
        if company.analysis_stage == "screening":
            return {
                "recommendation": "定量优先",
                "primary_books": ["证券分析", "沃尔特·施洛斯文集"],
                "reasoning": "初筛阶段用数字快速过滤，效率优先",
                "conflict_id": "C_04",
            }
        else:
            return {
                "recommendation": "定性为主（Scuttlebutt）",
                "primary_books": ["怎样选择成长股"],
                "reasoning": "深度研究阶段验证竞争壁垒和管理层质量，数字背后的故事更关键",
                "conflict_id": "C_04",
            }

    def resolve_cash_vs_invested(
        self, investor: InvestorProfile, market: MarketContext, opportunity_count: int = 10
    ) -> dict:
        """C_05: 持有现金 vs 满仓投资"""
        cape = market.cape_ratio
        sentiment = market.market_sentiment

        if sentiment == "panic" or (cape is not None and cape < 15):
            return {
                "recommendation": "降低现金，积极建仓",
                "cash_target": "5-10%",
                "primary_books": ["证券分析", "安全边际", "沃尔特·施洛斯文集"],
                "reasoning": "市场低估或恐慌，安全边际机会充足，现金机会成本高",
                "conflict_id": "C_05",
            }
        elif cape is not None and cape > 25 and opportunity_count < 5:
            return {
                "recommendation": "提高现金比例",
                "cash_target": "20-30%",
                "primary_books": ["安全边际"],
                "reasoning": f"CAPE={cape} 偏高，合理安全边际机会稀缺，卡拉曼现金等待策略适用",
                "conflict_id": "C_05",
            }
        else:
            return {
                "recommendation": "维持正常仓位",
                "cash_target": "10-15%",
                "primary_books": ["聪明的投资者"],
                "reasoning": "市场估值中性，格雷厄姆25-75%股票配置范围内正常运作",
                "conflict_id": "C_05",
            }

    def resolve_all(
        self,
        investor: InvestorProfile,
        company: CompanyContext,
        market: MarketContext,
        opportunity_count: int = 10,
    ) -> dict:
        """一次性解析所有相关冲突，返回完整建议集"""
        return {
            "portfolio_construction": self.resolve_concentration_vs_diversification(investor),
            "valuation_approach": self.resolve_growth_premium(company, market),
            "sell_decision": self.resolve_sell_timing(company),
            "analysis_method": self.resolve_quant_vs_qual(company),
            "cash_management": self.resolve_cash_vs_invested(investor, market, opportunity_count),
        }


def demo():
    resolver = ConflictResolver()

    investor = InvestorProfile(
        investor_type="professional",
        time_availability="sufficient",
        goal="absolute_return",
        risk_tolerance="medium",
    )
    company = CompanyContext(
        industry="technology",
        peg_ratio=0.8,
        moat_width="wide",
        company_quality="top",
        analysis_stage="deep_research",
        price_to_iv=1.2,
    )
    market = MarketContext(
        cape_ratio=22.0,
        rate_environment="rising",
        inflation="normal",
        market_sentiment="neutral",
    )

    results = resolver.resolve_all(investor, company, market, opportunity_count=8)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    demo()
