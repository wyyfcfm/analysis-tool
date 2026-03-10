"""
情境分类器
根据公司基础信息、财务指标和市场数据，
自动判断适用的行业框架、市场环境，并推荐主要分析框架。
同时判断是否应触发竞争层（波特框架）分析。
"""

import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

KB_DIR = Path(__file__).parent.parent / "knowledge_base"


@dataclass
class CompanyInput:
    """用户输入的公司基础信息"""
    name: str
    ticker: Optional[str] = None
    industry_hint: Optional[str] = None    # 用户自述行业，可为空

    # 财务指标（可从外部工具获取后填入）
    pb_ratio: Optional[float] = None
    pe_ratio: Optional[float] = None
    peg_ratio: Optional[float] = None
    roe: Optional[float] = None             # %
    debt_ratio: Optional[float] = None     # 负债/总资产 %
    revenue_growth: Optional[float] = None  # 近3年营收CAGR %
    fcf_margin: Optional[float] = None      # 自由现金流利润率 %
    dividend_years: Optional[int] = None   # 连续分红年数
    npl_ratio: Optional[float] = None      # 不良贷款率（金融行业）
    rd_ratio: Optional[float] = None       # 研发/收入比 %

    # 竞争层辅助信号（可选，有助于自动推断五力）
    gross_margin_vs_industry: Optional[str] = None   # 'above' | 'at' | 'below'
    market_share_trend: Optional[str] = None          # 'growing' | 'stable' | 'declining'
    top5_customer_pct: Optional[float] = None         # 前5大客户收入占比 %
    top5_supplier_pct: Optional[float] = None         # 前5大供应商采购占比 %
    new_competitor_count_5y: Optional[int] = None     # 近5年新进入竞争者数量
    industry_cr5: Optional[float] = None              # 行业CR5集中度 %


@dataclass
class MarketInput:
    cape_ratio: Optional[float] = None
    risk_free_rate: Optional[float] = None  # 十年期国债收益率 %
    cpi: Optional[float] = None             # 通胀率 %
    market_sentiment_score: Optional[float] = None  # 0-100，越低越恐慌


@dataclass
class ClassificationResult:
    industry_id: str
    industry_name: str
    market_environment: str
    primary_frameworks: list
    secondary_frameworks: list
    avoid_frameworks: list
    key_metrics_to_check: list
    valuation_methods: list
    special_warnings: list = field(default_factory=list)
    reasoning: str = ""
    # 竞争层路由结论
    invoke_competitive_layer: bool = False
    competitive_layer_note: str = ""


class ContextClassifier:
    # 不触发竞争层的行业（监管主导，五力分析价值有限）
    COMPETITIVE_LAYER_EXCLUDED = {"financial", "utility_energy"}

    def __init__(self):
        with open(KB_DIR / "industry_context.json", "r", encoding="utf-8") as f:
            ctx = json.load(f)
        self.industries = {ind["id"]: ind for ind in ctx["industries"]}
        self.market_envs = {env["id"]: env for env in ctx["market_environments"]}

    # ------------------------------------------------------------------ #
    #  行业识别
    # ------------------------------------------------------------------ #

    def _detect_industry(self, company: CompanyInput) -> str:
        """
        基于财务特征和用户提示推断行业 ID。
        规则顺序：用户提示 > 财务特征指纹匹配。
        """
        hint = (company.industry_hint or "").lower()

        keyword_map = {
            "technology": ["科技", "互联网", "软件", "云", "tech", "internet", "software", "saas", "ai", "芯片", "半导体"],
            "financial": ["银行", "保险", "证券", "金融", "bank", "insurance", "finance", "brokerage"],
            "cyclical": ["钢铁", "化工", "煤炭", "航运", "矿", "大宗", "steel", "chemical", "shipping", "mining", "commodity"],
            "consumer_staples": ["食品", "饮料", "日化", "超市", "food", "beverage", "staple", "retail"],
            "consumer_discretionary": ["汽车", "奢侈品", "服装", "电商", "酒店", "旅游", "auto", "luxury", "apparel", "ecommerce"],
            "industrial_manufacturing": ["制造", "机械", "航空", "电力设备", "manufacturing", "industrial", "machinery"],
            "real_estate": ["房地产", "地产", "物业", "reit", "real estate", "property"],
            "healthcare": ["医疗", "制药", "生物", "医药", "healthcare", "pharma", "biotech", "medical"],
            "utility_energy": ["电力", "水务", "燃气", "公用", "utility", "energy", "power", "gas", "water"],
        }

        for ind_id, keywords in keyword_map.items():
            if any(kw in hint for kw in keywords):
                return ind_id

        # 财务指纹兜底
        if company.rd_ratio and company.rd_ratio > 10:
            return "technology"
        if company.npl_ratio is not None:
            return "financial"
        if company.dividend_years and company.dividend_years > 15 and company.revenue_growth and company.revenue_growth < 5:
            return "utility_energy"
        if company.revenue_growth and company.revenue_growth > 20:
            return "technology"
        if company.pb_ratio and company.pb_ratio < 0.6 and not company.rd_ratio:
            return "industrial_manufacturing"

        return "industrial_manufacturing"  # 默认兜底

    # ------------------------------------------------------------------ #
    #  市场环境识别
    # ------------------------------------------------------------------ #

    def _detect_market_env(self, market: MarketInput) -> str:
        if market.market_sentiment_score is not None and market.market_sentiment_score < 25:
            return "bear_market"
        if market.cape_ratio and market.cape_ratio > 25:
            return "bull_market_late"
        if market.cpi and market.cpi > 4:
            return "high_inflation"
        if market.risk_free_rate and market.risk_free_rate > 4:
            return "rate_rising"
        return "neutral"

    # ------------------------------------------------------------------ #
    #  特殊风险警告
    # ------------------------------------------------------------------ #

    def _generate_warnings(self, company: CompanyInput, industry_id: str) -> list:
        warnings = []

        if industry_id == "technology" and company.pb_ratio and company.pb_ratio < 1:
            warnings.append("⚠ 科技公司PB<1可能是价值陷阱，账面净资产不代表真实竞争价值")

        if industry_id == "financial" and company.npl_ratio and company.npl_ratio > 2:
            warnings.append(f"⚠ 不良贷款率{company.npl_ratio}%偏高，需仔细核查拨备覆盖率")

        if industry_id == "cyclical" and company.pe_ratio and company.pe_ratio < 8:
            warnings.append("⚠ 周期性行业低PE可能是周期高点假象，建议用均值盈利重新估值")

        if company.debt_ratio and company.debt_ratio > 70:
            warnings.append(f"⚠ 负债率{company.debt_ratio}%过高，施洛斯和卡拉曼均警示财务杠杆风险")

        if industry_id == "real_estate" and company.debt_ratio and company.debt_ratio > 75:
            warnings.append("⚠ 房地产行业高杠杆风险：关注现金短债比和预收款趋势")

        if company.peg_ratio and company.peg_ratio > 2:
            warnings.append(f"⚠ PEG={company.peg_ratio:.2f}，成长溢价过高，格雷厄姆框架建议回避")

        return warnings

    # ------------------------------------------------------------------ #
    #  竞争层路由判断
    # ------------------------------------------------------------------ #

    def should_invoke_competitive_layer(
        self, industry_id: str, analysis_stage: str = "deep_research"
    ) -> tuple:
        """
        返回 (should_invoke: bool, note: str)
        规则：深度研究阶段 且 非金融/公用事业 → 调用竞争层
        """
        if industry_id in self.COMPETITIVE_LAYER_EXCLUDED:
            return False, (
                f"{industry_id} 行业受强监管主导，五力分析适用性有限，跳过竞争层"
            )
        if analysis_stage != "deep_research":
            return False, "初步筛选阶段跳过竞争层，以定量指标快速过滤为主"
        return True, "深度研究阶段：启用竞争层（波特五力+价值链），输出将调整安全边际和持仓建议"

    # ------------------------------------------------------------------ #
    #  主分类入口
    # ------------------------------------------------------------------ #

    def classify(
        self,
        company: CompanyInput,
        market: MarketInput,
        analysis_stage: str = "deep_research",
    ) -> ClassificationResult:
        industry_id = self._detect_industry(company)
        industry_data = self.industries[industry_id]
        market_env_id = self._detect_market_env(market)
        market_env_data = self.market_envs.get(market_env_id, {})
        warnings = self._generate_warnings(company, industry_id)

        # 综合市场环境调整主框架
        primary = list(industry_data["primary_framework"])
        if market_env_id == "bear_market":
            for fw in ["证券分析", "安全边际"]:
                if fw not in primary:
                    primary.insert(0, fw)
        elif market_env_id == "bull_market_late":
            if "安全边际" not in primary:
                primary.insert(0, "安全边际")

        # 竞争层路由
        invoke_competitive, competitive_note = self.should_invoke_competitive_layer(
            industry_id, analysis_stage
        )
        if invoke_competitive:
            for fw in ["竞争战略", "竞争优势"]:
                if fw not in primary:
                    primary.insert(0, fw)

        reasoning_parts = [
            f"行业识别：{industry_data['name']}（特征：{', '.join(industry_data['characteristics'][:3])}）",
            f"市场环境：{market_env_data.get('name', '中性')}",
            f"主要分析框架：{', '.join(primary)}",
            f"竞争层：{'启用' if invoke_competitive else '跳过'} — {competitive_note}",
        ]
        if warnings:
            reasoning_parts.append(f"风险提示：{len(warnings)}项")

        return ClassificationResult(
            industry_id=industry_id,
            industry_name=industry_data["name"],
            market_environment=market_env_id,
            primary_frameworks=primary,
            secondary_frameworks=industry_data["secondary_framework"],
            avoid_frameworks=industry_data["avoid_framework"],
            key_metrics_to_check=industry_data["key_metrics"],
            valuation_methods=industry_data["valuation_methods"],
            special_warnings=warnings,
            reasoning="\n".join(reasoning_parts),
            invoke_competitive_layer=invoke_competitive,
            competitive_layer_note=competitive_note,
        )


def demo():
    classifier = ContextClassifier()

    company = CompanyInput(
        name="某科技公司",
        ticker="TECH",
        industry_hint="互联网SaaS",
        pb_ratio=8.5,
        pe_ratio=45,
        peg_ratio=0.9,
        roe=22.0,
        debt_ratio=15.0,
        revenue_growth=35.0,
        fcf_margin=18.0,
        rd_ratio=25.0,
    )
    market = MarketInput(
        cape_ratio=24.0,
        risk_free_rate=4.2,
        cpi=2.8,
        market_sentiment_score=48,
    )

    result = classifier.classify(company, market)
    print(f"行业: {result.industry_name}")
    print(f"市场环境: {result.market_environment}")
    print(f"主要框架: {result.primary_frameworks}")
    print(f"估值方法: {result.valuation_methods}")
    print(f"风险警告: {result.special_warnings}")
    print(f"\n分析逻辑:\n{result.reasoning}")


if __name__ == "__main__":
    demo()
