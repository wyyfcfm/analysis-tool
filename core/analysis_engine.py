"""
主分析引擎（v2：集成竞争层）
分析流水线：情境分类 → [竞争层] → 跨层合成 → 冲突调和 → LLM/规则输出
LLM调用层（OpenAI/兼容接口），实际使用时替换为你的API Key。
"""

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from context_classifier import ContextClassifier, CompanyInput, MarketInput
from conflict_resolver import ConflictResolver, InvestorProfile, CompanyContext, MarketContext
from competitive_analyzer import CompetitiveAnalyzer, CompetitiveInput, build_competitive_input
from cross_layer_synthesizer import CrossLayerSynthesizer

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
KB_DIR = Path(__file__).parent.parent / "knowledge_base"


def _load_system_prompt() -> str:
    with open(PROMPTS_DIR / "system_prompt.md", "r", encoding="utf-8") as f:
        return f.read()


def _load_books_summary() -> str:
    """将知识库精简为prompt可用的摘要"""
    with open(KB_DIR / "books.json", "r", encoding="utf-8") as f:
        books_data = json.load(f)

    summary_lines = []
    for book in books_data["books"]:
        principles = "\n".join(
            f"  - [{p['id']}] {p['name']}：{p['description'][:60]}..."
            for p in book["key_principles"]
        )
        summary_lines.append(
            f"【{book['title']}】学派：{book['school']}\n"
            f"核心哲学：{book['core_philosophy']}\n"
            f"关键原则：\n{principles}"
        )
    return "\n\n".join(summary_lines)


class AnalysisEngine:
    def __init__(self, llm_client=None):
        """
        llm_client: 兼容OpenAI SDK的客户端实例。
        若为None则使用本地规则引擎输出（不调用LLM）。
        """
        self.llm_client = llm_client
        self.classifier = ContextClassifier()
        self.resolver = ConflictResolver()
        self.comp_analyzer = CompetitiveAnalyzer()
        self.synthesizer = CrossLayerSynthesizer()
        self.system_prompt = _load_system_prompt()
        self.books_summary = _load_books_summary()

    # ------------------------------------------------------------------ #
    #  核心分析方法
    # ------------------------------------------------------------------ #

    def analyze(
        self,
        company_input: CompanyInput,
        market_input: MarketInput,
        investor_profile: InvestorProfile,
        competitive_input: Optional[CompetitiveInput] = None,
        user_question: str = "",
        opportunity_count: int = 10,
        analysis_stage: str = "deep_research",
    ) -> dict:
        """
        完整分析流水线（v2）：
        1. 情境分类（含竞争层路由判断）
        2. [竞争层] 波特五力+价值链分析（如触发）
        3. [跨层合成] 将竞争结论翻译为投资参数
        4. 冲突调和（使用竞争层输出的 moat_width/company_quality）
        5. 构建LLM prompt
        6. 调用LLM（或返回规则结果）
        7. 返回结构化报告
        """
        # Step 1: 情境分类
        classification = self.classifier.classify(
            company_input, market_input, analysis_stage
        )

        # Step 2 & 3: 竞争层 + 跨层合成
        synthesis = None
        competitive_result = None
        if classification.invoke_competitive_layer:
            # 如果没有提供竞争输入，用公司财务信号自动推断
            if competitive_input is None:
                competitive_input = build_competitive_input(
                    gross_margin_vs_industry=company_input.gross_margin_vs_industry,
                    market_share_trend=company_input.market_share_trend,
                    top5_customer_pct=company_input.top5_customer_pct,
                    top5_supplier_pct=company_input.top5_supplier_pct,
                    new_competitor_count_5y=company_input.new_competitor_count_5y,
                    industry_cr5=company_input.industry_cr5,
                )
            competitive_result = self.comp_analyzer.analyze(
                competitive_input, classification.industry_id
            )
            market_sentiment = (
                "panic" if (market_input.market_sentiment_score or 50) < 25
                else "euphoria" if (market_input.market_sentiment_score or 50) > 75
                else "neutral"
            )
            synthesis = self.synthesizer.synthesize(
                competitive_result,
                market_cape=market_input.cape_ratio,
                market_sentiment=market_sentiment,
                analysis_stage=analysis_stage,
            )

        # Step 4: 构建冲突调和上下文（使用竞争层输出）
        moat_width = synthesis.moat_width if synthesis else "unknown"
        company_quality = synthesis.company_quality if synthesis else "ordinary"

        company_ctx = CompanyContext(
            industry=classification.industry_id,
            peg_ratio=company_input.peg_ratio,
            moat_width=moat_width,
            company_quality=company_quality,
            analysis_stage=analysis_stage,
            price_to_iv=None,
        )
        rate = market_input.risk_free_rate or 0
        market_ctx = MarketContext(
            cape_ratio=market_input.cape_ratio,
            rate_environment="rising" if rate > 4 else "neutral",
            inflation="high" if (market_input.cpi or 0) > 4 else "normal",
            market_sentiment="panic" if (market_input.market_sentiment_score or 50) < 25 else "neutral",
        )
        conflict_resolutions = self.resolver.resolve_all(
            investor_profile, company_ctx, market_ctx, opportunity_count
        )

        # Step 5: 构建分析上下文
        analysis_context = self._build_analysis_context(
            company_input, market_input, classification, conflict_resolutions,
            synthesis, competitive_result
        )

        # Step 6: LLM 调用 or 规则输出
        rule_score, bull_signals, bear_signals = self._compute_score(
            company_input, synthesis
        )
        if self.llm_client:
            llm_response = self._call_llm(analysis_context, user_question)
            analysis_text = llm_response
        else:
            analysis_text, rule_score, bull_signals, bear_signals = self._rule_based_summary(
                company_input, classification, conflict_resolutions, synthesis
            )

        # Step 7: 组装返回值
        result = {
            "company": company_input.name,
            "ticker": company_input.ticker,
            "score": rule_score,
            "bull_signals": bull_signals,
            "bear_signals": bear_signals,
            "classification": {
                "industry": classification.industry_name,
                "industry_name": classification.industry_name,
                "market_env": classification.market_environment,
                "primary_frameworks": classification.primary_frameworks,
                "avoid_frameworks": classification.avoid_frameworks,
                "warnings": classification.special_warnings,
                "competitive_layer_invoked": classification.invoke_competitive_layer,
            },
            "conflict_resolutions": conflict_resolutions,
            "analysis": analysis_text,
            "key_metrics_to_check": classification.key_metrics_to_check,
            "valuation_methods": classification.valuation_methods,
        }

        if synthesis:
            result["competitive_analysis"] = {
                "five_forces_total": competitive_result.five_forces_total,
                "industry_attractiveness": competitive_result.industry_attractiveness,
                "generic_strategy": competitive_result.generic_strategy,
                "moat_width": synthesis.moat_width,
                "moat_type": synthesis.moat_type,
                "pricing_power": synthesis.pricing_power,
                "adjusted_safety_margin": synthesis.adjusted_safety_margin,
                "adjusted_terminal_growth": synthesis.adjusted_terminal_growth,
                "holding_period_bias": synthesis.holding_period_bias,
                "scuttlebutt_focus": synthesis.fisher_scuttlebutt_focus,
                "key_risk": synthesis.key_risk_from_competition,
                "cross_layer_conflicts": synthesis.cross_layer_conflicts,
                "framework_applicability": {
                    "fisher": synthesis.fisher_applicability,
                    "graham": synthesis.graham_applicability,
                    "klarman": synthesis.klarman_applicability,
                    "schloss": synthesis.schloss_applicability,
                },
                "synthesis_reasoning": synthesis.synthesis_reasoning,
                "warnings": synthesis.competitive_warnings,
                "confidence": competitive_result.confidence,
            }

        return result

    def _build_analysis_context(
        self, company, market, classification, conflicts,
        synthesis=None, competitive_result=None
    ) -> str:
        """构建传递给LLM的完整上下文字符串"""
        company_data = {k: v for k, v in asdict(company).items() if v is not None}
        market_data = {k: v for k, v in asdict(market).items() if v is not None}

        competitive_section = ""
        if synthesis and competitive_result:
            competitive_section = f"""
### 竞争层分析结论（波特框架，置信度：{competitive_result.confidence}）
{synthesis.synthesis_reasoning}

**Scuttlebutt调研重点（费雪框架）：**
{chr(10).join('- ' + f for f in synthesis.fisher_scuttlebutt_focus)}

**主要竞争风险：** {synthesis.key_risk_from_competition}

**框架适用性调整：**
- 费雪(成长层)：{synthesis.fisher_applicability}  |  格雷厄姆(财务层)：{synthesis.graham_applicability}
- 卡拉曼(决策层)：{synthesis.klarman_applicability}  |  施洛斯(财务层)：{synthesis.schloss_applicability}
"""
            if synthesis.cross_layer_conflicts:
                competitive_section += "\n**跨层冲突：**\n"
                for c in synthesis.cross_layer_conflicts:
                    competitive_section += f"- [{c['type']}] {c['description']}\n  → {c['recommendation']}\n"
            if synthesis.competitive_warnings:
                competitive_section += "\n**竞争层警告：**\n"
                for w in synthesis.competitive_warnings:
                    competitive_section += f"- {w}\n"

        return f"""
## 知识库摘要
{self.books_summary}

## 当前分析任务

### 公司信息
{json.dumps(company_data, ensure_ascii=False, indent=2)}

### 市场环境
{json.dumps(market_data, ensure_ascii=False, indent=2)}

### 情境分类结论
- 行业：{classification.industry_name}
- 市场环境：{classification.market_environment}
- 主要分析框架：{', '.join(classification.primary_frameworks)}
- 规避框架：{', '.join(classification.avoid_frameworks) if classification.avoid_frameworks else '无'}
- 推荐估值方法：{', '.join(classification.valuation_methods)}
- 风险警告：{'; '.join(classification.special_warnings) if classification.special_warnings else '无'}
{competitive_section}
### 冲突调和建议（已融入竞争层参数）
{json.dumps(conflicts, ensure_ascii=False, indent=2)}
"""

    def _call_llm(self, context: str, user_question: str) -> str:
        """调用LLM生成分析报告"""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": f"{context}\n\n## 用户问题\n{user_question or '请对该公司进行综合投资分析'}",
            },
        ]
        response = self.llm_client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "gpt-4o"),
            messages=messages,
            temperature=0.3,  # 低温度保证分析一致性
            max_tokens=3000,
        )
        return response.choices[0].message.content

    def _compute_score(
        self, company: CompanyInput, synthesis=None
    ) -> tuple:
        """
        规则引擎评分（0-10 分）。
        返回 (score, bull_signals, bear_signals)
        """
        score = 0.0
        possible = 0.0
        bulls, bears = [], []

        # PE 评分（最多 2 分）
        if company.pe_ratio is not None:
            possible += 2
            pe = company.pe_ratio
            if pe <= 0:
                bears.append(f"PE={pe:.1f}（亏损或负值，警惕）")
            elif pe < 10:
                score += 2; bulls.append(f"PE={pe:.1f}，低估区域")
            elif pe < 20:
                score += 1.5; bulls.append(f"PE={pe:.1f}，估值偏低")
            elif pe < 30:
                score += 1
            elif pe < 40:
                score += 0.5; bears.append(f"PE={pe:.1f}，估值偏贵")
            else:
                bears.append(f"PE={pe:.1f}，高估区域，需极高成长性支撑")

        # PB 评分（最多 2 分）
        if company.pb_ratio is not None:
            possible += 2
            pb = company.pb_ratio
            if pb < 1:
                score += 2; bulls.append(f"PB={pb:.2f}，低于净资产（格雷厄姆偏好）")
            elif pb < 1.5:
                score += 1.5; bulls.append(f"PB={pb:.2f}，接近净资产")
            elif pb < 3:
                score += 1
            elif pb < 5:
                score += 0.5; bears.append(f"PB={pb:.2f}，较高，依赖护城河支撑")
            else:
                bears.append(f"PB={pb:.2f}，极高，安全边际薄")

        # ROE 评分（最多 2 分）
        if company.roe is not None:
            possible += 2
            roe = company.roe
            if roe > 25:
                score += 2; bulls.append(f"ROE={roe:.1f}%，优秀（费雪/巴菲特标准）")
            elif roe > 15:
                score += 1.5; bulls.append(f"ROE={roe:.1f}%，良好")
            elif roe > 10:
                score += 1
            elif roe > 0:
                score += 0.3; bears.append(f"ROE={roe:.1f}%，资本回报率偏低")
            else:
                bears.append(f"ROE={roe:.1f}%，资本侵蚀，需深究原因")

        # 负债率（最多 1.5 分）
        if company.debt_ratio is not None:
            possible += 1.5
            dr = company.debt_ratio
            if dr < 30:
                score += 1.5; bulls.append(f"负债率={dr:.1f}%，财务稳健")
            elif dr < 50:
                score += 1
            elif dr < 70:
                score += 0.5; bears.append(f"负债率={dr:.1f}%，偏高，关注偿债能力")
            else:
                bears.append(f"负债率={dr:.1f}%，高负债，经济下行时风险大")

        # 营收增速（最多 1.5 分）
        if company.revenue_growth is not None:
            possible += 1.5
            g = company.revenue_growth
            if g > 20:
                score += 1.5; bulls.append(f"营收增速={g:.1f}%，高成长")
            elif g > 10:
                score += 1; bulls.append(f"营收增速={g:.1f}%，稳健成长")
            elif g > 0:
                score += 0.5
            else:
                bears.append(f"营收增速={g:.1f}%，收入收缩，需验证是否一次性")

        # PEG 评分（最多 1 分）
        if company.peg_ratio is not None:
            possible += 1
            peg = company.peg_ratio
            if peg < 0.5:
                score += 1; bulls.append(f"PEG={peg:.2f}，成长被严重低估")
            elif peg < 1:
                score += 0.8; bulls.append(f"PEG={peg:.2f}，成长相对低估")
            elif peg < 1.5:
                score += 0.4
            else:
                bears.append(f"PEG={peg:.2f}，为成长支付了过多溢价")

        # 护城河（最多 1 分，来自竞争层）
        if synthesis:
            possible += 1
            if synthesis.moat_width == "wide":
                score += 1; bulls.append("护城河宽，竞争优势持久")
            elif synthesis.moat_width == "narrow":
                score += 0.5
            else:
                bears.append("护城河不明确，竞争壁垒存疑")

        normalized = round((score / possible) * 10, 1) if possible > 0 else 5.0
        return normalized, bulls, bears

    def _rule_based_summary(
        self, company: CompanyInput, classification, conflicts: dict, synthesis=None
    ) -> str:
        """不调用LLM时的规则引擎摘要（投资结论优先输出）"""
        score, bulls, bears = self._compute_score(company, synthesis)

        # 评分映射买卖建议
        if score >= 8:
            advice = "强烈买入"
        elif score >= 6.5:
            advice = "买入"
        elif score >= 5:
            advice = "观望/小仓试探"
        elif score >= 3:
            advice = "回避"
        else:
            advice = "强烈回避"

        lines = [
            f"## 综合结论",
            f"**投资建议：{advice}**（规则评分 {score}/10）",
            f"",
        ]

        if bulls:
            lines.append("**支撑买入的信号：**")
            for b in bulls:
                lines.append(f"- ✅ {b}")
        if bears:
            lines.append("**需要警惕的信号：**")
            for b in bears:
                lines.append(f"- ⚠️ {b}")

        # 安全边际 & 持仓建议
        if synthesis:
            req_margin = synthesis.adjusted_safety_margin
            lines.append(f"")
            lines.append(f"**安全边际要求：{req_margin:.0%}**（若当前价格距内在价值折扣不足此数，建议等待）")
            lines.append(f"护城河：{synthesis.moat_width}（{synthesis.moat_type}）｜ 定价权：{synthesis.pricing_power}｜ 持仓周期：{synthesis.holding_period_bias}")
            lines.append(f"主要竞争风险：{synthesis.key_risk_from_competition}")

        # 分析方法论（从主要输出降为说明性内容）
        lines.append(f"")
        lines.append(f"---")
        lines.append(f"")
        lines.append(f"## 方法论依据（多框架综合）")
        lines.append(f"适用框架：{', '.join(classification.primary_frameworks)}")
        lines.append(f"行业：{classification.industry_name} ｜ 市场环境：{classification.market_environment}")

        # 关键冲突点（仅保留最重要的建议，不展开书籍辩论）
        important_keys = ["valuation_approach", "sell_decision", "cash_management"]
        key_labels = {
            "valuation_approach": "估值方法",
            "sell_decision": "卖出纪律",
            "cash_management": "仓位管理",
        }
        for key in important_keys:
            if key in conflicts:
                res = conflicts[key]
                label = key_labels.get(key, key)
                lines.append(f"- {label}：{res.get('recommendation', '')}（{res.get('reasoning', '')[:50]}）")

        if synthesis and synthesis.competitive_warnings:
            lines.append(f"")
            lines.append(f"**竞争层警告：**")
            for w in synthesis.competitive_warnings:
                lines.append(f"- {w}")

        lines.append(f"")
        lines.append(f"## 待核查指标")
        for metric in classification.key_metrics_to_check:
            lines.append(f"- {metric}")

        # 规则引擎模式下不输出重复的"深度分析"文本
        # 各章节内容已由 report_generator 直接从结构化数据渲染
        return "", score, bulls, bears


# ------------------------------------------------------------------ #
#  便捷入口函数
# ------------------------------------------------------------------ #

def quick_analyze(
    company_name: str,
    industry_hint: str = "",
    ticker: str = "",
    pb: float = None,
    pe: float = None,
    peg: float = None,
    roe: float = None,
    debt_ratio: float = None,
    revenue_growth: float = None,
    rd_ratio: float = None,
    npl_ratio: float = None,
    cape: float = None,
    rate: float = None,
    cpi: float = None,
    sentiment: float = None,
    investor_type: str = "ordinary",
    time_availability: str = "limited",
    # 竞争层参数（全部可选，不填则自动推断）
    five_forces_rivalry: float = None,
    five_forces_new_entrants: float = None,
    five_forces_substitutes: float = None,
    five_forces_buyer_power: float = None,
    five_forces_supplier_power: float = None,
    generic_strategy: str = None,
    moat_brand_channel: bool = False,
    moat_technology: bool = False,
    moat_scale_cost: bool = False,
    moat_switching_cost: bool = False,
    moat_network_effect: bool = False,
    gross_margin_vs_industry: str = None,
    market_share_trend: str = None,
    top5_customer_pct: float = None,
    top5_supplier_pct: float = None,
    analysis_stage: str = "deep_research",
    llm_client=None,
    question: str = "",
) -> dict:
    """
    快速分析入口，适合命令行和脚本调用。
    所有财务指标均可选填，越多结果越准确。
    竞争层参数（five_forces_*/moat_*/generic_strategy）可选，不填则从财务信号自动推断。
    """
    company = CompanyInput(
        name=company_name,
        ticker=ticker or None,
        industry_hint=industry_hint,
        pb_ratio=pb,
        pe_ratio=pe,
        peg_ratio=peg,
        roe=roe,
        debt_ratio=debt_ratio,
        revenue_growth=revenue_growth,
        rd_ratio=rd_ratio,
        npl_ratio=npl_ratio,
        gross_margin_vs_industry=gross_margin_vs_industry,
        market_share_trend=market_share_trend,
        top5_customer_pct=top5_customer_pct,
        top5_supplier_pct=top5_supplier_pct,
    )
    market = MarketInput(
        cape_ratio=cape,
        risk_free_rate=rate,
        cpi=cpi,
        market_sentiment_score=sentiment,
    )
    investor = InvestorProfile(
        investor_type=investor_type,
        time_availability=time_availability,
        goal="absolute_return",
        risk_tolerance="medium",
    )

    # 构建竞争输入（如有手动评分）
    has_competitive = any([
        five_forces_rivalry, five_forces_new_entrants, five_forces_substitutes,
        five_forces_buyer_power, five_forces_supplier_power,
        generic_strategy, moat_brand_channel, moat_technology,
        moat_scale_cost, moat_switching_cost, moat_network_effect,
    ])
    competitive_input = None
    if has_competitive:
        competitive_input = build_competitive_input(
            rivalry=five_forces_rivalry,
            new_entrants=five_forces_new_entrants,
            substitutes=five_forces_substitutes,
            buyer_power=five_forces_buyer_power,
            supplier_power=five_forces_supplier_power,
            generic_strategy=generic_strategy,
            brand_channel=moat_brand_channel,
            technology_rd=moat_technology,
            scale_cost=moat_scale_cost,
            service_lock_in=moat_switching_cost,
            network_effect=moat_network_effect,
            gross_margin_vs_industry=gross_margin_vs_industry,
            market_share_trend=market_share_trend,
            top5_customer_pct=top5_customer_pct,
            top5_supplier_pct=top5_supplier_pct,
        )

    engine = AnalysisEngine(llm_client=llm_client)
    return engine.analyze(
        company, market, investor,
        competitive_input=competitive_input,
        user_question=question,
        analysis_stage=analysis_stage,
    )


def demo():
    result = quick_analyze(
        company_name="某消费品龙头",
        industry_hint="食品饮料",
        ticker="A600XXX",
        pb=4.2,
        pe=28,
        peg=1.1,
        roe=28.0,
        debt_ratio=22.0,
        revenue_growth=12.0,
        cape=22.0,
        rate=2.8,
        cpi=2.2,
        sentiment=52,
        investor_type="ordinary",
        time_availability="limited",
        question="这只股票现在值得买入吗？",
    )

    print(json.dumps(
        {k: v for k, v in result.items() if k != "analysis"},
        ensure_ascii=False, indent=2
    ))
    print("\n=== 分析报告 ===")
    print(result["analysis"])


if __name__ == "__main__":
    demo()
