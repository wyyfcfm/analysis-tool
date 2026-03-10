"""
投资分析智能体 - 主入口
用法：
  # 交互模式
  python main.py

  # 快速分析（命令行参数）
  python main.py --ticker 600519 --industry 食品饮料 --pe 28 --pb 9.5 --roe 30

  # 从JSON文件批量分析
  python main.py --batch examples/batch_input.json
"""

import sys
import json
import argparse
import os
from pathlib import Path

# 将 core/ 和 tools/ 加入模块搜索路径
sys.path.insert(0, str(Path(__file__).parent / "core"))
sys.path.insert(0, str(Path(__file__).parent / "tools"))


def _load_dotenv():
    """读取 .env 文件，将变量注入当前进程环境（不覆盖已有的 shell 变量）"""
    env_file = Path(__file__).parent / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().split("#")[0].strip()  # 去掉行尾注释
        if key and key not in os.environ:          # 不覆盖已有环境变量
            os.environ[key] = val


_load_dotenv()

from context_classifier import ContextClassifier, CompanyInput, MarketInput
from conflict_resolver import ConflictResolver, InvestorProfile, CompanyContext, MarketContext
from analysis_engine import AnalysisEngine, quick_analyze
from report_generator import ReportGenerator
from data_fetcher import DataFetcher


def _get_llm_client():
    """尝试初始化LLM客户端，失败则返回None（使用规则引擎）"""
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")  # 兼容国内代理或其他OpenAI兼容接口

    if not api_key:
        return None

    try:
        from openai import OpenAI
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAI(**kwargs)
    except ImportError:
        print("提示：openai 未安装（pip install openai），将使用规则引擎模式")
        return None


def _lookup_ticker_by_name(company_name: str) -> str:
    """通过公司名称在BaoStock中搜索股票代码，返回第一个匹配的代码（如 600585）或空字符串"""
    try:
        import baostock as bs
        lg = bs.login()
        if lg.error_code != "0":
            return ""
        rs = bs.query_stock_basic(code_name=company_name)
        if rs.error_code != "0":
            bs.logout()
            return ""
        results = []
        while rs.next():
            results.append(rs.get_row_data())
        bs.logout()
        if results:
            # results[0] 格式: [code, code_name, ipoDate, outDate, type, status]
            raw_code = results[0][0]  # e.g. "sh.600585"
            return raw_code.split(".")[-1]  # 返回 "600585"
        return ""
    except Exception:
        return ""


def interactive_mode():
    """交互式命令行分析流程"""
    print("\n" + "=" * 60)
    print("  投资分析智能体  |  基于五本经典投资著作")
    print("  证券分析 · 聪明的投资者 · 安全边际 · 成长股 · 施洛斯")
    print("=" * 60 + "\n")

    fetcher = DataFetcher(tushare_token=os.getenv("TUSHARE_TOKEN", ""))

    # Step 1: 公司信息
    print("【第一步】输入公司基本信息（直接回车跳过可选项）")
    company_name = input("公司名称（必填）: ").strip() or "未命名公司"
    ticker = input("股票代码（如 600519 或 AAPL，可选，不填将自动搜索）: ").strip()
    industry_hint = input("行业描述（如 食品饮料/科技/银行，可选）: ").strip()

    # 未填代码时，尝试按名称自动搜索
    if not ticker and company_name and company_name != "未命名公司":
        print(f"\n⏳ 未填股票代码，正在用公司名称搜索：{company_name} ...")
        found = _lookup_ticker_by_name(company_name)
        if found:
            ticker = found
            print(f"  ✅ 自动匹配到股票代码：{ticker}")
        else:
            print("  ⚠ 未能自动匹配，请手动输入股票代码以获取财务数据")

    # Step 2: 尝试自动获取数据
    fetched = None
    if ticker:
        print(f"\n⏳ 尝试自动获取 {ticker} 的财务数据...")
        fetched = fetcher.fetch_company(ticker)
        if fetched.error:
            print(f"  ⚠ {fetched.error}")
            fetched = None
        else:
            print(f"  ✅ 数据来源：{fetched.source}")
            print(f"  PE={fetched.pe_ratio}  PB={fetched.pb_ratio}  ROE={fetched.roe}%  负债率={fetched.debt_ratio}%")

    # Step 3: 手动补充/覆盖财务指标
    print("\n【第二步】财务指标（已自动填充的可直接回车跳过，输入新值则覆盖）")

    def ask_float(prompt, default=None):
        default_hint = f"[当前:{default}]" if default is not None else "[可选]"
        val = input(f"{prompt} {default_hint}: ").strip()
        if val:
            try:
                return float(val)
            except ValueError:
                return default
        return default

    pb = ask_float("市净率(PB)", fetched.pb_ratio if fetched else None)
    pe = ask_float("市盈率(PE)", fetched.pe_ratio if fetched else None)
    peg = ask_float("PEG", fetched.peg_ratio if fetched else None)
    roe = ask_float("ROE(%)", fetched.roe if fetched else None)
    debt_ratio = ask_float("负债率(%)", fetched.debt_ratio if fetched else None)
    revenue_growth = ask_float("近3年营收CAGR(%)", fetched.revenue_growth if fetched else None)
    rd_ratio = ask_float("研发/收入比(%, 科技行业填)", fetched.rd_ratio if fetched else None)
    npl_ratio = ask_float("不良贷款率(%, 银行填)", fetched.npl_ratio if fetched else None)

    # Step 4: 市场宏观
    print("\n【第三步】宏观市场数据（可选，跳过则使用中性假设）")
    auto_market = input("自动获取A股宏观数据？(y/n，默认n): ").strip().lower()
    market_data = {}
    if auto_market == "y":
        print("⏳ 获取中...")
        market_data = fetcher.fetch_market_context("CN")
        print(f"  CAPE={market_data.get('cape_ratio')}  十年期国债={market_data.get('risk_free_rate')}%  CPI={market_data.get('cpi')}%")

    cape = ask_float("整体市场席勒PE(CAPE)", market_data.get("cape_ratio"))
    rate = ask_float("十年期国债收益率(%)", market_data.get("risk_free_rate"))
    cpi = ask_float("CPI通胀率(%)", market_data.get("cpi"))
    sentiment = ask_float("市场情绪指数(0-100，50=中性)", market_data.get("market_sentiment_score", 50))

    # Step 5: 投资者画像
    print("\n【第四步】你的投资者画像")
    investor_type_raw = input("投资者类型 [1=专业机构 2=普通个人，默认2]: ").strip()
    investor_type = "professional" if investor_type_raw == "1" else "ordinary"
    time_raw = input("研究时间 [1=充足 2=有限，默认2]: ").strip()
    time_availability = "sufficient" if time_raw == "1" else "limited"

    question = input("\n【第五步】你的具体问题（直接回车则做完整分析）: ").strip()

    # Step 6: 执行分析
    print("\n⏳ 分析中...\n")
    llm_client = _get_llm_client()
    if llm_client:
        print("  模式：LLM深度分析（需要API Key）")
    else:
        print("  模式：规则引擎分析（如需LLM，设置 OPENAI_API_KEY 环境变量）")

    result = quick_analyze(
        company_name=company_name,
        industry_hint=industry_hint,
        ticker=ticker,
        pb=pb, pe=pe, peg=peg, roe=roe,
        debt_ratio=debt_ratio,
        revenue_growth=revenue_growth,
        rd_ratio=rd_ratio,
        npl_ratio=npl_ratio,
        cape=cape, rate=rate, cpi=cpi, sentiment=sentiment,
        investor_type=investor_type,
        time_availability=time_availability,
        llm_client=llm_client,
        question=question,
    )

    # Step 7: 生成报告，把所有输入数据写入供核查
    source_label = fetched.source if fetched else "手动输入"
    fetched_vals = {
        "_data_source": source_label,
        "_macro_source": "tushare/akshare" if (cape or rate or cpi) else "未获取",
    }
    pairs = [
        ("PE（市盈率）",         pe,           "倍"),
        ("PB（市净率）",         pb,           "倍"),
        ("PEG",                  peg,          ""),
        ("ROE（净资产收益率）",  roe,          "%"),
        ("资产负债率",            debt_ratio,   "%"),
        ("营收增速（3年CAGR）",  revenue_growth, "%"),
        ("毛利率",               fetched.gross_margin if fetched else None, "%"),
        ("净利率",               fetched.net_margin if fetched else None,   "%"),
        ("EPS增速（3年CAGR）",   fetched.eps_growth if fetched else None,   "%"),
        ("股息率",               fetched.dividend_yield if fetched else None, "%"),
        ("连续分红年数",          fetched.dividend_years if fetched else None, "年"),
        ("研发/收入比",           rd_ratio,     "%"),
    ]
    for label, val, unit in pairs:
        if val is not None:
            fetched_vals[label] = f"{val}{unit}"
    if cape:    fetched_vals["上证整体PE（CAPE）"] = f"{cape}"
    if rate:    fetched_vals["十年期国债收益率"]   = f"{rate}%"
    if cpi:     fetched_vals["CPI通胀率"]          = f"{cpi}%"

    gen = ReportGenerator()
    report = gen.generate(result, score=result.get("score"), save=True, fetched_values=fetched_vals)
    print("\n" + "=" * 60)
    print(report)
    print("=" * 60)


def cli_mode(args):
    """
    命令行参数模式。
    提供 --ticker 时自动从 Tushare/AKShare 获取所有财务指标；
    手动传入的参数会覆盖自动获取的值。
    """
    fetcher = DataFetcher(tushare_token=os.getenv("TUSHARE_TOKEN", ""))
    fetched = None
    market_ctx = {}

    # ── 自动获取公司财务数据 ──
    if args.ticker:
        print(f"\n⏳ 自动获取 {args.ticker} 的财务数据...")
        fetched = fetcher.fetch_company(args.ticker)
        if fetched.error:
            print(f"  ⚠ {fetched.error}（将使用手动传入参数）")
            fetched = None
        else:
            print(f"  ✅ 数据来源：{fetched.source} | {fetched.name}")
            items = {
                "PE": fetched.pe_ratio, "PB": fetched.pb_ratio,
                "ROE": f"{fetched.roe}%" if fetched.roe else None,
                "负债率": f"{fetched.debt_ratio}%" if fetched.debt_ratio else None,
                "营收增速": f"{fetched.revenue_growth}%" if fetched.revenue_growth else None,
                "PEG": fetched.peg_ratio,
            }
            summary = "  |  ".join(f"{k}={v}" for k, v in items.items() if v is not None)
            if summary:
                print(f"  {summary}")

    # ── 自动获取宏观数据 ──
    print("⏳ 获取宏观市场数据...")
    market_ctx = fetcher.fetch_market_context("CN")
    macro_summary = "  |  ".join(
        f"{k}={v}" for k, v in {
            "上证PE": market_ctx.get("cape_ratio"),
            "国债收益率": f"{market_ctx.get('risk_free_rate')}%" if market_ctx.get("risk_free_rate") else None,
            "CPI": f"{market_ctx.get('cpi')}%" if market_ctx.get("cpi") else None,
        }.items() if v is not None
    )
    if macro_summary:
        print(f"  {macro_summary}")

    # ── 手动参数覆盖自动获取（以手动传入为准）──
    def _pick(manual, auto):
        return manual if manual is not None else auto

    company_name = args.name or (fetched.name if fetched else args.ticker or "未命名")
    industry_hint = args.industry or (fetched.industry if fetched else "")

    pb   = _pick(args.pb,     fetched.pb_ratio if fetched else None)
    pe   = _pick(args.pe,     fetched.pe_ratio if fetched else None)
    peg  = _pick(args.peg,    fetched.peg_ratio if fetched else None)
    roe  = _pick(args.roe,    fetched.roe if fetched else None)
    debt = _pick(args.debt,   fetched.debt_ratio if fetched else None)
    growth = _pick(args.growth, fetched.revenue_growth if fetched else None)
    cape = _pick(args.cape,   market_ctx.get("cape_ratio"))
    rate = _pick(args.rate,   market_ctx.get("risk_free_rate"))
    cpi  = _pick(args.cpi,    market_ctx.get("cpi"))

    # ── 执行分析 ──
    llm_client = _get_llm_client()
    if llm_client:
        print("  模式：LLM深度分析")
    else:
        print("  模式：规则引擎分析（如需LLM，设置 OPENAI_API_KEY 环境变量）")

    result = quick_analyze(
        company_name=company_name,
        industry_hint=industry_hint,
        ticker=args.ticker or "",
        pb=pb, pe=pe, peg=peg, roe=roe,
        debt_ratio=debt,
        revenue_growth=growth,
        rd_ratio=fetched.rd_ratio if fetched else None,
        npl_ratio=fetched.npl_ratio if fetched else None,
        cape=cape, rate=rate, cpi=cpi,
        investor_type=args.investor_type,
        time_availability=args.time,
        llm_client=llm_client,
        question=args.question or "",
    )

    # ── 构建完整的"已获取数据"字典，供报告显示 ──
    source_label = fetched.source if fetched else "手动输入"
    fetched_vals = {
        "_data_source": source_label,
        "_macro_source": "tushare/akshare" if (cape or rate or cpi) else "未获取",
    }
    # 公司财务指标
    field_labels = [
        ("pe_ratio",       "PE（市盈率）",         pe,     "",     "倍"),
        ("pb_ratio",       "PB（市净率）",         pb,     "",     "倍"),
        ("peg_ratio",      "PEG",                  peg,    "",     ""),
        ("roe",            "ROE（净资产收益率）",   roe,    "",     "%"),
        ("debt_ratio",     "资产负债率",            debt,   "",     "%"),
        ("revenue_growth", "营收增速（3年CAGR）",  growth, "",     "%"),
        ("gross_margin",   "毛利率",               fetched.gross_margin if fetched else None,  "", "%"),
        ("net_margin",     "净利率",               fetched.net_margin if fetched else None,    "", "%"),
        ("eps_growth",     "EPS增速（3年CAGR）",   fetched.eps_growth if fetched else None,    "", "%"),
        ("dividend_yield", "股息率",               fetched.dividend_yield if fetched else None,"", "%"),
        ("dividend_years", "连续分红年数",          fetched.dividend_years if fetched else None,"", "年"),
        ("rd_ratio",       "研发/收入比",           fetched.rd_ratio if fetched else None,      "", "%"),
    ]
    for _, label, val, _, unit in field_labels:
        if val is not None:
            fetched_vals[label] = f"{val}{unit}"
    # 宏观数据
    if cape:    fetched_vals["上证整体PE（CAPE）"] = f"{cape}"
    if rate:    fetched_vals["十年期国债收益率"]   = f"{rate}%"
    if cpi:     fetched_vals["CPI通胀率"]          = f"{cpi}%"

    gen = ReportGenerator()
    report = gen.generate(result, score=result.get("score"), save=True, fetched_values=fetched_vals)
    print("\n" + "=" * 60)
    print(report)
    print("=" * 60)


def batch_mode(batch_file: str):
    """批量分析模式"""
    with open(batch_file, "r", encoding="utf-8") as f:
        batch = json.load(f)

    llm_client = _get_llm_client()
    gen = ReportGenerator()

    for item in batch.get("companies", []):
        print(f"\n▶ 分析：{item.get('name', item.get('ticker', '?'))}")
        result = quick_analyze(llm_client=llm_client, **item)
        gen.generate(result, save=True)


def main():
    parser = argparse.ArgumentParser(description="投资分析智能体")
    parser.add_argument("--ticker", type=str, help="股票代码")
    parser.add_argument("--name", type=str, help="公司名称")
    parser.add_argument("--industry", type=str, help="行业描述")
    parser.add_argument("--pe", type=float, help="市盈率")
    parser.add_argument("--pb", type=float, help="市净率")
    parser.add_argument("--peg", type=float, help="PEG比率")
    parser.add_argument("--roe", type=float, help="ROE(%)")
    parser.add_argument("--debt", type=float, help="负债率(%)")
    parser.add_argument("--growth", type=float, help="营收增速(%)")
    parser.add_argument("--cape", type=float, help="市场CAPE")
    parser.add_argument("--rate", type=float, help="十年期国债收益率(%)")
    parser.add_argument("--cpi", type=float, help="通胀率(%)")
    parser.add_argument("--investor-type", default="ordinary", choices=["ordinary", "professional"])
    parser.add_argument("--time", default="limited", choices=["limited", "sufficient"])
    parser.add_argument("--question", type=str, help="具体分析问题")
    parser.add_argument("--batch", type=str, help="批量分析JSON文件路径")

    args = parser.parse_args()

    if args.batch:
        batch_mode(args.batch)
    elif args.ticker or args.name:
        cli_mode(args)
    else:
        interactive_mode()


if __name__ == "__main__":
    main()
