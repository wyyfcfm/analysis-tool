"""
外部数据工具集成层
封装各数据源的调用，统一返回分析引擎所需的财务指标格式。

数据源优先级（A股）：
  1. Tushare Pro（有Token则优先，数据最完整，无代理依赖）
  2. AKShare（免费，需直连国内网络）
  3. yfinance（美股/港股）
  4. 返回空值（引擎降级为手动输入）

使用前安装：
  pip install openai akshare yfinance tushare requests
"""

import os
import json
from datetime import datetime, timedelta
from typing import Optional
from dataclasses import dataclass


@dataclass
class FetchedFinancials:
    """统一格式的财务数据输出"""
    name: str
    ticker: str
    source: str

    # 估值指标
    pb_ratio: Optional[float] = None
    pe_ratio: Optional[float] = None
    peg_ratio: Optional[float] = None

    # 盈利能力
    roe: Optional[float] = None           # %
    net_margin: Optional[float] = None    # %
    fcf_margin: Optional[float] = None    # %
    gross_margin: Optional[float] = None  # %

    # 成长性
    revenue_growth: Optional[float] = None  # 近3年CAGR %
    eps_growth: Optional[float] = None      # 近3年EPS CAGR %

    # 财务健康
    debt_ratio: Optional[float] = None    # 负债/总资产 %
    current_ratio: Optional[float] = None
    interest_coverage: Optional[float] = None

    # 股息
    dividend_yield: Optional[float] = None  # %
    dividend_years: Optional[int] = None    # 连续分红年数

    # 行业特殊
    npl_ratio: Optional[float] = None      # 银行不良贷款率 %
    rd_ratio: Optional[float] = None       # 研发/收入 %

    # 市场宏观（fetch_market_context 填入）
    market_cape: Optional[float] = None
    risk_free_rate: Optional[float] = None
    cpi: Optional[float] = None
    market_sentiment_score: Optional[float] = None

    # 公司基础
    industry: Optional[str] = None         # 行业描述

    error: Optional[str] = None


class DataFetcher:
    def __init__(self, tushare_token: str = ""):
        self.tushare_token = tushare_token or os.getenv("TUSHARE_TOKEN", "")
        self._ts_pro = None

    # ------------------------------------------------------------------ #
    #  市场识别
    # ------------------------------------------------------------------ #

    def _detect_market(self, ticker: str) -> str:
        t = ticker.upper().replace(" ", "")
        if t.endswith(".HK") or (t.isdigit() and len(t) == 4):
            return "HK"
        if t.isdigit() or t.endswith(".SH") or t.endswith(".SZ"):
            return "A"
        return "US"

    def _to_ts_code(self, ticker: str) -> str:
        """将纯数字代码转为 Tushare ts_code 格式，如 600519 → 600519.SH"""
        code = ticker.replace(".SH", "").replace(".SZ", "").strip().zfill(6)
        if code.startswith(("0", "2", "3")):
            return code + ".SZ"
        return code + ".SH"   # 6xxxxx 和 688xxx 均为 SH

    # ------------------------------------------------------------------ #
    #  Tushare Pro（主数据源，A股）
    # ------------------------------------------------------------------ #

    def _get_ts_pro(self):
        if self._ts_pro is not None:
            return self._ts_pro
        if not self.tushare_token:
            return None
        try:
            import tushare as ts
            pro = ts.pro_api(self.tushare_token)
            self._ts_pro = pro
            return pro
        except ImportError:
            return None

    def _fetch_tushare_a(self, ticker: str) -> FetchedFinancials:
        """使用 Tushare Pro 获取 A 股完整财务数据"""
        pro = self._get_ts_pro()
        if pro is None:
            return FetchedFinancials(
                name=ticker, ticker=ticker, source="none",
                error="Tushare未配置，请在.env中填写TUSHARE_TOKEN"
            )

        ts_code = self._to_ts_code(ticker)
        result = FetchedFinancials(name=ticker, ticker=ticker, source="tushare")

        # ── 1. 公司名称和行业 ──
        try:
            info = pro.stock_basic(
                ts_code=ts_code,
                fields="ts_code,name,industry"
            )
            if info is not None and not info.empty:
                r = info.iloc[0]
                result.name = str(r.get("name", ticker))
                result.industry = str(r.get("industry", ""))
        except Exception:
            pass

        # ── 2. 实时行情：PE / PB / 股息率 ──
        try:
            trade_date = datetime.today().strftime("%Y%m%d")
            basic = pro.daily_basic(
                ts_code=ts_code,
                trade_date=trade_date,
                fields="pe,pb,dv_ratio"
            )
            # 若当天无数据（非交易日），往前找最近一个交易日
            if basic is None or basic.empty:
                for delta in range(1, 8):
                    d = (datetime.today() - timedelta(days=delta)).strftime("%Y%m%d")
                    basic = pro.daily_basic(ts_code=ts_code, trade_date=d, fields="pe,pb,dv_ratio")
                    if basic is not None and not basic.empty:
                        break
            if basic is not None and not basic.empty:
                r = basic.iloc[0]
                result.pe_ratio = self._safe_float(r.get("pe"))
                result.pb_ratio = self._safe_float(r.get("pb"))
                result.dividend_yield = self._safe_float(r.get("dv_ratio"))
        except Exception:
            pass

        # ── 3. 财务指标：ROE / 负债率 / 毛利率 / 净利率 / 研发比 ──
        try:
            fina = pro.fina_indicator(
                ts_code=ts_code,
                fields="end_date,roe,debt_to_assets,grossprofit_margin,"
                       "netprofit_margin,rd_exp,total_revenue,q_roe_yoy"
            )
            if fina is not None and not fina.empty:
                # 只取年报（1231结尾），取最新一期
                annual = fina[fina["end_date"].str.endswith("1231")].sort_values(
                    "end_date", ascending=False
                )
                if not annual.empty:
                    latest = annual.iloc[0]
                    result.roe = self._safe_float(latest.get("roe"))
                    result.debt_ratio = self._safe_float(latest.get("debt_to_assets"))
                    result.gross_margin = self._safe_float(latest.get("grossprofit_margin"))
                    result.net_margin = self._safe_float(latest.get("netprofit_margin"))

                    # 研发/收入比（研发费用/总营收）
                    rd = self._safe_float(latest.get("rd_exp"))
                    rev = self._safe_float(latest.get("total_revenue"))
                    if rd and rev and rev > 0:
                        result.rd_ratio = round(rd / rev * 100, 2)
        except Exception:
            pass

        # ── 4. 营收增速（近3年CAGR）──
        try:
            income = pro.income(
                ts_code=ts_code,
                fields="end_date,total_revenue",
                limit=12
            )
            if income is not None and not income.empty:
                annual_rev = income[income["end_date"].str.endswith("1231")].sort_values(
                    "end_date", ascending=False
                )
                if len(annual_rev) >= 3:
                    newest = self._safe_float(annual_rev.iloc[0]["total_revenue"])
                    oldest = self._safe_float(annual_rev.iloc[2]["total_revenue"])
                    if newest and oldest and oldest > 0:
                        cagr = (newest / oldest) ** (1 / 3) - 1
                        result.revenue_growth = round(cagr * 100, 2)
        except Exception:
            pass

        # ── 5. EPS增速 ──
        try:
            fina_eps = pro.fina_indicator(
                ts_code=ts_code, fields="end_date,eps", limit=12
            )
            if fina_eps is not None and not fina_eps.empty:
                annual_eps = fina_eps[fina_eps["end_date"].str.endswith("1231")].sort_values(
                    "end_date", ascending=False
                )
                if len(annual_eps) >= 3:
                    e_new = self._safe_float(annual_eps.iloc[0]["eps"])
                    e_old = self._safe_float(annual_eps.iloc[2]["eps"])
                    if e_new and e_old and e_old > 0:
                        result.eps_growth = round(((e_new / e_old) ** (1 / 3) - 1) * 100, 2)
        except Exception:
            pass

        # ── 6. 连续分红年数 ──
        try:
            div = pro.dividend(ts_code=ts_code, fields="ann_date,cash_div_tax")
            if div is not None and not div.empty:
                div_years = div[div["cash_div_tax"] > 0]["ann_date"].str[:4].unique()
                result.dividend_years = len(div_years)
        except Exception:
            pass

        # ── 7. 动态 PEG（如果有 PE 和 EPS 增速）──
        if result.pe_ratio and result.eps_growth and result.eps_growth > 0:
            result.peg_ratio = self.calc_peg(result.pe_ratio, result.eps_growth)

        return result

    # ------------------------------------------------------------------ #
    #  AKShare（备用，A股）
    # ------------------------------------------------------------------ #

    def _fetch_akshare_a(self, ticker: str) -> FetchedFinancials:
        try:
            import akshare as ak
            code = ticker.replace(".SH", "").replace(".SZ", "").zfill(6)
            spot = ak.stock_zh_a_spot_em()
            row = spot[spot["代码"] == code]
            result = FetchedFinancials(name=code, ticker=code, source="akshare")
            if not row.empty:
                r = row.iloc[0]
                result.name = str(r.get("名称", code))
                result.pe_ratio = self._safe_float(r.get("市盈率-动态"))
                result.pb_ratio = self._safe_float(r.get("市净率"))
            try:
                fin = ak.stock_financial_analysis_indicator(symbol=code, start_year="2021")
                if fin is not None and not fin.empty:
                    latest = fin.iloc[0]
                    result.roe = self._safe_float(latest.get("净资产收益率"))
                    result.debt_ratio = self._safe_float(latest.get("资产负债率"))
                    result.current_ratio = self._safe_float(latest.get("流动比率"))
            except Exception:
                pass
            return result
        except Exception as e:
            return FetchedFinancials(
                name=ticker, ticker=ticker, source="none",
                error=f"AKShare获取失败：{e}"
            )

    # ------------------------------------------------------------------ #
    #  yfinance（美股/港股）
    # ------------------------------------------------------------------ #

    def _fetch_yfinance(self, ticker: str) -> FetchedFinancials:
        try:
            import yfinance as yf
            info = yf.Ticker(ticker).info or {}
            result = FetchedFinancials(
                name=info.get("longName", ticker), ticker=ticker, source="yfinance"
            )
            result.pe_ratio = self._safe_float(info.get("trailingPE"))
            result.pb_ratio = self._safe_float(info.get("priceToBook"))
            result.peg_ratio = self._safe_float(info.get("pegRatio"))
            roe = self._safe_float(info.get("returnOnEquity"))
            result.roe = round(roe * 100, 2) if roe else None
            result.debt_ratio = self._safe_float(info.get("debtToEquity"))
            growth = self._safe_float(info.get("revenueGrowth"))
            result.revenue_growth = round(growth * 100, 2) if growth else None
            div = self._safe_float(info.get("dividendYield"))
            result.dividend_yield = round(div * 100, 2) if div else None
            return result
        except Exception as e:
            return FetchedFinancials(
                name=ticker, ticker=ticker, source="none",
                error=f"yfinance获取失败：{e}"
            )

    # ------------------------------------------------------------------ #
    #  主入口：自动选择数据源
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    #  BaoStock（A股，完全免费无需注册）
    # ------------------------------------------------------------------ #

    def _to_bs_code(self, ticker: str) -> str:
        """600585 → sh.600585, 000001 → sz.000001"""
        code = ticker.replace(".SH", "").replace(".SZ", "").strip().zfill(6)
        prefix = "sz" if code.startswith(("0", "2", "3")) else "sh"
        return f"{prefix}.{code}"

    def _fetch_baostock_a(self, ticker: str) -> FetchedFinancials:
        """使用 BaoStock 获取 A 股财务数据（ROE/负债率/毛利率/营收增速/PE/PB）"""
        try:
            import baostock as bs
        except ImportError:
            return FetchedFinancials(
                name=ticker, ticker=ticker, source="none",
                error="baostock 未安装，请运行：pip install baostock"
            )

        code = self._to_bs_code(ticker)
        result = FetchedFinancials(name=ticker, ticker=ticker, source="baostock")

        login_resp = bs.login()
        if login_resp.error_code != "0":
            bs.logout()
            return FetchedFinancials(
                name=ticker, ticker=ticker, source="none",
                error=f"BaoStock 登录失败：{login_resp.error_msg}"
            )

        try:
            # ── 1. PE / PB（最近交易日 K 线）──
            try:
                from datetime import datetime, timedelta
                # 往前找最多 15 个交易日，确保能拿到有效数据
                end = datetime.today().strftime("%Y-%m-%d")
                start = (datetime.today() - timedelta(days=15)).strftime("%Y-%m-%d")
                rs = bs.query_history_k_data_plus(
                    code,
                    "date,code,close,peTTM,pbMRQ",
                    start_date=start, end_date=end,
                    frequency="d", adjustflag="2"
                )
                rows = []
                while rs.error_code == "0" and rs.next():
                    d = dict(zip(rs.fields, rs.get_row_data()))
                    if d.get("peTTM") and d["peTTM"] not in ("", "0"):
                        rows.append(d)
                if rows:
                    latest = rows[-1]
                    result.pe_ratio = self._safe_float(latest.get("peTTM"))
                    result.pb_ratio = self._safe_float(latest.get("pbMRQ"))
            except Exception:
                pass

            # ── 2. 利润率 / ROE（优先取最新年报，即 quarter=4）──
            try:
                for year in [2024, 2023, 2022]:
                    for q in [4, 3]:   # 先找年报，再找三季报
                        rs = bs.query_profit_data(code=code, year=year, quarter=q)
                        rows = []
                        while rs.error_code == "0" and rs.next():
                            rows.append(rs.get_row_data())
                        if rows:
                            r = rows[0]
                            roe_raw = self._safe_float(r[3])
                            nm_raw  = self._safe_float(r[4])
                            gm_raw  = self._safe_float(r[5])
                            # BaoStock 的值是小数（0.xx），需乘以 100 转成百分比
                            result.roe         = round(roe_raw * 100, 2) if roe_raw else None
                            result.net_margin  = round(nm_raw  * 100, 2) if nm_raw  else None
                            result.gross_margin= round(gm_raw  * 100, 2) if gm_raw  else None
                            break
                    if result.roe is not None:
                        break
            except Exception:
                pass

            # ── 3. 负债率 / 流动比率（优先取年报）──
            try:
                for year in [2024, 2023]:
                    for q in [4, 3]:
                        rs = bs.query_balance_data(code=code, year=year, quarter=q)
                        rows = []
                        while rs.error_code == "0" and rs.next():
                            rows.append(dict(zip(rs.fields, rs.get_row_data())))
                        if rows:
                            r = rows[0]
                            result.current_ratio = self._safe_float(r.get("currentRatio"))
                            debt_raw = self._safe_float(r.get("liabilityToAsset"))
                            # 合理性校验：负债率应在 1%-99% 之间
                            if debt_raw and 0.01 <= debt_raw <= 0.99:
                                result.debt_ratio = round(debt_raw * 100, 2)
                            elif debt_raw and debt_raw > 1:
                                result.debt_ratio = round(debt_raw, 2)  # 已经是百分比
                            break
                    if result.debt_ratio is not None:
                        break
            except Exception:
                pass

            # ── 4. 净利润增速（近3年 CAGR）──
            try:
                growth_data = {}
                for year in [2021, 2022, 2023, 2024]:
                    rs = bs.query_growth_data(code=code, year=year, quarter=4)
                    while rs.error_code == "0" and rs.next():
                        d = dict(zip(rs.fields, rs.get_row_data()))
                        growth_data[year] = self._safe_float(d.get("YOYNI"))
                        break
                # 用净利润同比近似 EPS 增速
                yoy_vals = [v for v in growth_data.values() if v is not None]
                if yoy_vals:
                    result.eps_growth = round(sum(yoy_vals) / len(yoy_vals) * 100, 2)
            except Exception:
                pass

            # ── 5. 收益增长近似营收增速（BaoStock 无营收 YoY，用净利润 YoY 代替）──
            if result.eps_growth is not None:
                result.revenue_growth = result.eps_growth  # 近似，标注

            # ── 6. 公司名（stock_basic）──
            try:
                rs = bs.query_stock_basic(code=code)
                while rs.error_code == "0" and rs.next():
                    d = dict(zip(rs.fields, rs.get_row_data()))
                    result.name = d.get("code_name", ticker)
                    result.industry = d.get("industry", "")
                    break
            except Exception:
                pass

        finally:
            bs.logout()

        return result

    # ------------------------------------------------------------------ #
    #  主入口：自动选择数据源
    # ------------------------------------------------------------------ #

    def fetch_company(self, ticker: str, market: str = "auto") -> FetchedFinancials:
        """
        传入股票代码，自动选择最佳数据源返回完整财务数据。
        A股优先级：Tushare（高积分）> BaoStock（免费）> AKShare（需直连）
        美股/港股：yfinance
        """
        if market == "auto":
            market = self._detect_market(ticker)

        if market == "A":
            # Tushare：有 Token 时尝试，权限不足则降级
            if self.tushare_token:
                result = self._fetch_tushare_a(ticker)
                # 权限不足时所有字段均为 None，降级到 BaoStock
                has_data = any([
                    result.pe_ratio, result.pb_ratio, result.roe,
                    result.debt_ratio, result.revenue_growth
                ])
                if has_data:
                    return result
                print("  Tushare 权限不足（需 2000 积分），自动切换至 BaoStock...")
            return self._fetch_baostock_a(ticker)
        elif market in ("US", "HK"):
            return self._fetch_yfinance(ticker)
        else:
            return FetchedFinancials(
                name=ticker, ticker=ticker, source="none",
                error="无法识别市场类型，请手动输入财务指标"
            )

    # ------------------------------------------------------------------ #
    #  市场宏观数据（十年期国债 / CPI / 上证PE）
    # ------------------------------------------------------------------ #

    def fetch_market_context(self, market: str = "CN") -> dict:
        result = {
            "cape_ratio": None,
            "risk_free_rate": None,
            "cpi": None,
            "market_sentiment_score": 50,
        }

        # 优先用 Tushare 获取宏观数据
        pro = self._get_ts_pro()
        if pro and market == "CN":
            # 十年期国债收益率（日频）
            try:
                today = datetime.today().strftime("%Y%m%d")
                one_month_ago = (datetime.today() - timedelta(days=30)).strftime("%Y%m%d")
                shibor = pro.yc_cb(start_date=one_month_ago, end_date=today,
                                   fields="trade_date,yield_10y")
                if shibor is not None and not shibor.empty:
                    result["risk_free_rate"] = self._safe_float(
                        shibor.sort_values("trade_date").iloc[-1].get("yield_10y")
                    )
            except Exception:
                pass

            # 上证整体 PE（近似 CAPE）
            try:
                today = datetime.today().strftime("%Y%m%d")
                one_week_ago = (datetime.today() - timedelta(days=7)).strftime("%Y%m%d")
                idx = pro.index_daily_basic(
                    ts_code="000001.SH",
                    start_date=one_week_ago,
                    end_date=today,
                    fields="trade_date,pe"
                )
                if idx is not None and not idx.empty:
                    result["cape_ratio"] = self._safe_float(
                        idx.sort_values("trade_date").iloc[-1].get("pe")
                    )
            except Exception:
                pass

        # AKShare 补充 CPI
        try:
            import akshare as ak
            cpi_data = ak.macro_china_cpi_monthly()
            if cpi_data is not None and not cpi_data.empty:
                result["cpi"] = self._safe_float(cpi_data.iloc[-1].get("今值"))
        except Exception:
            pass

        return result

    # ------------------------------------------------------------------ #
    #  估值计算工具
    # ------------------------------------------------------------------ #

    @staticmethod
    def calc_graham_number(eps: float, bvps: float) -> Optional[float]:
        if eps and bvps and eps > 0 and bvps > 0:
            return round((22.5 * eps * bvps) ** 0.5, 2)
        return None

    @staticmethod
    def calc_peg(pe: float, growth_rate: float) -> Optional[float]:
        if pe and growth_rate and growth_rate > 0:
            return round(pe / growth_rate, 2)
        return None

    @staticmethod
    def calc_intrinsic_value_dcf(
        fcf: float,
        growth_rate: float,
        terminal_growth: float = 0.03,
        discount_rate: float = 0.10,
        years: int = 10,
    ) -> float:
        pv = 0
        for t in range(1, years + 1):
            cf = fcf * ((1 + growth_rate) ** t)
            pv += cf / ((1 + discount_rate) ** t)
        terminal = fcf * ((1 + growth_rate) ** years) * (1 + terminal_growth)
        terminal_pv = terminal / (
            (discount_rate - terminal_growth) * ((1 + discount_rate) ** years)
        )
        return round(pv + terminal_pv, 2)

    # ------------------------------------------------------------------ #
    #  工具
    # ------------------------------------------------------------------ #

    @staticmethod
    def _safe_float(val) -> Optional[float]:
        try:
            f = float(val)
            return f if f == f else None
        except (TypeError, ValueError):
            return None

    def to_company_input_dict(self, fetched: FetchedFinancials) -> dict:
        """将 FetchedFinancials 转为 quick_analyze 的参数字典"""
        return {
            "company_name": fetched.name,
            "ticker": fetched.ticker,
            "industry_hint": fetched.industry or "",
            "pb": fetched.pb_ratio,
            "pe": fetched.pe_ratio,
            "peg": fetched.peg_ratio,
            "roe": fetched.roe,
            "debt_ratio": fetched.debt_ratio,
            "revenue_growth": fetched.revenue_growth,
            "rd_ratio": fetched.rd_ratio,
            "npl_ratio": fetched.npl_ratio,
        }
