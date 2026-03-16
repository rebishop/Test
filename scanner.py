from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Iterable, Optional

import pandas as pd
import requests
import yfinance as yf

TICKER_RE = re.compile(r"\b[A-Z][A-Z0-9\.\-]{0,9}\b")

DEFAULT_DAILY_UNIVERSE = [
    "MSFT","NVDA","AMZN","META","GOOGL","AAPL","ANET","AVGO","AMD","MRVL",
    "ETN","PWR","VRT","EQIX","DLR","NEE","SO","DUK","AEP","CEG",
    "COF","JCI","ORCL","QCOM","SNOW","SMCI","TSLA","CSCO","IBM","TT",
    "TXN","DE","LIN","AMT","KRE","XLF","IWM","QQQM","SMH","XLK",
]

POSITIVE_CATALYST_KEYWORDS = {
    "beat", "raised", "upgrade", "buyback", "approval", "launch", "expansion",
    "contract", "partnership", "strong demand", "record", "rebound", "acceleration",
}

NEGATIVE_REASON_KEYWORDS = {
    "downgrade": ("Analyst downgrade or estimate pressure", "Market sentiment"),
    "miss": ("Recent earnings miss or weaker-than-expected results", "Company-specific / Fundamental"),
    "guidance": ("Weak guidance or softer forward outlook", "Company-specific / Fundamental"),
    "investigation": ("Investigation, accounting, or legal scrutiny", "Regulatory / Legal"),
    "lawsuit": ("Legal or litigation overhang", "Regulatory / Legal"),
    "delay": ("Product or execution delay", "Company-specific / Fundamental"),
    "tariff": ("Tariff or macro trade pressure", "Macro / Sentiment"),
    "rate": ("Interest-rate sensitivity or financing pressure", "Macro / Sentiment"),
    "recession": ("Macro slowdown concerns", "Macro / Sentiment"),
    "competition": ("Competitive pressure", "Company-specific / Fundamental"),
    "margin": ("Margin compression concerns", "Company-specific / Fundamental"),
    "cost": ("Rising cost pressure", "Company-specific / Fundamental"),
    "regulatory": ("Regulatory or policy uncertainty", "Regulatory / Legal"),
    "medical": ("Medical-cost or healthcare reimbursement pressure", "Regulatory / Legal"),
    "bitcoin": ("Crypto-price volatility affecting earnings outlook", "Macro / Sentiment"),
    "crypto": ("Crypto-price volatility affecting earnings outlook", "Macro / Sentiment"),
    "valuation": ("Valuation compression after prior gains", "Valuation / Sentiment"),
}

SECTOR_THEME_MAP = {
    "Technology": "Software / Semis / Digital Infrastructure",
    "Financial Services": "Financials / Credit / Capital Markets",
    "Healthcare": "Healthcare / Managed Care / Biotech",
    "Consumer Cyclical": "Consumer / Retail / Discretionary",
    "Consumer Defensive": "Staples / Defensive Consumption",
    "Communication Services": "Media / Internet / Telecom",
    "Industrials": "Industrials / Infrastructure / Capex",
    "Utilities": "Utilities / Power / Grid",
    "Energy": "Energy / Commodity Cycle",
    "Real Estate": "REIT / Real Assets / Data Centers",
    "Basic Materials": "Materials / Commodity Inputs",
}


@dataclass
class NewsItem:
    title: str
    publisher: str = ""
    link: str = ""
    published: str = ""


class ScannerError(Exception):
    pass


class DipScanner:
    def __init__(self, finnhub_api_key: Optional[str] = None, timeout: int = 12):
        self.finnhub_api_key = finnhub_api_key
        self.timeout = timeout

    def parse_tickers(self, text: str) -> list[str]:
        if not text:
            return []
        text = text.upper().replace("\n", ",")
        found = TICKER_RE.findall(text)
        seen: set[str] = set()
        result: list[str] = []
        for t in found:
            if t not in seen:
                seen.add(t)
                result.append(t)
        return result

    def read_uploaded_file(self, file_bytes: bytes, filename: str) -> pd.DataFrame:
        buf = io.BytesIO(file_bytes)
        filename = filename.lower()
        if filename.endswith(".csv"):
            return pd.read_csv(buf)
        if filename.endswith(".xlsx") or filename.endswith(".xls"):
            return pd.read_excel(buf)
        raise ScannerError("Unsupported file type. Please upload CSV or Excel.")

    def extract_tickers_from_df(self, df: pd.DataFrame) -> list[str]:
        if df.empty:
            return []
        preferred = [c for c in df.columns if c.strip().lower() in {"ticker", "symbol", "tickers", "symbols"}]
        series = df[preferred[0]] if preferred else df.iloc[:, 0]
        tickers: list[str] = []
        seen: set[str] = set()
        for val in series.dropna().astype(str):
            for t in self.parse_tickers(val):
                if t not in seen:
                    seen.add(t)
                    tickers.append(t)
        return tickers

    def _safe_pct(self, latest: float | None, base: float | None) -> float | None:
        if latest is None or base in (None, 0) or pd.isna(latest) or pd.isna(base):
            return None
        return ((latest / base) - 1.0) * 100.0

    def _ticker_obj(self, ticker: str) -> yf.Ticker:
        return yf.Ticker(ticker)

    def _get_history(self, ticker: str, period: str = "1y") -> pd.DataFrame:
        hist = self._ticker_obj(ticker).history(period=period, auto_adjust=False)
        if hist is None or hist.empty:
            raise ScannerError(f"No price history returned for {ticker}.")
        return hist

    def _get_info(self, ticker: str) -> dict:
        try:
            return self._ticker_obj(ticker).info or {}
        except Exception:
            return {}

    def _get_calendar_dates(self, ticker: str) -> str:
        try:
            cal = self._ticker_obj(ticker).calendar
            if isinstance(cal, pd.DataFrame) and not cal.empty:
                values = cal.iloc[:, 0].tolist()
                dates = [v for v in values if isinstance(v, (datetime, date, pd.Timestamp))]
                if dates:
                    return pd.Timestamp(dates[0]).strftime("%Y-%m-%d")
        except Exception:
            pass
        return ""

    def _fetch_news(self, ticker: str, max_items: int = 8) -> list[NewsItem]:
        items: list[NewsItem] = []
        if self.finnhub_api_key:
            try:
                url = "https://finnhub.io/api/v1/company-news"
                params = {
                    "symbol": ticker,
                    "from": (pd.Timestamp.utcnow() - pd.Timedelta(days=21)).strftime("%Y-%m-%d"),
                    "to": pd.Timestamp.utcnow().strftime("%Y-%m-%d"),
                    "token": self.finnhub_api_key,
                }
                r = requests.get(url, params=params, timeout=self.timeout)
                r.raise_for_status()
                payload = r.json()[:max_items]
                for n in payload:
                    items.append(
                        NewsItem(
                            title=str(n.get("headline", "")),
                            publisher=str(n.get("source", "")),
                            link=str(n.get("url", "")),
                            published=str(n.get("datetime", "")),
                        )
                    )
            except Exception:
                pass
        if items:
            return items[:max_items]
        try:
            raw = self._ticker_obj(ticker).news or []
            for n in raw[:max_items]:
                content = n.get("content", {}) if isinstance(n, dict) else {}
                title = content.get("title") or n.get("title") or ""
                pub = content.get("provider", {}).get("displayName") if isinstance(content, dict) else ""
                link = content.get("canonicalUrl", {}).get("url") if isinstance(content, dict) else ""
                items.append(NewsItem(title=str(title), publisher=str(pub or ""), link=str(link or "")))
        except Exception:
            pass
        return items[:max_items]

    def _classify_reason_from_news(self, news: list[NewsItem], sector: str, drawdown_pct: float | None) -> tuple[str, str, str, float]:
        text = " ".join([n.title.lower() for n in news if n.title])
        confidence = 0.45
        for kw, (reason, issue_type) in NEGATIVE_REASON_KEYWORDS.items():
            if kw in text:
                confidence = 0.82
                return reason, issue_type, self._default_catalyst(issue_type, sector), confidence
        if drawdown_pct is not None and drawdown_pct > 20:
            return "Valuation compression after prior gains", "Valuation / Sentiment", self._default_catalyst("Valuation / Sentiment", sector), 0.62
        return "Broad market or sector sentiment pressure", "Market sentiment", self._default_catalyst("Market sentiment", sector), confidence

    def _default_catalyst(self, issue_type: str, sector: str) -> str:
        if sector == "Utilities":
            return "Rate cuts, rate-case wins, or power-demand updates"
        if sector == "Real Estate":
            return "Rate relief or stronger data-center leasing"
        if sector == "Technology":
            return "Next earnings, AI demand, or product-cycle improvement"
        if sector == "Financial Services":
            return "Credit normalization or improved net-interest outlook"
        if issue_type == "Regulatory / Legal":
            return "Resolution of legal, audit, or policy overhang"
        if issue_type == "Company-specific / Fundamental":
            return "Improved execution, guidance, or estimate stabilization"
        return "Next earnings or improved forward guidance"

    def _score_from_thresholds(self, total: int) -> int:
        if total >= 3:
            return 3
        if total == 2:
            return 2
        return 1

    def _fundamental_score(self, revenue_growth: float | None, eps_growth: float | None, debt_to_equity: float | None, fcf_margin: float | None, roe: float | None = None) -> int:
        total = 0
        if revenue_growth is not None and revenue_growth > 5:
            total += 1
        if eps_growth is not None and eps_growth > 0:
            total += 1
        if debt_to_equity is not None and debt_to_equity < 150:
            total += 1
        if fcf_margin is not None and fcf_margin > 5:
            total += 1
        if roe is not None and roe > 8:
            total += 1
        if total >= 4:
            return 3
        if total >= 2:
            return 2
        return 1

    def _temporary_issue_score(self, drawdown_pct: float | None, three_month_change: float | None, one_year_change: float | None, issue_type: str, news: list[NewsItem]) -> int:
        score = 2
        if issue_type in {"Market sentiment", "Valuation / Sentiment", "Macro / Sentiment"}:
            score += 1
        if issue_type in {"Regulatory / Legal", "Company-specific / Fundamental"}:
            score -= 1
        if drawdown_pct is not None and 15 <= drawdown_pct <= 35:
            score += 0.5
        if three_month_change is not None and three_month_change > -8:
            score += 0.5
        if one_year_change is not None and one_year_change < -35:
            score -= 0.5
        headlines = " ".join(n.title.lower() for n in news)
        if any(k in headlines for k in ["fraud", "restatement", "bankruptcy", "sec probe"]):
            score -= 1
        return max(1, min(3, round(score)))

    def _catalyst_score(self, catalyst: str, earnings_date: str, news: list[NewsItem], drawdown_pct: float | None) -> int:
        score = 1
        text = (catalyst + " " + " ".join(n.title.lower() for n in news)).lower()
        if earnings_date:
            score += 1
        if any(k in text for k in POSITIVE_CATALYST_KEYWORDS) or any(k in text for k in ["earnings", "ai", "approval", "launch", "guidance", "recovery", "rate cuts"]):
            score += 1
        if drawdown_pct is not None and drawdown_pct > 25:
            score += 0.5
        return max(1, min(3, round(score)))

    def _value_trap_risk(self, fundamental_score: int, temporary_score: int, debt_to_equity: float | None) -> str:
        if fundamental_score == 1 and temporary_score == 1:
            return "High"
        if debt_to_equity is not None and debt_to_equity > 250 and fundamental_score <= 2:
            return "Medium-High"
        if fundamental_score == 3 and temporary_score >= 2:
            return "Low"
        return "Medium"

    def _rebound_bucket(self, weighted_score: float) -> str:
        if weighted_score >= 2.65:
            return "High Probability Rebound"
        if weighted_score >= 2.15:
            return "Watchlist"
        if weighted_score >= 1.60:
            return "Risky / Selective"
        return "Likely Value Trap"

    def analyze_ticker(self, ticker: str) -> dict:
        ticker = ticker.upper().strip()
        hist = self._get_history(ticker)
        info = self._get_info(ticker)
        close = hist["Close"].dropna()
        latest = float(close.iloc[-1])
        high_52w = float(close.max())
        low_52w = float(close.min())
        three_month_ref_idx = max(0, len(close) - 63)
        three_month_price = float(close.iloc[three_month_ref_idx])
        one_year_price = float(close.iloc[0])

        drawdown_pct = ((high_52w - latest) / high_52w * 100.0) if high_52w else None
        three_month_change = self._safe_pct(latest, three_month_price)
        one_year_change = self._safe_pct(latest, one_year_price)

        sector = info.get("sector", "") or ""
        industry = info.get("industry", "") or ""
        quote_type = str(info.get("quoteType", "") or "").upper()
        asset_class = {"ETF": "ETF", "MUTUALFUND": "Fund", "EQUITY": "Stock", "CRYPTOCURRENCY": "Crypto"}.get(quote_type, "Stock")
        theme = SECTOR_THEME_MAP.get(sector, industry or "General")

        rev_growth = info.get("revenueGrowth")
        eps_growth = info.get("earningsGrowth")
        debt_to_equity = info.get("debtToEquity")
        total_revenue = info.get("totalRevenue")
        fcf = info.get("freeCashflow")
        roe = info.get("returnOnEquity")
        fcf_margin = None
        if fcf not in (None, 0) and total_revenue not in (None, 0):
            fcf_margin = (float(fcf) / float(total_revenue)) * 100.0

        rev_pct = rev_growth * 100.0 if rev_growth is not None and not pd.isna(rev_growth) else None
        eps_pct = eps_growth * 100.0 if eps_growth is not None and not pd.isna(eps_growth) else None
        roe_pct = roe * 100.0 if roe is not None and not pd.isna(roe) else None

        news = self._fetch_news(ticker)
        reason, issue_type, catalyst, confidence = self._classify_reason_from_news(news, sector, drawdown_pct)
        earnings_date = self._get_calendar_dates(ticker)

        fundamental_score = self._fundamental_score(rev_pct, eps_pct, debt_to_equity, fcf_margin, roe_pct)
        temporary_score = self._temporary_issue_score(drawdown_pct, three_month_change, one_year_change, issue_type, news)
        catalyst_score = self._catalyst_score(catalyst, earnings_date, news, drawdown_pct)
        weighted_score = (fundamental_score * 0.40) + (temporary_score * 0.35) + (catalyst_score * 0.25)
        bucket = self._rebound_bucket(weighted_score)
        value_trap_risk = self._value_trap_risk(fundamental_score, temporary_score, debt_to_equity)

        headlines = [n.title for n in news if n.title]
        headline_1 = headlines[0] if len(headlines) > 0 else ""
        headline_2 = headlines[1] if len(headlines) > 1 else ""

        return {
            "Ticker": ticker,
            "Name": info.get("shortName") or info.get("longName") or ticker,
            "Asset Class": asset_class,
            "Sector": sector,
            "Industry": industry,
            "Theme": theme,
            "Price": latest,
            "52W High": high_52w,
            "52W Low": low_52w,
            "% Below 52W High": round(drawdown_pct, 2) if drawdown_pct is not None else None,
            "3M Change %": round(three_month_change, 2) if three_month_change is not None else None,
            "12M Change %": round(one_year_change, 2) if one_year_change is not None else None,
            "Revenue Growth YoY %": round(rev_pct, 2) if rev_pct is not None else None,
            "EPS Growth YoY %": round(eps_pct, 2) if eps_pct is not None else None,
            "ROE %": round(roe_pct, 2) if roe_pct is not None else None,
            "Debt/Equity": round(float(debt_to_equity), 2) if debt_to_equity not in (None, "") and not pd.isna(debt_to_equity) else None,
            "FCF Margin %": round(fcf_margin, 2) if fcf_margin is not None else None,
            "Likely Reason for Discount": reason,
            "Issue Type": issue_type,
            "Potential Catalyst": catalyst,
            "Next Earnings Date": earnings_date,
            "Fundamentals Score": fundamental_score,
            "Temporary Issue Score": temporary_score,
            "Catalyst Score": catalyst_score,
            "Weighted Rebound Score": round(weighted_score, 2),
            "Rebound Bucket": bucket,
            "Value Trap Risk": value_trap_risk,
            "Confidence": round(confidence, 2),
            "Headline 1": headline_1,
            "Headline 2": headline_2,
        }

    def analyze_many(self, tickers: Iterable[str]) -> pd.DataFrame:
        rows = []
        errors = []
        for t in tickers:
            try:
                rows.append(self.analyze_ticker(t))
            except Exception as exc:
                errors.append({"Ticker": t, "Error": str(exc)})
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values(["Weighted Rebound Score", "% Below 52W High"], ascending=[False, False]).reset_index(drop=True)
        if errors:
            err_df = pd.DataFrame(errors)
            if df.empty:
                return err_df
            df.attrs["errors"] = err_df
        return df

    def run_daily_top10(self, universe: list[str], min_drawdown: float = 8.0, max_names: int = 10) -> pd.DataFrame:
        results = self.analyze_many(universe)
        if results.empty or "Weighted Rebound Score" not in results.columns:
            return results
        filtered = results[results["% Below 52W High"].fillna(0) >= float(min_drawdown)].copy()
        if filtered.empty:
            filtered = results.copy()
        filtered = filtered.sort_values(
            ["Weighted Rebound Score", "Fundamentals Score", "% Below 52W High", "Confidence"],
            ascending=[False, False, False, False],
        ).head(max_names)
        filtered.insert(0, "Rank", range(1, len(filtered) + 1))
        return filtered.reset_index(drop=True)

    def build_excel_report(self, results: pd.DataFrame, top10: Optional[pd.DataFrame] = None) -> bytes:
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            results.to_excel(writer, index=False, sheet_name="Scanner Results")
            if top10 is not None and not top10.empty:
                top10.to_excel(writer, index=False, sheet_name="Daily Top 10")
            if not results.empty:
                results.sort_values("Weighted Rebound Score", ascending=False).head(20).to_excel(writer, index=False, sheet_name="Top Candidates")
                results[results["Issue Type"].isin(["Market sentiment", "Valuation / Sentiment", "Macro / Sentiment"])].to_excel(writer, index=False, sheet_name="Sentiment Dips")
                results[results["Value Trap Risk"].isin(["High", "Medium-High"])].to_excel(writer, index=False, sheet_name="Caution")
            errors = results.attrs.get("errors")
            if isinstance(errors, pd.DataFrame) and not errors.empty:
                errors.to_excel(writer, index=False, sheet_name="Errors")
        return output.getvalue()
