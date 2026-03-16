from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from scanner import DEFAULT_DAILY_UNIVERSE, DipScanner, ScannerError

st.set_page_config(page_title="Institutional Dip Scanner Pro", layout="wide", page_icon="👁️")

st.title("Institutional Dip Scanner Pro")
st.caption("Live-data dip scanner with ticker analysis, upload support, and a daily Top 10 rebound monitor.")

with st.sidebar:
    st.header("Settings")
    finnhub_api_key = st.text_input(
        "Finnhub API key (optional)",
        type="password",
        value=os.getenv("FINNHUB_API_KEY", ""),
        help="Optional but helpful for richer news classification.",
    )
    st.markdown("### Weights")
    st.write("Fundamentals: 40%")
    st.write("Temporary vs Structural: 35%")
    st.write("Catalyst: 25%")
    st.markdown("### Daily Top 10")
    min_drawdown = st.slider("Minimum drawdown to qualify (%)", 0, 40, 8, 1)
    max_names = st.slider("Number of daily candidates", 5, 20, 10, 1)

scanner = DipScanner(finnhub_api_key=finnhub_api_key or None)

tab1, tab2, tab3 = st.tabs(["Analyze Tickers", "Daily Top 10", "How Scoring Works"])

with tab1:
    left, right = st.columns([1.2, 1])
    with left:
        ticker_text = st.text_area(
            "Enter ticker(s)",
            placeholder="Example: MSFT, NVDA, META, ETN, PWR",
            height=120,
        )
    with right:
        uploaded = st.file_uploader("Or upload CSV/XLSX with a ticker column", type=["csv", "xlsx", "xls"])

    run = st.button("Run scanner", type="primary")

    if run:
        tickers = scanner.parse_tickers(ticker_text)
        if uploaded is not None:
            try:
                uploaded_df = scanner.read_uploaded_file(uploaded.read(), uploaded.name)
                for t in scanner.extract_tickers_from_df(uploaded_df):
                    if t not in tickers:
                        tickers.append(t)
            except ScannerError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Could not read upload: {exc}")

        if not tickers:
            st.warning("Please enter at least one ticker or upload a file with a ticker column.")
        else:
            with st.spinner("Analyzing tickers..."):
                results = scanner.analyze_many(tickers)

            if results.empty or "Error" in results.columns:
                st.error("No valid results were returned.")
                if not results.empty:
                    st.dataframe(results, use_container_width=True)
            else:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Tickers analyzed", len(results))
                c2.metric("High probability rebounds", int((results["Rebound Bucket"] == "High Probability Rebound").sum()))
                c3.metric("Watchlist names", int((results["Rebound Bucket"] == "Watchlist").sum()))
                c4.metric("High risk / traps", int(results["Value Trap Risk"].isin(["High", "Medium-High"]).sum()))

                st.subheader("Ranked results")
                st.dataframe(results, use_container_width=True, hide_index=True)

                st.subheader("Top candidates")
                top = results.sort_values("Weighted Rebound Score", ascending=False).head(10)
                st.dataframe(
                    top[[
                        "Ticker", "Name", "Likely Reason for Discount", "Potential Catalyst",
                        "Weighted Rebound Score", "Rebound Bucket", "Value Trap Risk"
                    ]],
                    use_container_width=True,
                    hide_index=True,
                )

                csv_bytes = results.to_csv(index=False).encode("utf-8")
                xlsx_bytes = scanner.build_excel_report(results)
                d1, d2 = st.columns(2)
                d1.download_button("Download CSV", data=csv_bytes, file_name="dip_scanner_results.csv", mime="text/csv")
                d2.download_button("Download Excel report", data=xlsx_bytes, file_name="dip_scanner_results.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

                errors = results.attrs.get("errors")
                if isinstance(errors, pd.DataFrame) and not errors.empty:
                    with st.expander("Show ticker errors"):
                        st.dataframe(errors, use_container_width=True, hide_index=True)

with tab2:
    st.markdown("Use the default universe, paste your own list, or upload a file. The scanner will rank today's most attractive rebound setups.")
    universe_mode = st.radio("Universe source", ["Default watchlist", "Paste custom universe", "Upload file"], horizontal=True)

    custom_universe: list[str] = []
    if universe_mode == "Default watchlist":
        st.write(f"Using built-in universe of {len(DEFAULT_DAILY_UNIVERSE)} names.")
        custom_universe = DEFAULT_DAILY_UNIVERSE
    elif universe_mode == "Paste custom universe":
        universe_text = st.text_area("Paste tickers for daily scan", value=", ".join(DEFAULT_DAILY_UNIVERSE[:15]), height=120)
        custom_universe = scanner.parse_tickers(universe_text)
    else:
        daily_upload = st.file_uploader("Upload CSV/XLSX for daily scan", type=["csv", "xlsx", "xls"], key="daily")
        if daily_upload is not None:
            try:
                df = scanner.read_uploaded_file(daily_upload.read(), daily_upload.name)
                custom_universe = scanner.extract_tickers_from_df(df)
                st.write(f"Loaded {len(custom_universe)} tickers from file.")
            except Exception as exc:
                st.error(f"Could not read file: {exc}")

    if st.button("Run daily Top 10", type="primary"):
        if not custom_universe:
            st.warning("Please provide a universe to scan.")
        else:
            with st.spinner("Scanning daily universe..."):
                top10 = scanner.run_daily_top10(custom_universe, min_drawdown=min_drawdown, max_names=max_names)
                full = scanner.analyze_many(custom_universe)
            if top10.empty:
                st.error("No valid daily results were returned.")
            else:
                st.subheader("Today's Top Rebound Candidates")
                st.dataframe(top10, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Top 10 report",
                    data=scanner.build_excel_report(full, top10=top10),
                    file_name="daily_top10_rebounds.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

with tab3:
    st.markdown("""
### Fundamentals Score (1-3)
- **3** = strong growth, good cash flow, manageable leverage
- **2** = mixed but acceptable business health
- **1** = weak growth, strained balance sheet, or poor cash generation

### Temporary Issue Score (1-3)
- **3** = likely sentiment-driven or cyclical selloff
- **2** = mixed / uncertain
- **1** = looks structural or company-specific

### Catalyst Score (1-3)
- **3** = strong near-term catalyst
- **2** = possible catalyst
- **1** = no obvious re-rating event

### Daily Top 10 logic
The daily monitor ranks only names that are actually discounted by your minimum drawdown filter, then sorts by:
1. Weighted Rebound Score
2. Fundamentals Score
3. Percent below 52-week high
4. Confidence
""")
