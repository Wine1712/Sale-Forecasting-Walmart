# app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from agent_core import SalesForecastAgent, AGENT_CONFIG

st.set_page_config(page_title="Sales Forecast Agent", layout="wide")
st.title("📈 Sales Forecast AI Agent (Walmart)")

def get_agent():
    return SalesForecastAgent(AGENT_CONFIG)

agent = get_agent()

with st.sidebar:
    st.header("Inputs")
    store = st.number_input("Store", min_value=1, value=1, step=1)
    dept  = st.number_input("Dept", min_value=1, value=1, step=1)

    st.divider()
    st.subheader("Agent settings")
    AGENT_CONFIG["USE_LOG_TARGET"] = st.checkbox("Use log target (recommended)", value=True)
    AGENT_CONFIG["RUN_SARIMAX"] = st.checkbox("Run SARIMAX (often unstable)", value=False)
    AGENT_CONFIG["INVENTORY_SAFETY_STOCK_PCT"] = st.number_input(
        "Safety stock % (e.g., 0.1375 = 13.75%)",
        min_value=0.0, max_value=0.5, value=0.10, step=0.001, format="%.4f"
    )

    st.divider()
    st.subheader("Future forecast (best model only)")

    start_year = st.number_input(
        "Start ISO year (e.g., 2012)", min_value=2000, max_value=2100, value=2012, step=1
    )
    start_week = st.number_input(
        "Start ISO week (1–53)", min_value=1, max_value=53, value=1, step=1
    )

    horizon_weeks = st.slider("Forecast horizon (weeks)", 1, 52, 8)

    holiday_mode = st.selectbox(
        "Holiday for FIRST future week?",
        ["Use default/carry", "Holiday (1)", "Not holiday (0)"]
    )

    if holiday_mode == "Holiday (1)":
        holiday_first_week = 1
    elif holiday_mode == "Not holiday (0)":
        holiday_first_week = 0
    else:
        holiday_first_week = None

    future_exog_file = st.file_uploader(
        "Upload future weather / exogenous CSV (optional)",
        type=["csv"]
    )

    if st.checkbox("Show available Store / Dept combinations"):
        df_all = agent.load_data()
        combos = (
            df_all.groupby(["Store", "Dept"])
            .size()
            .reset_index(name="rows")
            .sort_values(["Store", "Dept"])
        )
        st.dataframe(combos.head(300), use_container_width=True)
        st.caption("Showing first 300 combinations.")

    run_btn = st.button("Run Forecast", type="primary")

@st.cache_resource
def get_agent():
    return SalesForecastAgent(AGENT_CONFIG)

agent = get_agent()

future_exog_df = None
if future_exog_file is not None:
    future_exog_df = pd.read_csv(future_exog_file)

if run_btn:
    with st.spinner("Running agent..."):
        out = agent.run(store=store, dept=dept)

    st.success(f"✅ Best model: {out['best_model']}")

    # Metrics
    st.subheader("Model comparison (TEST)")
    st.dataframe(out["test_rows_sorted"], use_container_width=True)

    test_df = out["test_df"]
    preds = out["preds_test"]

    # Weekly plot
    st.subheader("Weekly forecast (TEST)")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(test_df["Date"], test_df["y_raw"].values, label="Actual")
    for name, pred in preds.items():
        ax.plot(test_df["Date"], pred, label=name)
    ax.set_xlabel("Date")
    ax.set_ylabel("Weekly Sales")
    ax.legend()
    st.pyplot(fig)

    # Monthly + yearly for best model
    st.subheader("Monthly + yearly totals (best model)")
    best_pred = preds[out["best_model"]]

    tmp = pd.DataFrame({
        "Date": pd.to_datetime(test_df["Date"]),
        "Actual": test_df["y_raw"].values,
        "Pred": best_pred
    }).set_index("Date")

    m = tmp.resample("MS").sum()
    fig2, ax2 = plt.subplots(figsize=(12, 4))
    ax2.plot(m.index, m["Actual"], label="Actual")
    ax2.plot(m.index, m["Pred"], label="Pred")
    ax2.set_title("Monthly Sales (sum)")
    ax2.legend()
    st.pyplot(fig2)

    y = tmp.resample("YS").sum()
    fig3, ax3 = plt.subplots(figsize=(12, 4))
    ax3.plot(y.index, y["Actual"], label="Actual")
    ax3.plot(y.index, y["Pred"], label="Pred")
    ax3.set_title("Yearly Sales (sum)")
    ax3.legend()
    st.pyplot(fig3)

    # Inventory
    st.subheader("Inventory suggestion (simple)")
    st.json(out["inventory_plan"])

    # ----------------------------
    # Future forecast (beyond dataset end)
    # ----------------------------
    st.subheader("Future forecast (beyond dataset end)")

    with st.spinner("Forecasting future weeks..."):
        fut = agent.forecast_future(
            store=int(store),
            dept=int(dept),
            start_year=int(start_year),
            start_week=int(start_week),
            horizon_weeks=int(horizon_weeks),
            holiday_first_week=holiday_first_week,
            future_exog_df=future_exog_df
        )

    st.success(f"✅ Future forecast uses best model: {fut['best_model']}")

    fdf = fut["future_forecast"]

    st.dataframe(fdf, use_container_width=True)

    figf, axf = plt.subplots(figsize=(12, 4))
    axf.plot(pd.to_datetime(fdf["Date"]), fdf["Predicted_Sales"], label="Predicted")
    axf.set_xlabel("Date")
    axf.set_ylabel("Weekly Sales")
    axf.set_title("Future Weekly Forecast")
    axf.legend()
    st.pyplot(figf)

    st.download_button(
        "Download Future Forecast CSV",
        fdf.to_csv(index=False).encode("utf-8"),
        file_name=f"future_forecast_store{store}_dept{dept}_{start_year}-W{start_week:02d}.csv",
        mime="text/csv"
    )

    # Download CSV
    st.subheader("Download predictions")
    export = tmp.reset_index()
    st.download_button(
        "Download CSV",
        export.to_csv(index=False).encode("utf-8"),
        file_name=f"forecast_store{store}_dept{dept}.csv",
        mime="text/csv"
    )
else:
    st.info("Set Store & Dept on the left, then click **Run Forecast**.")