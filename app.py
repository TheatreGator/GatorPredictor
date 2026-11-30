import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import json
import io

st.set_page_config(page_title="PaceCue - Advanced Theatrical Forecaster", layout="wide")

st.title("🎭 PaceCue: Advanced Theatrical Sales & Full-Run Pacing Forecaster")
st.markdown("Forecast revenue, ticket volume, average yields, and budget-driven marketing campaign ROI from pre-sale through season close.")

# --- Sidebar Configuration ---
st.sidebar.header("Show Configuration")
show_name = st.sidebar.text_input("Show Name", "The Pantomime Adventures of Peter Pan")
max_gross_gp = st.sidebar.number_input("Max Gross GP (Revenue Capacity Limit)", min_value=1000.0, max_value=10000000.0, value=2500000.0, step=1000.0)
max_ticket_capacity = st.sidebar.number_input("Max Ticket Capacity (Total Available Tickets)", min_value=100, max_value=1000000, value=75000, step=100)

st.sidebar.markdown("---")
st.sidebar.subheader("Run Timeline Settings")
pre_sale_weeks = st.sidebar.number_input(
    "Pre-Sale Window Length (Weeks Out)",
    min_value=4,
    max_value=104,
    value=36,
    step=1,
    help="Number of weeks before opening night that pre-sales begin."
)

post_opening_weeks = st.sidebar.number_input(
    "Post-Opening Run Length (Weeks)",
    min_value=0,
    max_value=26,
    value=6,
    step=1,
    help="Number of weeks the show continues running and selling after opening night."
)

# --- Marketing Budget & Channel ROI Engine ---
st.sidebar.markdown("---")
use_marketing_budget = st.sidebar.checkbox("Factor in Marketing Spend & ROI", value=False, help="Enable to model campaign ROI by channel and spend budget.")

marketing_campaigns = []
channel_roi_defaults = {
    "Digital (Social/Search/Email)": 4.5,
    "Print (Local Press/Brochures)": 2.2,
    "Outdoor (Billboards/Transit)": 3.0,
    "Broadcast (Radio/TV)": 3.5,
    "In-Person / Grassroots": 5.0
}

if use_marketing_budget:
    st.sidebar.markdown("##### Campaign Budget Planner")
    num_campaigns = st.sidebar.number_input("Number of Campaigns / Spends", min_value=1, max_value=6, value=1, step=1)

    for c in range(int(num_campaigns)):
        st.sidebar.markdown(f"**Campaign #{c+1}**")
        c_week = st.sidebar.number_input(f"Week Out", min_value=-104, max_value=26, value=-12, key=f"m_week_{c}")
        c_channel = st.sidebar.selectbox(f"Channel", list(channel_roi_defaults.keys()), key=f"m_chan_{c}")
        c_spend = st.sidebar.number_input(f"Spend (£)", min_value=100.0, max_value=100000.0, value=2500.0, step=500.0, key=f"m_spend_{c}")

        # Allow customizing ROI benchmark if desired
        c_roi = st.sidebar.slider(f"Expected ROI Multiplier", min_value=1.0, max_value=10.0, value=channel_roi_defaults[c_channel], step=0.1, key=f"m_roi_{c}")

        marketing_campaigns.append({
            "week": int(c_week),
            "channel": c_channel,
            "spend": float(c_spend),
            "roi": float(c_roi)
        })

st.sidebar.markdown("---")
st.sidebar.subheader("Custom Dual Pacing Model Source")
uploaded_model_file = st.sidebar.file_uploader("Upload Saved Dual Pacing Model (.json)", type=["json"])

custom_rev_pacing_df = None
custom_tix_pacing_df = None

if uploaded_model_file is not None:
    try:
        model_data = json.load(uploaded_model_file)
        if "revenue_model" in model_data and "ticket_model" in model_data:
            custom_rev_pacing_df = pd.DataFrame(model_data["revenue_model"])
            custom_tix_pacing_df = pd.DataFrame(model_data["ticket_model"])
            st.sidebar.success("Loaded custom full-run pacing models successfully!")
        else:
            st.sidebar.error("Uploaded JSON does not contain valid dual model keys.")
    except Exception as e:
        st.sidebar.error(f"Error loading model file: {e}")

# Helper function to independently stretch pre-opening and post-opening timelines
def stretch_full_lifecycle_curve(pacing_df, target_pre_weeks, target_post_weeks):
    if pacing_df is None:
        return None

    orig_min_week = int(pacing_df['Weeks Out'].min())
    orig_max_week = int(pacing_df['Weeks Out'].max())

    old_weeks = pacing_df['Weeks Out'].values
    old_pcts = pacing_df['Pacing Pct'].values

    pre_mask = old_weeks <= 0
    post_mask = old_weeks >= 0

    new_weeks = np.arange(-target_pre_weeks, target_post_weeks + 1)
    new_pcts = np.zeros_like(new_weeks, dtype=float)

    for i, w in enumerate(new_weeks):
        if w <= 0:
            if target_pre_weeks > 0 and orig_min_week < 0:
                old_equiv = w * (abs(orig_min_week) / target_pre_weeks)
            else:
                old_equiv = w
            new_pcts[i] = np.interp(old_equiv, old_weeks[pre_mask], old_pcts[pre_mask], left=0.0, right=1.0)
        else:
            if target_post_weeks > 0 and orig_max_week > 0:
                old_equiv = w * (orig_max_week / target_post_weeks)
            else:
                old_equiv = w
            new_pcts[i] = np.interp(old_equiv, old_weeks[post_mask], old_pcts[post_mask], left=0.0, right=1.0)

    new_pcts[-1] = 1.0
    return pd.DataFrame({"Weeks Out": new_weeks, "Pacing Pct": new_pcts})

# --- Multi-week forecast helper ---
# Replaces the old "latest row only" projection.
# Every usable week implies its own final (cum / pacing_pct). Weeks where
# the pacing % is tiny are noise (dividing by ~0.005 explodes), so they
# are excluded below MIN_PACING_PCT. The remaining implied finals are
# combined by regression through the origin:
#     F = sum(cum_i * pct_i) / sum(pct_i ** 2)
# i.e. the least-squares fit of cum = F * pct. High-pacing (later, more
# reliable) weeks automatically get more weight. Falls back to the
# latest-week method when fewer than 2 weeks are usable.
MIN_PACING_PCT = 0.05

def implied_final_from_pacing(weeks, cum_values, pacing_df):
    """Return (projected_final, diagnostics_df).

    weeks: iterable of 'Weeks Out' values (ints)
    cum_values: iterable of cumulative values aligned with weeks
    pacing_df: DataFrame with 'Weeks Out' and 'Pacing Pct'
    """
    rows = []
    for week, cum in zip(weeks, cum_values):
        if cum is None or (isinstance(cum, float) and np.isnan(cum)):
            continue
        if cum <= 0:
            continue
        match = pacing_df[pacing_df['Weeks Out'] == int(week)]
        if not match.empty:
            pct = float(match['Pacing Pct'].values[0])
        else:
            pct = float(np.interp(int(week), pacing_df['Weeks Out'],
                                  pacing_df['Pacing Pct']))
        if pct < MIN_PACING_PCT:
            continue
        rows.append({
            "Weeks Out": int(week),
            "Cumulative": float(cum),
            "Pacing Pct": pct,
            "Implied Final": float(cum) / pct,
        })
    diagnostics = pd.DataFrame(rows)
    if len(diagnostics) < 2:
        return None, diagnostics
    numerator = float((diagnostics["Cumulative"] * diagnostics["Pacing Pct"]).sum())
    denominator = float((diagnostics["Pacing Pct"] ** 2).sum())
    if denominator <= 0:
        return None, diagnostics
    return numerator / denominator, diagnostics

def latest_week_final(cum, week, pacing_df):
    """Old single-week method, kept as the fallback."""
    match = pacing_df[pacing_df['Weeks Out'] == int(week)]
    if not match.empty:
        pct = float(match['Pacing Pct'].values[0])
    else:
        pct = float(np.interp(int(week), pacing_df['Weeks Out'],
                              pacing_df['Pacing Pct']))
    pct = max(pct, 0.01)
    return float(cum) / pct


# Main Navigation Tabs
tab1, tab2 = st.tabs(["📈 Active Show Forecast", "🛠️ Build Custom Full-Run Pacing Model"])

# ==========================================
# TAB 1: ACTIVE SHOW FORECAST
# ==========================================
with tab1:
    st.subheader("📊 Weekly Sales & Tickets Input Table")
    st.markdown("Tip: Select cells and **paste directly from Excel** (`Ctrl+V` / `Cmd+V`). Weeks can be negative (pre-sale) and positive (during the run after opening at week 0).")

    if "sales_data" not in st.session_state:
        st.session_state.sales_data = pd.DataFrame([
            {"Weeks Out": -36, "Sales Value": 203970.0, "Cumulative Value": 203970.0, "Tickets Sold": 4783, "Cumulative Tickets": 4783},
            {"Weeks Out": -12, "Sales Value": 150000.0, "Cumulative Value": 1200000.0, "Tickets Sold": 3000, "Cumulative Tickets": 35000},
            {"Weeks Out": 0, "Sales Value": 80000.0, "Cumulative Value": 1850000.0, "Tickets Sold": 1500, "Cumulative Tickets": 58000},
            {"Weeks Out": 2, "Sales Value": 30000.0, "Cumulative Value": 2100000.0, "Tickets Sold": 600, "Cumulative Tickets": 67000},
        ])

    pasted_input = st.text_area("Quick Paste Excel Data here (Optional):", height=80, placeholder="Paste copied rows from Excel here...")

    if pasted_input:
        try:
            delimiter = "\t" if "\t" in pasted_input else ","
            df_pasted = pd.read_csv(io.StringIO(pasted_input.strip()), sep=delimiter, header=None)
            try:
                float(str(df_pasted.iloc[0, 0]))
                has_header = False
            except ValueError:
                has_header = True

            if has_header:
                df_pasted = pd.read_csv(io.StringIO(pasted_input.strip()), sep=delimiter, header=0)

            if df_pasted.shape[1] >= 5:
                df_pasted = df_pasted.iloc[:, :5]
                df_pasted.columns = ["Weeks Out", "Sales Value", "Cumulative Value", "Tickets Sold", "Cumulative Tickets"]
                st.session_state.sales_data = df_pasted
                st.success("Successfully loaded pasted data!")
            elif df_pasted.shape[1] == 4:
                df_pasted.columns = ["Weeks Out", "Sales Value", "Tickets Sold", "Cumulative Tickets"]
                df_pasted["Cumulative Value"] = df_pasted["Sales Value"].cumsum()
                df_pasted["Cumulative Tickets"] = df_pasted["Tickets Sold"].cumsum()
                st.session_state.sales_data = df_pasted[["Weeks Out", "Sales Value", "Cumulative Value", "Tickets Sold", "Cumulative Tickets"]]
                st.success("Successfully loaded 4-column pasted data and calculated cumulative metrics!")
        except Exception as e:
            st.error(f"Could not parse pasted text: {e}")

    edited_df = st.data_editor(
        st.session_state.sales_data,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "Weeks Out": st.column_config.NumberColumn("Weeks Out", format="%d"),
            "Sales Value": st.column_config.NumberColumn("Sales Value", format="£%.2f"),
            "Cumulative Value": st.column_config.NumberColumn("Cumulative Value", format="£%.2f"),
            "Tickets Sold": st.column_config.NumberColumn("Tickets Sold", format="%d"),
            "Cumulative Tickets": st.column_config.NumberColumn("Cumulative Tickets", format="%d"),
        }
    )
    st.session_state.sales_data = edited_df

    if edited_df is not None and not edited_df.empty:
        clean_df = edited_df.copy()
        for col in ['Weeks Out', 'Sales Value', 'Cumulative Value', 'Tickets Sold', 'Cumulative Tickets']:
            if col in clean_df.columns:
                clean_df[col] = pd.to_numeric(clean_df[col], errors='coerce')

        clean_df = clean_df.dropna(subset=['Weeks Out', 'Cumulative Value', 'Cumulative Tickets'])
        clean_df = clean_df.sort_values('Weeks Out')

        if len(clean_df) < 2:
            st.warning("⚠️ Please provide at least 2 complete rows of valid data to run the forecast.")
        else:
            min_w = -int(pre_sale_weeks)
            max_w = max(int(clean_df['Weeks Out'].max()), int(post_opening_weeks))
            timeline_weeks = list(range(min_w, max_w + 1))

            # Default fallback curves spanning from min_w to max_w
            default_rev_pcts = [1 / (1 + np.exp(-0.15 * (w - (max_w / 2)))) for w in timeline_weeks]
            max_rev_val = default_rev_pcts[-1] if default_rev_pcts[-1] > 0 else 1.0
            default_rev_curve = [p / max_rev_val for p in default_rev_pcts]

            default_tix_pcts = [1 / (1 + np.exp(-0.14 * (w - (max_w / 2)))) for w in timeline_weeks]
            max_tix_val = default_tix_pcts[-1] if default_tix_pcts[-1] > 0 else 1.0
            default_tix_curve = [p / max_tix_val for p in default_tix_pcts]

            if custom_rev_pacing_df is not None:
                rev_pacing_df = stretch_full_lifecycle_curve(custom_rev_pacing_df, int(pre_sale_weeks), int(post_opening_weeks))
            else:
                rev_pacing_df = pd.DataFrame({"Weeks Out": timeline_weeks, "Pacing Pct": default_rev_curve})

            if custom_tix_pacing_df is not None:
                tix_pacing_df = stretch_full_lifecycle_curve(custom_tix_pacing_df, int(pre_sale_weeks), int(post_opening_weeks))
            else:
                tix_pacing_df = pd.DataFrame({"Weeks Out": timeline_weeks, "Pacing Pct": default_tix_curve})

            if st.button("Run Full-Run Pacing Forecast", type="primary"):
                latest_row = clean_df.iloc[-1]
                latest_week = int(latest_row['Weeks Out'])
                latest_cum_gross = latest_row['Cumulative Value']
                latest_cum_tix = latest_row['Cumulative Tickets']

                # --- Marketing Budget & ROI Adjustment (per week) ---
                # Same adjustment as before, but applied to every week, not
                # just the latest one: for each row, subtract 50% of the
                # expected marketing revenue from campaigns up to that
                # week, floored at 85% of the raw cumulative. Totals below
                # (spend / expected revenue) are still for the latest week,
                # so the ROI summary box is unchanged.
                total_marketing_spend = 0.0
                total_expected_marketing_revenue = 0.0
                if use_marketing_budget and marketing_campaigns:
                    for camp in marketing_campaigns:
                        if camp["week"] <= latest_week:
                            total_marketing_spend += camp["spend"]
                            total_expected_marketing_revenue += camp["spend"] * camp["roi"]

                def effective_series(cum_col, is_tickets=False):
                    out = []
                    for _, row in clean_df.iterrows():
                        cum = float(row[cum_col])
                        if use_marketing_budget and marketing_campaigns:
                            rev_up_to_week = sum(
                                c["spend"] * c["roi"]
                                for c in marketing_campaigns
                                if c["week"] <= int(row['Weeks Out'])
                            )
                            if is_tickets:
                                adj = (rev_up_to_week / 35.0) * 0.5
                            else:
                                adj = rev_up_to_week * 0.5
                            cum = max(cum - adj, cum * 0.85)
                        out.append(cum)
                    return out

                eff_gross = effective_series('Cumulative Value')
                eff_tix = effective_series('Cumulative Tickets', is_tickets=True)

                # --- Revenue Projection: multi-week regression ---
                projected_final_gross, rev_diag = implied_final_from_pacing(
                    clean_df['Weeks Out'], eff_gross, rev_pacing_df)
                rev_method = f"Multi-week regression ({len(rev_diag)} usable weeks, pacing >= {MIN_PACING_PCT:.0%})"
                if projected_final_gross is None:
                    projected_final_gross = latest_week_final(
                        eff_gross[-1], latest_week, rev_pacing_df)
                    rev_method = "Fallback: latest week only (fewer than 2 usable weeks)"
                projected_final_gross = min(projected_final_gross, max_gross_gp)

                full_timeline_rev = rev_pacing_df.copy()
                full_timeline_rev['Projected Gross'] = full_timeline_rev['Pacing Pct'] * projected_final_gross
                full_timeline_rev['Gross Floor'] = full_timeline_rev['Projected Gross'] * 0.92
                full_timeline_rev['Gross Ceiling'] = full_timeline_rev['Projected Gross'] * 1.08

                # --- Ticket Projection: multi-week regression ---
                projected_final_tix, tix_diag = implied_final_from_pacing(
                    clean_df['Weeks Out'], eff_tix, tix_pacing_df)
                tix_method = f"Multi-week regression ({len(tix_diag)} usable weeks, pacing >= {MIN_PACING_PCT:.0%})"
                if projected_final_tix is None:
                    projected_final_tix = latest_week_final(
                        eff_tix[-1], latest_week, tix_pacing_df)
                    tix_method = "Fallback: latest week only (fewer than 2 usable weeks)"
                projected_final_tix = min(projected_final_tix, max_ticket_capacity)

                full_timeline_tix = tix_pacing_df.copy()
                full_timeline_tix['Projected Tickets'] = full_timeline_tix['Pacing Pct'] * projected_final_tix
                full_timeline_tix['Ticket Floor'] = full_timeline_tix['Projected Tickets'] * 0.93
                full_timeline_tix['Ticket Ceiling'] = full_timeline_tix['Projected Tickets'] * 1.07

                # --- How the forecast was built (diagnostic) ---
                st.markdown("---")
                st.subheader("🔍 Forecast Basis — Implied Final per Week")
                st.caption(f"Revenue: {rev_method}. Tickets: {tix_method}. "
                           "Each week implies a final (cumulative ÷ pacing %). "
                           "Weeks below 5% pacing are excluded as noise.")
                if not rev_diag.empty:
                    st.markdown("##### Revenue — implied final by week")
                    st.dataframe(rev_diag, use_container_width=True)
                if not tix_diag.empty:
                    st.markdown("##### Tickets — implied final by week")
                    st.dataframe(tix_diag, use_container_width=True)

                # --- Extract Milestone Readouts ---
                op_rev_row = full_timeline_rev[full_timeline_rev['Weeks Out'] == 0]
                opening_gross = float(op_rev_row['Projected Gross'].values[0]) if not op_rev_row.empty else 0.0
                closing_gross = projected_final_gross

                op_tix_row = full_timeline_tix[full_timeline_tix['Weeks Out'] == 0]
                opening_tix = float(op_tix_row['Projected Tickets'].values[0]) if not op_tix_row.empty else 0.0
                closing_tix = projected_final_tix

                # --- Plots ---
                col_f1, col_f2 = st.columns(2)
                with col_f1:
                    st.subheader("Revenue Projection & Scenario Bands")
                    fig_r, ax_r = plt.subplots(figsize=(8, 4))
                    ax_r.plot(full_timeline_rev['Weeks Out'], full_timeline_rev['Projected Gross'], color='royalblue', linewidth=2, label="Expected Revenue")
                    ax_r.fill_between(full_timeline_rev['Weeks Out'], full_timeline_rev['Gross Floor'], full_timeline_rev['Gross Ceiling'], color='royalblue', alpha=0.2, label="Scenario Band (±8%)")
                    ax_r.scatter(clean_df['Weeks Out'], clean_df['Cumulative Value'], color='darkblue', zorder=5, label="Actual Revenue")
                    ax_r.axvline(0, color='red', linestyle=':', label='Opening')
                    ax_r.set_title("Cumulative Revenue with Confidence Range")
                    ax_r.set_xlabel("Weeks Out")
                    ax_r.set_ylabel("Gross (£)")
                    ax_r.grid(True, linestyle='--', alpha=0.6)
                    ax_r.legend(fontsize=8)
                    st.pyplot(fig_r)

                with col_f2:
                    st.subheader("Ticket Projection & Scenario Bands")
                    fig_t, ax_t = plt.subplots(figsize=(8, 4))
                    ax_t.plot(full_timeline_tix['Weeks Out'], full_timeline_tix['Projected Tickets'], color='seagreen', linewidth=2, label="Expected Tickets")
                    ax_t.fill_between(full_timeline_tix['Weeks Out'], full_timeline_tix['Ticket Floor'], full_timeline_tix['Ticket Ceiling'], color='seagreen', alpha=0.2, label="Scenario Band (±7%)")
                    ax_t.scatter(clean_df['Weeks Out'], clean_df['Cumulative Tickets'], color='darkgreen', zorder=5, label="Actual Tickets")
                    ax_t.axvline(0, color='red', linestyle=':', label='Opening')
                    ax_t.set_title("Cumulative Tickets with Confidence Range")
                    ax_t.set_xlabel("Weeks Out")
                    ax_t.set_ylabel("Tickets Sold")
                    ax_t.grid(True, linestyle='--', alpha=0.6)
                    ax_t.legend(fontsize=8)
                    st.pyplot(fig_t)

                # --- Weekly Velocity & ATP Analytics Section with Baseline Comparison ---
                st.markdown("---")
                st.subheader("📈 Weekly Velocity & Average Ticket Price (ATP) Analysis")

                smoothing_window = st.slider("Velocity Smoothing Window (Moving Average)", min_value=1, max_value=4, value=1, step=1)

                analysis_df = clean_df.copy()
                if 'Sales Value' not in analysis_df.columns and 'Cumulative Value' in analysis_df.columns:
                    analysis_df['Sales Value'] = analysis_df['Cumulative Value'].diff().fillna(analysis_df['Cumulative Value'])
                if 'Tickets Sold' not in analysis_df.columns and 'Cumulative Tickets' in analysis_df.columns:
                    analysis_df['Tickets Sold'] = analysis_df['Cumulative Tickets'].diff().fillna(analysis_df['Cumulative Tickets'])

                analysis_df['ATP'] = analysis_df['Cumulative Value'] / analysis_df['Cumulative Tickets']

                if smoothing_window > 1:
                    analysis_df['Sales Value'] = analysis_df['Sales Value'].rolling(window=smoothing_window, min_periods=1).mean()

                rev_pct_diff = rev_pacing_df.set_index('Weeks Out')['Pacing Pct'].diff().fillna(0) * projected_final_gross

                v_col1, v_col2 = st.columns(2)
                with v_col1:
                    st.markdown("##### Weekly Incremental Sales vs. Model Baseline")
                    fig_v, ax_v = plt.subplots(figsize=(7, 3))
                    ax_v.bar(analysis_df['Weeks Out'], analysis_df['Sales Value'], color='rebeccapurple', alpha=0.7, label="Actual Velocity")
                    ax_v.plot(rev_pct_diff.index, rev_pct_diff.values, color='darkorange', linestyle='--', linewidth=2, label="Model Baseline Velocity")
                    ax_v.set_title("Incremental Revenue vs. Expected Baseline")
                    ax_v.set_xlabel("Weeks Out")
                    ax_v.set_ylabel("Weekly Gross (£)")
                    ax_v.grid(True, linestyle='--', alpha=0.5)
                    ax_v.legend(fontsize=8)
                    st.pyplot(fig_v)

                with v_col2:
                    st.markdown("##### Average Ticket Price (Yield) Trend")
                    fig_a, ax_a = plt.subplots(figsize=(7, 3))
                    ax_a.plot(analysis_df['Weeks Out'], analysis_df['ATP'], color='darkorange', marker='o', linewidth=2)
                    ax_a.set_title("Cumulative ATP (£ / Ticket)")
                    ax_a.set_xlabel("Weeks Out")
                    ax_a.set_ylabel("ATP (£)")
                    ax_a.grid(True, linestyle='--', alpha=0.5)
                    st.pyplot(fig_a)

                # --- Marketing ROI Summary Box (if active) ---
                if use_marketing_budget and marketing_campaigns:
                    st.markdown("---")
                    st.subheader("📣 Marketing Campaign ROI Summary")
                    m_sum1, m_sum2, m_sum3 = st.columns(3)
                    with m_sum1:
                        st.metric(label="Total Marketing Spend", value=f"£{total_marketing_spend:,.2f}")
                    with m_sum2:
                        st.metric(label="Est. Revenue Generated (ROI)", value=f"£{total_expected_marketing_revenue:,.2f}")
                    with m_sum3:
                        overall_roi = (total_expected_marketing_revenue / total_marketing_spend) if total_marketing_spend > 0 else 0.0
                        st.metric(label="Blended Campaign ROI", value=f"{overall_roi:.2f}x")

                # --- Milestone Readout Section ---
                st.markdown("---")
                st.subheader("🎯 Opening vs. Closing Milestone Readout")

                m_col1, m_col2 = st.columns(2)
                with m_col1:
                    st.markdown("#### 💷 Revenue (Gross GP)")
                    st.metric(label="At Opening Night (Week 0)", value=f"£{opening_gross:,.2f}")
                    st.metric(label=f"At Season Close (Week +{int(post_opening_weeks)})", value=f"£{closing_gross:,.2f}")
                    rev_post_sales = closing_gross - opening_gross
                    st.caption(f"Projected post-opening walk-up/run sales: £{rev_post_sales:,.2f}")

                with m_col2:
                    st.markdown("#### 🎫 Ticket Volume")
                    st.metric(label="At Opening Night (Week 0)", value=f"{int(opening_tix):,}")
                    st.metric(label=f"At Season Close (Week +{int(post_opening_weeks)})", value=f"{int(closing_tix):,}")
                    tix_post_sales = closing_tix - opening_tix
                    st.caption(f"Projected post-opening tickets sold: {int(tix_post_sales):,}")

# ==========================================
# TAB 2: BUILD CUSTOM FULL-RUN PACING MODEL
# ==========================================
model_timeline_weeks = list(range(-int(pre_sale_weeks), int(post_opening_weeks) + 1))

with tab2:
    st.subheader("🛠️ Build Weighted Custom Full-Run Pacing Model")
    st.markdown(f"Upload past show sales reports. Assign custom weights to each file if certain historical shows are more relevant than others.")

    uploaded_historical_files = st.file_uploader(
        "Upload Past Show Files (Select multiple CSV/Excel files)",
        type=["csv", "xlsx", "xls"],
        accept_multiple_files=True
    )

    if uploaded_historical_files:
        file_weights = {}
        st.markdown("#### Assign Historical Show Weights")
        for f in uploaded_historical_files:
            file_weights[f.name] = st.slider(f"Weight for {f.name}", min_value=0.1, max_value=5.0, value=1.0, step=0.1)

        rev_curves = []
        tix_curves = []
        weights_list = []

        for file in uploaded_historical_files:
            try:
                if file.name.endswith('.csv'):
                    df_hist = pd.read_csv(file)
                else:
                    df_hist = pd.read_excel(file)

                df_hist.columns = [c.strip() for c in df_hist.columns]

                if 'Weeks Out' in df_hist.columns:
                    rev_col = 'Cumulative Value' if 'Cumulative Value' in df_hist.columns else ('Sales Value' if 'Sales Value' in df_hist.columns else None)
                    tix_col = 'Cumulative Tickets' if 'Cumulative Tickets' in df_hist.columns else ('Tickets Sold' if 'Tickets Sold' in df_hist.columns else None)

                    df_hist['Weeks Out'] = pd.to_numeric(df_hist['Weeks Out'], errors='coerce')
                    df_hist = df_hist.dropna(subset=['Weeks Out']).sort_values('Weeks Out')

                    # Process Revenue
                    if rev_col:
                        df_hist[rev_col] = pd.to_numeric(df_hist[rev_col], errors='coerce')
                        temp_rev = df_hist.dropna(subset=['Weeks Out', rev_col])
                        if rev_col == 'Sales Value':
                            temp_rev['Cumulative Value'] = temp_rev['Sales Value'].cumsum()
                            rev_target = 'Cumulative Value'
                        else:
                            rev_target = rev_col

                        if not temp_rev.empty:
                            final_rev = temp_rev[rev_target].iloc[-1]
                            if final_rev > 0:
                                temp_rev['Rev_Pct'] = temp_rev[rev_target] / final_rev
                                raw_interp = np.interp(
                                    list(range(int(temp_rev['Weeks Out'].min()), int(temp_rev['Weeks Out'].max()) + 1)),
                                    temp_rev['Weeks Out'],
                                    temp_rev['Rev_Pct'],
                                    left=0.0,
                                    right=1.0
                                )
                                temp_df = pd.DataFrame({
                                    "Weeks Out": list(range(int(temp_rev['Weeks Out'].min()), int(temp_rev['Weeks Out'].max()) + 1)),
                                    "Pacing Pct": raw_interp
                                })
                                stretched_hist = stretch_full_lifecycle_curve(temp_df, int(pre_sale_weeks), int(post_opening_weeks))
                                if stretched_hist is not None:
                                    rev_curves.append(stretched_hist['Pacing Pct'].values)
                                    weights_list.append(file_weights[file.name])

                    # Process Tickets
                    if tix_col:
                        df_hist[tix_col] = pd.to_numeric(df_hist[tix_col], errors='coerce')
                        temp_tix = df_hist.dropna(subset=['Weeks Out', tix_col])
                        if tix_col == 'Tickets Sold':
                            temp_tix['Cumulative Tickets'] = temp_tix['Tickets Sold'].cumsum()
                            tix_target = 'Cumulative Tickets'
                        else:
                            tix_target = tix_col

                        if not temp_tix.empty:
                            final_tix = temp_tix[tix_target].iloc[-1]
                            if final_tix > 0:
                                temp_tix['Tix_Pct'] = temp_tix[tix_target] / final_tix
                                raw_interp_tix = np.interp(
                                    list(range(int(temp_tix['Weeks Out'].min()), int(temp_tix['Weeks Out'].max()) + 1)),
                                    temp_tix['Weeks Out'],
                                    temp_tix['Tix_Pct'],
                                    left=0.0,
                                    right=1.0
                                )
                                temp_df_tix = pd.DataFrame({
                                    "Weeks Out": list(range(int(temp_tix['Weeks Out'].min()), int(temp_tix['Weeks Out'].max()) + 1)),
                                    "Pacing Pct": raw_interp_tix
                                })
                                stretched_hist_tix = stretch_full_lifecycle_curve(temp_df_tix, int(pre_sale_weeks), int(post_opening_weeks))
                                if stretched_hist_tix is not None:
                                    tix_curves.append(stretched_hist_tix['Pacing Pct'].values)
            except Exception as e:
                st.warning(f"Could not parse file {file.name}: {e}")

        if rev_curves or tix_curves:
            st.success(f"Successfully processed historical files with weighted blending!")

            dual_model_payload = {}
            col_m1, col_m2 = st.columns(2)

            with col_m1:
                if rev_curves:
                    norm_weights = np.array(weights_list) / sum(weights_list)
                    mean_rev = np.average(rev_curves, axis=0, weights=norm_weights)
                    mean_rev = np.clip(mean_rev, 0.0, 1.0)
                    mean_rev[-1] = 1.0
                    rev_model_df = pd.DataFrame({"Weeks Out": model_timeline_weeks, "Pacing Pct": mean_rev})
                    dual_model_payload["revenue_model"] = rev_model_df.to_dict(orient="records")

                    st.subheader("Custom Weighted Revenue Baseline")
                    fig_rm, ax_rm = plt.subplots(figsize=(7, 4))
                    ax_rm.plot(rev_model_df['Weeks Out'], rev_model_df['Pacing Pct'], color='royalblue', linewidth=2.5, label="Weighted Revenue Pacing")
                    ax_rm.axvline(0, color='red', linestyle=':', label='Opening')
                    ax_rm.set_title("Revenue % to Season Close")
                    ax_rm.grid(True, linestyle='--', alpha=0.6)
                    st.pyplot(fig_rm)

            with col_m2:
                if tix_curves:
                    mean_tix = np.average(tix_curves, axis=0, weights=norm_weights)
                    mean_tix = np.clip(mean_tix, 0.0, 1.0)
                    mean_tix[-1] = 1.0
                    tix_model_df = pd.DataFrame({"Weeks Out": model_timeline_weeks, "Pacing Pct": mean_tix})
                    dual_model_payload["ticket_model"] = tix_model_df.to_dict(orient="records")

                    st.subheader("Custom Weighted Ticket Baseline")
                    fig_tm, ax_tm = plt.subplots(figsize=(7, 4))
                    ax_tm.plot(tix_model_df['Weeks Out'], tix_model_df['Pacing Pct'], color='seagreen', linewidth=2.5, label="Weighted Ticket Pacing")
                    ax_tm.axvline(0, color='red', linestyle=':', label='Opening')
                    ax_tm.set_title("Ticket % to Season Close")
                    ax_tm.grid(True, linestyle='--', alpha=0.6)
                    st.pyplot(fig_tm)

            if "revenue_model" in dual_model_payload or "ticket_model" in dual_model_payload:
                model_json_str = json.dumps(dual_model_payload, indent=2)
                st.markdown("---")
                st.download_button(
                    label="📥 Download Weighted Custom Pacing Model Package (.json)",
                    data=model_json_str,
                    file_name="venue_weighted_pacing_models.json",
                    mime="application/json",
                    type="primary"
                )
        else:
            st.error("Could not extract valid revenue or ticket columns from uploaded files.")
