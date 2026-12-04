"""Fraud Operations Centre — a live console for the trained ensemble.

Tab 1 scores real transactions one at a time and runs an analyst
triage queue. Tab 2 explores the data, tab 3 compares the models,
and tab 4 shows the fraud patterns the models learned from.

Run from the project root:  streamlit run app.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.predict import load_models, risk_band, score_transaction

PROJECT_ROOT = Path(__file__).resolve().parent

with open(PROJECT_ROOT / "reports" / "metrics.json") as handle:
    METRICS = json.load(handle)

BEST = METRICS["best_model"]
TEST = METRICS["test_metrics"][BEST]
ENSEMBLE_THRESHOLD = METRICS["best_cost_threshold"][BEST]
RECOMMENDED = next(
    row for row in METRICS["threshold_analysis"][BEST] if row["threshold"] == 0.5
)
DO_NOTHING_COST = METRICS["test_fraud_amount"]

st.set_page_config(
    page_title="Fraud Operations Centre",
    page_icon="🛡️",
    layout="wide",
)

st.html(
    """
    <style>
    .kpi-card {
        background: #131c2e;
        border: 1px solid #243350;
        border-radius: 12px;
        padding: 16px 18px;
    }
    .kpi-label { color: #8fa3c0; font-size: 13px; margin-bottom: 4px; }
    .kpi-value { color: #e8edf5; font-size: 30px; font-weight: 700; line-height: 1.1; }
    .kpi-sub { color: #8fa3c0; font-size: 12px; margin-top: 4px; }
    .verdict-block {
        border-radius: 12px; padding: 18px 22px; text-align: center;
        font-size: 30px; font-weight: 800; letter-spacing: 1px; margin: 12px 0;
    }
    .verdict-clear { background: #0e2e1d; color: #4ade80; border: 1px solid #1f7a44; }
    .verdict-review { background: #33270a; color: #fbbf24; border: 1px solid #92600a; }
    .verdict-blocked { background: #3a0d0d; color: #ff6b6b; border: 1px solid #8f1d1d; }
    .gauge-track {
        height: 18px; border-radius: 9px;
        background: linear-gradient(90deg, #22c55e 0%, #eab308 45%, #ef4444 100%);
        position: relative; margin: 26px 8px 8px 8px;
    }
    .gauge-marker {
        position: absolute; top: -8px; width: 4px; height: 34px;
        background: #ffffff; border-radius: 2px;
    }
    .gauge-labels { display: flex; justify-content: space-between;
        color: #8fa3c0; font-size: 12px; margin: 0 8px; }
    .signal-row {
        background: #131c2e; border: 1px solid #243350; border-radius: 8px;
        padding: 8px 12px; margin-bottom: 6px; font-size: 14px;
    }
    </style>
    """
)


def kpi_card(label, value, sub):
    st.html(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div>'
    )


@st.cache_resource
def get_models():
    return load_models()


@st.cache_data
def load_reports():
    sample = pd.read_csv(PROJECT_ROOT / "reports" / "sample_transactions.csv")
    top_risk = pd.read_csv(PROJECT_ROOT / "reports" / "top_risk_transactions.csv")
    return sample, top_risk


MODELS = get_models()
SAMPLE, TOP_RISK = load_reports()

if "decisions" not in st.session_state:
    st.session_state.decisions = {}
if "current_transaction" not in st.session_state:
    st.session_state.current_transaction = None


def record_decision():
    """Store the analyst's decision before the script reruns.

    A button callback runs before the rest of the script, so the
    tally above already includes the new decision on the same click.
    Without this, the counts were computed before the button was
    handled and lagged one click behind.
    """
    choice = st.session_state["queue_choice"]
    decision = st.session_state.get(f"decision_{choice}")
    if decision is not None:
        st.session_state.decisions[int(choice)] = decision

st.title("🛡️ Fraud Operations Centre")
st.caption(
    "Live fraud scoring on real transactions — ensemble of tuned XGBoost "
    "and LightGBM. Every transaction below comes from the held-out test set."
)

tab_ops, tab_data, tab_models, tab_patterns = st.tabs(
    ["Operations Centre", "Explore the data", "Model comparison", "Fraud patterns"]
)

# ---------------------------------------------------------------- Tab 1
with tab_ops:
    st.subheader("Live transaction monitor")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        kpi_card("Test PR-AUC", f"{TEST['pr_auc']:.3f}", "headline metric — best model")
    with col2:
        kpi_card(
            "Frauds caught at 0.50",
            f"{TEST['true_positives']} / {METRICS['test_fraud']}",
            f"{TEST['recall']:.0%} recall",
        )
    with col3:
        kpi_card(
            "False alarms at 0.50",
            str(TEST["false_positives"]),
            "honest customers flagged",
        )
    with col4:
        saved = DO_NOTHING_COST - RECOMMENDED["total_cost"]
        kpi_card(
            "Money saved vs doing nothing",
            f"${saved:,.0f}",
            f"on {METRICS['test_size']:,} test transactions",
        )

    st.divider()
    left, right = st.columns([1, 1])
    with left:
        st.markdown("### Score a live transaction")
        st.write(
            "Each press draws a real transaction from the test set and scores "
            "it with the trained ensemble. The true label is revealed only "
            "after scoring, so you can judge the model honestly."
        )
        if st.button("▶ Score next transaction", use_container_width=True):
            st.session_state.current_transaction = SAMPLE.sample(
                n=1, random_state=None
            ).iloc[0]
        transaction = st.session_state.current_transaction
        if transaction is not None:
            features = transaction.drop(labels=["Time", "Amount", "Class"])
            probability, band = score_transaction(features, MODELS)
            hour = int((transaction["Time"] // 3600) % 24)
            verdict, css = {
                "High": ("⛔ BLOCK", "verdict-blocked"),
                "Medium": ("⚠ SEND TO REVIEW", "verdict-review"),
                "Low": ("✓ CLEAR", "verdict-clear"),
            }[band]
            st.html(f'<div class="verdict-block {css}">{verdict}</div>')
            st.markdown(
                f"### Fraud probability: **{probability:.1%}**",
            )
            marker = min(max(probability * 100, 0), 100)
            st.html(
                f'<div class="gauge-track">'
                f'<div class="gauge-marker" style="left: calc({marker:.1f}% - 2px);"></div>'
                f"</div>"
                f'<div class="gauge-labels"><span>0% — safe</span>'
                f"<span>5% — review line</span><span>100% — fraud</span></div>"
            )
            st.write(f"**Amount:** ${transaction['Amount']:,.2f}")
            st.write(f"**Time of day:** {hour:02d}:00")
            st.write(
                f"**Actual label:** "
                f"{'fraud' if transaction['Class'] == 1 else 'legitimate'}"
            )
        else:
            st.info("Press the button to score the first transaction.")

    with right:
        st.markdown("### Strongest signals in this transaction")
        st.write(
            "The V features are anonymised components, so the signal is "
            "shown as the most extreme component values — the further a "
            "value sits from 0, the more unusual the transaction looks "
            "to the model."
        )
        if transaction is not None:
            v_values = transaction[[f"V{i}" for i in range(1, 29)]]
            top_signals = v_values.abs().sort_values(ascending=False).head(3)
            for name in top_signals.index:
                value = float(transaction[name])
                st.html(
                    f'<div class="signal-row"><b>{name}</b>: {value:+.2f} '
                    f"(legitimate transactions average about 0)</div>"
                )
            st.html(
                f'<div class="signal-row"><b>Amount</b>: '
                f"${transaction['Amount']:,.2f} "
                f"(log amount {float(np.log1p(transaction['Amount'])):.2f})</div>"
            )
        else:
            st.write("No transaction scored yet.")

    st.divider()
    st.subheader("Analyst triage queue")
    st.write(
        "The 100 riskiest test transactions, ranked by predicted fraud "
        "probability. Work through the queue, record a decision for each "
        "one, and the true label is revealed once you decide — the running "
        "tally below tracks the queue."
    )
    decisions = st.session_state.decisions
    counts = {"Pending": 100 - len(decisions)}
    for decision in decisions.values():
        counts[decision] = counts.get(decision, 0) + 1
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        kpi_card("Pending", str(counts["Pending"]), "awaiting a decision")
    with q2:
        kpi_card("Reviewed", str(counts.get("Reviewed", 0)), "looked at, no action")
    with q3:
        kpi_card("Confirmed fraud", str(counts.get("Confirmed fraud", 0)), "blocked")
    with q4:
        kpi_card("Cleared", str(counts.get("Cleared", 0)), "released as legitimate")

    queue = TOP_RISK.copy()
    queue.insert(0, "Rank", range(1, len(queue) + 1))
    queue["Decision"] = queue["Rank"].map(
        lambda rank: decisions.get(int(rank), "Pending")
    )
    choice = st.selectbox(
        "Pick a transaction from the queue",
        options=queue["Rank"].tolist(),
        key="queue_choice",
        format_func=lambda rank: (
            f"#{rank} — ${queue.loc[queue['Rank'] == rank, 'Amount'].iloc[0]:,.2f} "
            f"— probability "
            f"{queue.loc[queue['Rank'] == rank, 'probability'].iloc[0]:.1%} "
            f"— {decisions.get(int(rank), 'Pending')}"
        ),
    )
    row = queue[queue["Rank"] == choice].iloc[0]
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Amount", f"${row['Amount']:,.2f}")
    with c2:
        st.metric("Fraud probability", f"{row['probability']:.1%}")
    with c3:
        st.metric("Hour", f"{int((row['Time'] // 3600) % 24):02d}:00")
    decision = st.radio(
        "Your decision",
        ["Reviewed", "Confirmed fraud", "Cleared"],
        horizontal=True,
        key=f"decision_{choice}",
    )
    if st.button("Record decision", on_click=record_decision):
        st.session_state.decisions[int(choice)] = decision
        st.success(
            f"Recorded: #{choice} marked {decision}. "
            f"This transaction was actually "
            f"{'fraud' if row['Class'] == 1 else 'legitimate'}."
        )
    display_queue = pd.DataFrame(
        {
            "Rank": queue["Rank"],
            "Amount": queue["Amount"].map(lambda value: f"${value:,.2f}"),
            "Fraud probability": queue["probability"].map(
                lambda value: f"{value:.1%}"
            ),
            "Decision": queue["Decision"],
        }
    )
    st.dataframe(display_queue, use_container_width=True)

# ---------------------------------------------------------------- Tab 2
with tab_data:
    st.subheader("The data at a glance")
    data = METRICS["dataset"]
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        kpi_card("Transactions", f"{data['transactions']:,}", "after removing duplicates")
    with col2:
        kpi_card("Frauds", str(data["fraud"]), f"{data['fraud_rate']:.3%} of transactions")
    with col3:
        kpi_card("Total fraud money", f"${data['total_fraud_amount']:,.0f}", "of $25.1M total")
    with col4:
        kpi_card("Missing values", str(data["missing_values"]), "duplicates removed: 1,081")
    st.image(
        PROJECT_ROOT / "reports" / "figures" / "class_balance.png",
        caption="Fraud is 0.17% of transactions",
    )
    st.image(
        PROJECT_ROOT / "reports" / "figures" / "amount_distribution.png",
        caption="Transaction amounts (log scale) — most frauds are small",
    )
    st.image(
        PROJECT_ROOT / "reports" / "figures" / "fraud_by_hour.png",
        caption="Fraud rate by hour of day — the small hours are the riskiest",
    )
    st.image(
        PROJECT_ROOT / "reports" / "figures" / "v_features.png",
        caption="Mean of the most different V features, by class",
    )

# ---------------------------------------------------------------- Tab 3
with tab_models:
    st.subheader("Which model wins — and why PR-AUC decides")
    st.write(
        "Fraud is 0.17% of transactions, so accuracy is meaningless: "
        "predicting that nothing is fraud already scores 99.83%. ROC-AUC "
        "flatters too — Logistic Regression scores 0.963 on ROC-AUC while "
        "its precision is 0.056. PR-AUC looks only at the fraud class, so "
        "it is the honest headline metric."
    )
    rows = []
    for name, metrics in METRICS["test_metrics"].items():
        cv = METRICS["cv_metrics"][name]
        rows.append(
            {
                "Model": name,
                "ROC-AUC": metrics["roc_auc"],
                "PR-AUC": metrics["pr_auc"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1": metrics["f1"],
                "CV PR-AUC": f"{cv['pr_auc_mean']:.3f} ± {cv['pr_auc_std']:.3f}",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.write(
        f"The winner is **{BEST}** — PR-AUC {TEST['pr_auc']:.3f} on the "
        f"test set and {METRICS['cv_metrics'][BEST]['pr_auc_mean']:.3f} in "
        f"cross-validation. It catches {TEST['true_positives']} of "
        f"{METRICS['test_fraud']} test frauds with "
        f"{TEST['false_positives']} false alarms at the 0.50 threshold."
    )
    st.image(
        PROJECT_ROOT / "reports" / "figures" / "pr_curves.png",
        caption="Precision-recall curves — higher and further right is better",
    )
    st.image(
        PROJECT_ROOT / "reports" / "figures" / "roc_curves.png",
        caption="ROC curves",
    )
    st.image(
        PROJECT_ROOT / "reports" / "figures" / "confusion_matrix.png",
        caption=f"Confusion matrix — {BEST} at threshold 0.50",
        use_container_width=True,
    )

# ---------------------------------------------------------------- Tab 4
with tab_patterns:
    st.subheader("Fraud patterns")
    st.write(
        "Fraud concentrates between midnight and 05:00, peaking at 02:00 "
        "(1.45%) and 04:00 (1.04%). Fraud amounts average "
        f"${METRICS['dataset']['mean_amount_fraud']:.2f} against "
        f"${METRICS['dataset']['mean_amount_legitimate']:.2f} for legitimate "
        "transactions, but the median fraud is only "
        f"${METRICS['dataset']['median_amount_fraud']:.2f} — most frauds "
        "are small, with a few large ones."
    )
    st.image(
        PROJECT_ROOT / "reports" / "figures" / "fraud_by_hour.png",
        caption="Fraud rate by hour of day",
    )
    st.image(
        PROJECT_ROOT / "reports" / "figures" / "amount_distribution.png",
        caption="Transaction amounts (log scale) by class",
    )
    st.image(
        PROJECT_ROOT / "reports" / "figures" / "v_features.png",
        caption="Mean of the most different V features, by class",
    )
    st.subheader("What each threshold costs")
    st.write(
        "A missed fraud costs its amount; a false alarm costs a $10 "
        "manual review. The cheapest threshold is 0.05, but the cost "
        "curve is almost flat — 0.50 costs only $283 more and flags 91 "
        "fewer honest customers, so 0.50 is the recommended operating "
        "threshold."
    )
    threshold_rows = []
    for row in METRICS["threshold_analysis"][BEST]:
        threshold_rows.append(
            {
                "Threshold": row["threshold"],
                "Flagged": row["true_positives"] + row["false_positives"],
                "Frauds caught": row["true_positives"],
                "Fraud money caught": f"${row['fraud_amount_caught']:,.2f}",
                "False alarms": row["false_positives"],
                "Total cost": f"${row['total_cost']:,.2f}",
            }
        )
    st.dataframe(pd.DataFrame(threshold_rows), use_container_width=True)
    st.image(
        PROJECT_ROOT / "reports" / "figures" / "threshold_cost_curve.png",
        caption="Total cost of mistakes by decision threshold",
    )
