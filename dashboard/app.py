import streamlit as st
import pandas as pd
import numpy as np
import os, io, base64, time
import matplotlib.pyplot as plt
import seaborn as sns
from utils import (
    load_binary_model, load_multiclass_models,
    predict_binary, predict_multiclass, load_sample_data,
    CLASS_NAMES_MULTI, BINARY_CLASS_NAMES, SCENARIO_TO_CLASS
)

st.set_page_config(page_title="Smart Grid Cyber Attack Detection", page_icon="🛡️", layout="wide")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS_DIR = os.path.join(ROOT, "figures")

@st.cache_resource
def init_models():
    bin_model, bin_scaler = load_binary_model()
    multi_models, multi_scaler, multi_indices = load_multiclass_models()
    return bin_model, bin_scaler, multi_models, multi_scaler, multi_indices

with st.spinner("Loading models... (first load may take ~30s)"):
    bin_model, bin_scaler, multi_models, multi_scaler, multi_indices = init_models()

# ─── Sidebar ────────────────────────────────────────
with st.sidebar:
    st.title("⚡ Smart Grid Cyber Attack Detection")
    st.markdown("---")
    st.header("📊 Project Overview")
    st.markdown(
        "Detect cyber attacks in smart grid PMU data using a two-stage ML pipeline. "
        "**Binary** classifier detects Attack vs Normal, then **Multiclass** (5-class) "
        "identifies the attack type."
    )
    st.header("📖 Instructions")
    st.markdown(
        "1. Go to **Upload & Predict** tab\n"
        "2. Upload a CSV (128 feature columns, no marker) or click **Load Sample Test Data**\n"
        "3. View binary verdict, then multiclass prediction for attacks\n"
        "4. Use **Batch Results** tab for bulk analysis\n"
        "5. Download results as CSV"
    )
    st.header("🎯 Performance Summary")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Binary Accuracy", "98.01%", delta="XGBoost")
        st.metric("Binary F1", "0.9894")
    with col2:
        st.metric("Multi Accuracy", "69.66%", delta="Ensemble")
        st.metric("Multi Macro F1", "0.6475")
    st.markdown("---")
    st.caption("Smart Grid Cyber Attack Detection • 2026")

# ─── Tabs ───────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📥 Upload & Predict", "📊 Batch Results", "ℹ️ Model Info"])

# ─── TAB 1: Upload & Predict ────────────────────────
with tab1:
    st.header("Upload & Predict")
    st.markdown("Upload a CSV with **128 feature columns** (same format as training data, no marker column).")

    uploaded = st.file_uploader("Choose a CSV file", type="csv", key="single_upload")
    load_sample = st.button("📥 Load Sample Test Data", width="stretch")

    df_input = None
    source_label = None

    if load_sample:
        sample_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_test_data.csv")
        if os.path.exists(sample_path):
            df_input = pd.read_csv(sample_path)
            source_label = f"Loaded sample_test_data.csv ({len(df_input)} rows)"
            st.success(source_label)
        else:
            st.error("sample_test_data.csv not found in dashboard/ directory.")
    elif uploaded is not None:
        df_input = pd.read_csv(uploaded)
        source_label = f"Uploaded: {uploaded.name} ({len(df_input)} rows)"
        st.success(source_label)

    if df_input is not None:
        required = 128
        if df_input.shape[1] != required:
            st.error(f"Expected {required} feature columns, got {df_input.shape[1]}. Ensure no marker column.")
            st.stop()

        # Check for inf/nan
        inf_mask = np.isinf(df_input.values).any(axis=1)
        nan_mask = df_input.isna().any(axis=1)
        if inf_mask.any() or nan_mask.any():
            st.warning(f"Found {inf_mask.sum()} rows with inf, {nan_mask.sum()} with NaN. Cleaning...")
            clean_mask = ~(inf_mask | nan_mask)
            df_input = df_input[clean_mask].reset_index(drop=True)
            if len(df_input) == 0:
                st.error("No valid rows after cleaning.")
                st.stop()
            st.info(f"{len(df_input)} rows remaining after cleaning.")

        with st.spinner("Running binary classification..."):
            bin_classes, bin_confs, bin_probas = predict_binary(bin_model, bin_scaler, df_input)

        results = []
        for i in range(len(df_input)):
            is_attack = bin_classes[i] == "Attack"
            row_result = {
                "Row": i + 1,
                "Binary Verdict": "✅ Normal" if not is_attack else "⚠️ Attack",
                "Binary Confidence": f"{bin_confs[i]:.4f}",
            }
            if is_attack:
                row_result["Attack Type"] = "Classifying..."
                row_result["Attack Confidence"] = ""
            else:
                row_result["Attack Type"] = "—"
                row_result["Attack Confidence"] = "—"
            results.append(row_result)

        # Multiclass for attack rows
        attack_indices = [i for i, c in enumerate(bin_classes) if c == "Attack"]

        if attack_indices:
            with st.spinner(f"Running multiclass classification on {len(attack_indices)} attack row(s)..."):
                df_attack = df_input.iloc[attack_indices].reset_index(drop=True)
                multi_classes, multi_confs, _ = predict_multiclass(
                    multi_models, multi_scaler, multi_indices, df_attack
                )
            for j, orig_idx in enumerate(attack_indices):
                results[orig_idx]["Attack Type"] = multi_classes[j]
                results[orig_idx]["Attack Confidence"] = f"{multi_confs[j]:.4f}"

        result_df = pd.DataFrame(results)

        # Summary metrics
        attack_count = sum(1 for r in results if r["Binary Verdict"] == "⚠️ Attack")
        normal_count = len(results) - attack_count

        col1, col2, col3 = st.columns(3)
        col1.metric("🔢 Total Rows", len(results))
        col2.metric("⚠️ Attacks Detected", attack_count)
        col3.metric("✅ Normal", normal_count)

        st.subheader("Prediction Results")
        st.dataframe(result_df, width="stretch", hide_index=True)

        # Per-row details
        if attack_count > 0:
            st.subheader("Attack Details")
            attack_df = result_df[result_df["Binary Verdict"] == "⚠️ Attack"].copy()
            st.dataframe(attack_df, width="stretch", hide_index=True)

        csv_out = result_df.to_csv(index=False)
        b64 = base64.b64encode(csv_out.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="predictions.csv">📥 Download Results as CSV</a>'
        st.markdown(href, unsafe_allow_html=True)

# ─── TAB 2: Batch Results ───────────────────────────
with tab2:
    st.header("Batch Results")
    st.markdown(
        "Upload multiple CSVs or a single CSV with many rows. Results shown in a "
        "color-coded table where **⚠️ Attack** rows are highlighted."
    )

    batch_file = st.file_uploader("Upload CSV for batch prediction", type="csv", key="batch_upload")

    if batch_file is not None:
        df_batch = pd.read_csv(batch_file)
        required = 128
        if df_batch.shape[1] != required:
            st.error(f"Expected {required} feature columns, got {df_batch.shape[1]}.")
            st.stop()

        inf_mask = np.isinf(df_batch.values).any(axis=1)
        nan_mask = df_batch.isna().any(axis=1)
        if inf_mask.any() or nan_mask.any():
            clean_mask = ~(inf_mask | nan_mask)
            df_batch = df_batch[clean_mask].reset_index(drop=True)
            st.warning(f"Cleaned {inf_mask.sum() + nan_mask.sum()} problematic rows.")

        with st.spinner("Running binary + multiclass pipeline..."):
            bin_classes, bin_confs, _ = predict_binary(bin_model, bin_scaler, df_batch)
            attack_idx = [i for i, c in enumerate(bin_classes) if c == "Attack"]

            multi_classes_all = ["—"] * len(df_batch)
            multi_confs_all = [""] * len(df_batch)

            if attack_idx:
                df_att = df_batch.iloc[attack_idx].reset_index(drop=True)
                mc, mcf, _ = predict_multiclass(multi_models, multi_scaler, multi_indices, df_att)
                for j, idx in enumerate(attack_idx):
                    multi_classes_all[idx] = mc[j]
                    multi_confs_all[idx] = f"{mcf[j]:.4f}"

        rows = []
        for i in range(len(df_batch)):
            is_attack = bin_classes[i] == "Attack"
            rows.append({
                "Row": i + 1,
                "Binary Verdict": "✅ Normal" if not is_attack else "⚠️ Attack",
                "Binary Confidence": f"{bin_confs[i]:.4f}",
                "Attack Type": multi_classes_all[i],
                "Attack Confidence": multi_confs_all[i],
            })

        batch_df = pd.DataFrame(rows)

        def highlight_row(row):
            if "⚠️" in str(row["Binary Verdict"]):
                return ["background-color: #ffcccc"] * len(row)
            return [""] * len(row)

        attack_total = sum(1 for r in rows if "⚠️" in r["Binary Verdict"])
        normal_total = len(rows) - attack_total

        c1, c2, c3 = st.columns(3)
        c1.metric("🔢 Total Rows", len(rows))
        c2.metric("⚠️ Attacks Detected", attack_total)
        c3.metric("✅ Normal", normal_total)

        st.subheader("Batch Results Table")
        styled = batch_df.style.apply(highlight_row, axis=1)
        st.dataframe(styled, width="stretch", hide_index=True)

        csv_out = batch_df.to_csv(index=False)
        b64 = base64.b64encode(csv_out.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="batch_predictions.csv">📥 Download Batch Results as CSV</a>'
        st.markdown(href, unsafe_allow_html=True)

# ─── TAB 3: Model Info ──────────────────────────────
with tab3:
    st.header("Model Information")

    st.subheader("🔹 Binary Classifier (Attack vs Normal)")
    st.markdown("**Best Model: XGBoost** — Accuracy: **98.01%** | F1: **0.9894** | ROC AUC: **0.9872**")
    st.markdown("Training time: **3.8s** — 15K stratified sample, 80/20 split")
    st.markdown("**Confusion Matrix:**")

    bin_cm_path = os.path.join(FIGS_DIR, "binary_confusion_matrix.png")
    bin_roc_path = os.path.join(FIGS_DIR, "binary_roc_curve.png")
    if os.path.exists(bin_cm_path):
        st.image(bin_cm_path, width=500)
    if os.path.exists(bin_roc_path):
        st.image(bin_roc_path, width=500)

    st.markdown("---")

    st.subheader("🔹 Multiclass Classifier (5-Class)")
    st.markdown("**Best Model: Voting Ensemble (RF + XGBoost + LightGBM)**")
    st.markdown("Accuracy: **69.66%** | Macro F1: **0.6475**")
    st.markdown("Training times: RF=44.2s, XGBoost=~120s, LightGBM=15.7s, Ensemble=1.66s")

    multi_cm_path = os.path.join(FIGS_DIR, "multiclass_confusion_matrix.png")
    multi_cm_norm_path = os.path.join(FIGS_DIR, "multiclass_confusion_matrix_normalized.png")
    if os.path.exists(multi_cm_path):
        st.image(multi_cm_path, width=600)
    if os.path.exists(multi_cm_norm_path):
        st.image(multi_cm_norm_path, width=600)

    comp_chart_path = os.path.join(FIGS_DIR, "model_comparison_chart.png")
    if os.path.exists(comp_chart_path):
        st.image(comp_chart_path, width=700)

    st.markdown("---")

    st.subheader("Per-Class Accuracy (Ensemble)")
    per_class = {
        "Class": ["No_Event", "Relay_Setting_Change", "Natural_Event", "Data_Injection", "Remote_Tripping_Command"],
        "Accuracy": ["87.6%", "82.8%", "61.0%", "49.4%", "40.3%"],
        "Support": ["843", "7,147", "3,504", "1,834", "1,672"],
    }
    st.dataframe(pd.DataFrame(per_class), width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("Datasets & Methodology")
    st.markdown(
        "- **Source**: UAH/ORNL Power System Dataset — 15 CSV files\n"
        "- **Features**: 128 PMU measurements (PA:Z columns)\n"
        "- **Classes**: No_Event(41), Natural_Event(1-6,13,14), Data_Injection(7-12), "
        "Remote_Tripping_Command(15-20), Relay_Setting_Change(21-30,35-40)\n"
        "- **Sample**: 15,000 stratified rows (inf cleaned: 1,229 removed)\n"
        "- **Models**: Random Forest, XGBoost, LightGBM → Voting Ensemble\n"
        "- **Feature Selection**: RF 95% cumulative importance → 128→86 features"
    )
