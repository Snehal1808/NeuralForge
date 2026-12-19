
import streamlit as st
import pandas as pd
from pathlib import Path
import json

st.set_page_config(page_title="NeuralForge Research Studio", page_icon="🧠", layout="wide")
st.title("🧠 NeuralForge Research Studio")
st.caption("Self-supervised representation learning: SimCLR · BYOL · MoCo")
st.info("Research dashboard scaffold. Populate outputs/results with actual experiment results; no benchmark values are fabricated.")

results_dir=Path("outputs/results")
tabs=st.tabs(["Overview","Benchmark results","Training metrics","Project guide"])
with tabs[0]:
    c1,c2,c3=st.columns(3)
    c1.metric("Algorithms","3"); c2.metric("Evaluation methods","3+"); c3.metric("Datasets","3")
    st.markdown("Compare learned visual representations from unlabeled images and evaluate downstream label efficiency.")
with tabs[1]:
    files=list(results_dir.glob("*.csv")) if results_dir.exists() else []
    if files:
        selected=st.selectbox("Choose results file",[str(x) for x in files])
        df=pd.read_csv(selected); st.dataframe(df,use_container_width=True)
        numeric=[c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if numeric: st.bar_chart(df.set_index(df.columns[0])[numeric])
    else:
        st.warning("No result CSVs found yet. Run training and evaluation notebooks first.")
with tabs[2]:
    p=results_dir/"training_metrics.csv"
    if p.exists():
        df=pd.read_csv(p); st.dataframe(df,use_container_width=True)
        if "loss" in df: st.line_chart(df.set_index("epoch")["loss"])
    else: st.write("Training metrics will appear here after a run.")
with tabs[3]:
    st.markdown("""
    1. Run notebooks in `notebooks/` in numerical order.
    2. Train each self-supervised method.
    3. Evaluate the frozen encoder using linear probing and k-NN.
    4. Compare label fractions and generate t-SNE/UMAP plots.
    5. Keep test data out of training and model selection.
    """)
