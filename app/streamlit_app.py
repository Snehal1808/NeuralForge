from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="NeuralForge | Benchmark Studio", page_icon="🧠", layout="wide")
ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "docs" / "benchmark_results.csv"
REPORT_PATH = ROOT / "docs" / "benchmark_report.md"

st.title("🧠 NeuralForge Benchmark Studio")
st.caption("Multi-seed comparison of SimCLR, BYOL and MoCo on CIFAR-10")
st.info("Exploratory benchmark: three independent pretraining seeds per method. The official CIFAR-10 test set was reused across experiments; this is not a confirmatory untouched-test evaluation.")

@st.cache_data
def load_results(path, modified):
    df = pd.read_csv(path)
    required = {"method","evaluation","metric","seed_42","seed_123","seed_2026","mean_percent","sample_sd_pp"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing benchmark columns: {sorted(missing)}")
    return df

if not RESULTS_PATH.exists():
    st.error(f"Benchmark CSV not found: {RESULTS_PATH}")
    st.stop()
try:
    results = load_results(str(RESULTS_PATH), RESULTS_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not load results: {exc}")
    st.stop()

methods = ["SimCLR","MoCo","BYOL"]
results = results[results.method.isin(methods)].copy()
results["method"] = pd.Categorical(results["method"], categories=methods, ordered=True)

st.sidebar.header("Dashboard filters")
evaluations = list(results["evaluation"].drop_duplicates())
evaluation = st.sidebar.selectbox("Downstream evaluation", evaluations)
metric = st.sidebar.selectbox("Metric", ["Accuracy","Macro-F1"])
view = results[(results.evaluation == evaluation) & (results.metric == metric)].sort_values("method")
if view.empty:
    st.warning("No rows match these filters.")
    st.stop()

best = view.sort_values("mean_percent", ascending=False).iloc[0]
a,b,c,d = st.columns(4)
a.metric("Top method", str(best["method"]))
b.metric("Mean score", f'{best["mean_percent"]:.2f}%')
c.metric("Across-seed SD", f'{best["sample_sd_pp"]:.2f} pp')
d.metric("Pretraining seeds", "3")

left,right = st.columns(2)
with left:
    st.subheader("Mean performance")
    st.bar_chart(view.set_index("method")[["mean_percent"]].rename(columns={"mean_percent":"Mean score (%)"}))
    st.caption("Bars show the mean; sample SD is reported in the table.")
with right:
    st.subheader("Seed-wise performance")
    seed_data = view.set_index("method")[["seed_42","seed_123","seed_2026"]].T
    seed_data.index = ["42","123","2026"]
    seed_data.index.name = "Pretraining seed"
    st.line_chart(seed_data)
    st.caption("Seed values are identifiers, not a continuous numerical scale.")

st.subheader("Selected results")
table = view[["method","evaluation","metric","mean_percent","sample_sd_pp","seed_42","seed_123","seed_2026"]].rename(columns={
    "method":"Method","evaluation":"Evaluation","metric":"Metric","mean_percent":"Mean (%)",
    "sample_sd_pp":"Sample SD (pp)","seed_42":"Seed 42 (%)","seed_123":"Seed 123 (%)","seed_2026":"Seed 2026 (%)"
})
st.dataframe(table.style.format({col:"{:.2f}" for col in table.columns if col.endswith("(%)") or col=="Sample SD (pp)"}), use_container_width=True, hide_index=True)
st.download_button("Download complete benchmark CSV", RESULTS_PATH.read_bytes(), "neuralforge_benchmark_results.csv", "text/csv")

st.divider()
st.subheader("All-method comparison")
all_rows = results.copy()
all_rows["Mean ± SD"] = all_rows.apply(lambda r: f'{r["mean_percent"]:.2f} ± {r["sample_sd_pp"]:.2f}', axis=1)
pivot = all_rows.pivot(index="method", columns=["evaluation","metric"], values="Mean ± SD").reindex(methods)
st.dataframe(pivot, use_container_width=True)

st.divider()
st.subheader("Training curves")
st.write("Training curves are not included in the aggregate CSV. Upload an epoch-level CSV with epoch and loss columns to inspect an individual run.")
uploaded = st.file_uploader("Optional training metrics CSV", type=["csv"])
if uploaded is not None:
    try:
        training = pd.read_csv(uploaded)
        if not {"epoch","loss"}.issubset(training.columns):
            st.error("CSV must contain epoch and loss columns.")
        else:
            training = training.sort_values("epoch")
            st.line_chart(training.set_index("epoch")[["loss"]])
            st.dataframe(training, use_container_width=True)
    except Exception as exc:
        st.error(f"Could not read training CSV: {exc}")

st.divider()
st.subheader("Research report")
if REPORT_PATH.exists():
    report = REPORT_PATH.read_text(encoding="utf-8")
    with st.expander("Read benchmark report"):
        st.markdown(report)
    st.download_button("Download research report", report, "neuralforge_benchmark_report.md", "text/markdown")
else:
    st.warning("docs/benchmark_report.md not found.")
st.caption("Three seeds provide descriptive evidence only. Sample standard deviations are not significance tests.")
