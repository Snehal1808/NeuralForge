from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="NeuralForge | Benchmark Studio", page_icon="🧠", layout="wide")
ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RESULTS_PATH = ROOT / "docs" / "benchmark_results.csv"
REPORT_PATH = ROOT / "docs" / "benchmark_report.md"

st.title("🧠 NeuralForge Benchmark Studio")
st.caption("Multi-seed comparison of SimCLR, BYOL and MoCo on CIFAR-10")
st.info("Exploratory benchmark: three independent pretraining seeds per method. The official CIFAR-10 test set was reused across experiments; this is not a confirmatory untouched-test evaluation.")
with st.expander("Experiment protocol and interpretation"):
    st.markdown("**Dataset:** CIFAR-10 · **Backbone:** ResNet-18 with CIFAR stem · **SSL training:** 20 epochs, batch size 128 · **Pretraining seeds:** 42, 123, 2026.\n\n**Downstream evaluation:** frozen features with a 50-epoch linear probe and cosine k-NN (k=20). Three seeds provide descriptive evidence only; this is not a universal ranking of SSL methods.")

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
METHOD_ORDER = methods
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

import altair as alt

METHOD_COLORS = {"SimCLR": "#E76F51", "MoCo": "#2A9D8F", "BYOL": "#4C78A8"}
SEED_ORDER = ["42", "123", "2026"]

left,right = st.columns(2)
with left:
    st.subheader("Mean performance")
    mean_chart = alt.Chart(view.assign(method=view["method"].astype(str))).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
        x=alt.X("method:N", sort=["SimCLR", "MoCo", "BYOL"], title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("mean_percent:Q", title="Mean score (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("method:N", scale=alt.Scale(domain=["SimCLR", "MoCo", "BYOL"], range=[METHOD_COLORS[m] for m in ["SimCLR", "MoCo", "BYOL"]]), legend=None),
        tooltip=[alt.Tooltip("method:N", title="Method"), alt.Tooltip("mean_percent:Q", title="Mean (%)", format=".2f")],
    ).properties(height=310)
    st.altair_chart(mean_chart, use_container_width=True)
    st.caption("Bars show mean performance; sample SD is reported in the results table.")
with right:
    st.subheader("Seed-wise performance")
    seed_rows = []
    for _, row in view.iterrows():
        for seed, column in [("42", "seed_42"), ("123", "seed_123"), ("2026", "seed_2026")]:
            seed_rows.append({"method": str(row["method"]), "seed": seed, "score": float(row[column])})
    seed_frame = pd.DataFrame(seed_rows)
    seed_chart = alt.Chart(seed_frame).mark_line(point=alt.OverlayMarkDef(filled=True, size=85), strokeWidth=3).encode(
        x=alt.X("seed:N", sort=["42", "123", "2026"], title="Pretraining seed", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("score:Q", title="Score (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("method:N", scale=alt.Scale(domain=["SimCLR", "MoCo", "BYOL"], range=[METHOD_COLORS[m] for m in ["SimCLR", "MoCo", "BYOL"]]), legend=alt.Legend(title="Method", orient="bottom")),
        detail="method:N",
        tooltip=[alt.Tooltip("method:N", title="Method"), alt.Tooltip("seed:N", title="Seed"), alt.Tooltip("score:Q", title="Score (%)", format=".2f")],
    ).properties(height=310)
    st.altair_chart(seed_chart, use_container_width=True)
    st.caption("Seeds are categorical identifiers, shown in the fixed order 42, 123, 2026.")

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
    st.download_button("Download benchmark report (Markdown)", report, "neuralforge_benchmark_report.md", "text/markdown")
else:
    st.warning("docs/benchmark_report.md not found.")
PDF_REPORT_PATH = ROOT / "docs" / "NeuralForge_Report.pdf"
if PDF_REPORT_PATH.exists():
    st.download_button("Download research report (PDF)", PDF_REPORT_PATH.read_bytes(), "NeuralForge_Report.pdf", "application/pdf")
st.caption("Three seeds provide descriptive evidence only. Sample standard deviations are not significance tests.")


# ---------------------------------------------------------------------------
# Representation playground: checkpoint-backed feature consistency
# ---------------------------------------------------------------------------
st.divider()
st.header("Representation Playground")
st.write(
    "Upload a CIFAR-10-sized image and one or more trained SSL checkpoints. "
    "The playground extracts the frozen encoder representation and measures "
    "how similar it remains after a horizontal flip."
)

with st.expander("How this experiment works", expanded=False):
    st.markdown(
        """
        1. The uploaded image is resized to 32 × 32 and normalized with CIFAR-10 statistics.
        2. Each selected checkpoint is loaded into its matching ResNet-18 SSL architecture.
        3. The encoder extracts features for the original image and its horizontal flip.
        4. Cosine similarity between the two feature vectors is reported as a simple
           representation-consistency diagnostic.

        Higher similarity means the representation changed less under this particular
        transformation. It is **not** a classification confidence score or proof that
        one method has universally better representations.
        """
    )

@st.cache_resource(show_spinner="Loading SSL encoder…")
def load_ssl_encoder(method: str, checkpoint_bytes: bytes):
    import io
    import torch
    from neuralforge.models.simclr import SimCLR
    from neuralforge.models.byol import BYOL
    from neuralforge.models.moco import MoCo

    constructors = {
        "SimCLR": lambda: SimCLR(
            backbone="resnet18", projection_dim=128, hidden_dim=512, image_size=32
        ),
        "BYOL": lambda: BYOL(
            backbone="resnet18", projection_dim=256, hidden_dim=512,
            predictor_hidden_dim=512, image_size=32, base_momentum=0.996
        ),
        "MoCo": lambda: MoCo(
            backbone="resnet18", projection_dim=128, queue_size=4096,
            momentum=0.999, image_size=32
        ),
    }
    model = constructors[method]()
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict(state, strict=True)
    model.eval()

    if method == "SimCLR":
        encoder = model.encoder
    elif method == "BYOL":
        encoder = model.online_encoder
    else:
        encoder = model.query_encoder
    encoder.eval()
    return encoder


def extract_consistency(encoder, image):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms

    image = image.convert("RGB").resize((32, 32))
    flipped = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    x1 = transform(image).unsqueeze(0)
    x2 = transform(flipped).unsqueeze(0)
    with torch.inference_mode():
        z1 = F.normalize(encoder(x1), dim=1)
        z2 = F.normalize(encoder(x2), dim=1)
        similarity = F.cosine_similarity(z1, z2).item()
    return similarity, z1.squeeze(0).cpu().numpy()


uploaded_image = st.file_uploader(
    "Upload an image for representation analysis",
    type=["png", "jpg", "jpeg"],
    key="representation_image",
)
checkpoint_columns = st.columns(3)
checkpoint_uploads = {}
for column, method in zip(checkpoint_columns, methods):
    with column:
        checkpoint_uploads[method] = st.file_uploader(
            f"{method} best checkpoint (.pt)",
            type=["pt"],
            key=f"representation_checkpoint_{method.lower()}",
            help="Use the matching *_best.pt checkpoint from your NeuralForge training run.",
        )

if uploaded_image is not None:
    from PIL import Image
    image = Image.open(uploaded_image).convert("RGB")
    st.image(image, caption="Uploaded input image", width=220)

    selected_uploads = {
        method: uploaded
        for method, uploaded in checkpoint_uploads.items()
        if uploaded is not None
    }
    if not selected_uploads:
        st.info("Upload at least one trained checkpoint to run representation analysis.")
    elif st.button("Analyse representations", type="primary"):
        scores = []
        feature_rows = []
        progress = st.progress(0, text="Preparing representation analysis…")
        for index, (method, uploaded) in enumerate(selected_uploads.items(), start=1):
            try:
                encoder = load_ssl_encoder(method, uploaded.getvalue())
                similarity, features = extract_consistency(encoder, image)
                scores.append({"Method": method, "Flip consistency (cosine)": similarity})
                feature_rows.append({
                    "Method": method,
                    "Feature dimension": int(features.shape[0]),
                    "L2 norm": float((features ** 2).sum() ** 0.5),
                })
            except Exception as exc:
                st.error(
                    f"{method} checkpoint could not be loaded or evaluated. "
                    f"Check that it is the matching NeuralForge ResNet-18 checkpoint. Details: {exc}"
                )
            progress.progress(
                index / len(selected_uploads),
                text=f"Processed {method} ({index}/{len(selected_uploads)})",
            )
        progress.empty()

        if scores:
            score_frame = pd.DataFrame(scores)
            st.subheader("Representation consistency")
            st.dataframe(
                score_frame.style.format({"Flip consistency (cosine)": "{:.4f}"}),
                use_container_width=True,
                hide_index=True,
            )
            score_chart = (
                alt.Chart(score_frame)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Method:N", sort=METHOD_ORDER, title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y(
                        "Flip consistency (cosine):Q",
                        scale=alt.Scale(domain=[-1, 1]),
                        title="Cosine similarity",
                    ),
                    color=alt.Color(
                        "Method:N",
                        scale=alt.Scale(
                            domain=METHOD_ORDER,
                            range=[METHOD_COLORS[m] for m in METHOD_ORDER],
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("Method:N"),
                        alt.Tooltip("Flip consistency (cosine):Q", format=".4f"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(score_chart, use_container_width=True)
            st.caption(
                "This is a single-image, single-transformation diagnostic. "
                "Do not interpret it as an accuracy metric or as a replacement for the benchmark."
            )
            st.download_button(
                "Download representation analysis CSV",
                data=score_frame.to_csv(index=False).encode("utf-8"),
                file_name="neuralforge_representation_consistency.csv",
                mime="text/csv",
            )




# ---------------------------------------------------------------------------
# Batch representation consistency analysis
# ---------------------------------------------------------------------------
st.divider()
st.header("Batch Representation Analysis")
st.write(
    "Evaluate flip consistency across a collection of images. This provides "
    "a more informative descriptive summary than a single-image example, "
    "while remaining a transformation-consistency diagnostic rather than an accuracy benchmark."
)
batch_images = st.file_uploader(
    "Upload multiple images (PNG/JPG)",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
    key="batch_representation_images",
)
if batch_images and any(upload is not None for upload in checkpoint_uploads.values()):
    if st.button("Analyse image batch", key="run_batch_consistency"):
        from PIL import Image
        batch_rows = []
        batch_methods = {
            method: upload
            for method, upload in checkpoint_uploads.items()
            if upload is not None
        }
        batch_progress = st.progress(0, text="Starting batch analysis…")
        total = len(batch_methods) * len(batch_images)
        completed = 0
        for method, checkpoint_file in batch_methods.items():
            try:
                encoder = load_ssl_encoder(method, checkpoint_file.getvalue())
            except Exception as exc:
                st.error(f"{method} checkpoint could not be loaded: {exc}")
                completed += len(batch_images)
                batch_progress.progress(min(completed / max(total, 1), 1.0))
                continue
            for image_file in batch_images:
                try:
                    image_obj = Image.open(image_file).convert("RGB")
                    similarity, _ = extract_consistency(encoder, image_obj)
                    batch_rows.append({
                        "Image": image_file.name,
                        "Method": method,
                        "Flip consistency (cosine)": float(similarity),
                    })
                except Exception as exc:
                    st.warning(f"Skipped {image_file.name} for {method}: {exc}")
                completed += 1
                batch_progress.progress(
                    min(completed / max(total, 1), 1.0),
                    text=f"Processed {completed}/{total} image-method pairs",
                )
        batch_progress.empty()
        if batch_rows:
            batch_df = pd.DataFrame(batch_rows)
            summary_df = (
                batch_df.groupby("Method")["Flip consistency (cosine)"]
                .agg(["count", "mean", "std", "median"])
                .reset_index()
                .rename(columns={
                    "count": "Images",
                    "mean": "Mean cosine",
                    "std": "Sample SD",
                    "median": "Median cosine",
                })
            )
            st.subheader("Batch summary")
            st.dataframe(
                summary_df.style.format({
                    "Mean cosine": "{:.4f}",
                    "Sample SD": "{:.4f}",
                    "Median cosine": "{:.4f}",
                }, na_rep="—"),
                use_container_width=True,
                hide_index=True,
            )
            batch_chart = (
                alt.Chart(batch_df)
                .mark_boxplot(extent="min-max")
                .encode(
                    x=alt.X("Method:N", sort=METHOD_ORDER, title=None),
                    y=alt.Y("Flip consistency (cosine):Q", scale=alt.Scale(domain=[-1, 1])),
                    color=alt.Color(
                        "Method:N",
                        scale=alt.Scale(
                            domain=METHOD_ORDER,
                            range=[METHOD_COLORS[m] for m in METHOD_ORDER],
                        ),
                        legend=None,
                    ),
                    tooltip=["Method:N", "Flip consistency (cosine):Q"],
                )
                .properties(height=320)
            )
            st.altair_chart(batch_chart, use_container_width=True)
            st.caption(
                "Each point is one uploaded image. Results depend on the selected image collection "
                "and horizontal-flip transformation; they are not class accuracy or calibrated confidence."
            )
            st.download_button(
                "Download per-image batch results",
                batch_df.to_csv(index=False).encode("utf-8"),
                "neuralforge_batch_representation_results.csv",
                "text/csv",
            )
            st.download_button(
                "Download batch summary",
                summary_df.to_csv(index=False).encode("utf-8"),
                "neuralforge_batch_representation_summary.csv",
                "text/csv",
            )
elif batch_images:
    st.info("Upload at least one SSL checkpoint above to analyse the image batch.")
