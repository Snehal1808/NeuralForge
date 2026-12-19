
import os
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import numpy as np

def plot_embedding(features, labels, method="tsne", output_path=None, max_points=3000, seed=42):
    if len(features) > max_points:
        rng=np.random.default_rng(seed); idx=rng.choice(len(features), max_points, replace=False)
        features, labels=features[idx], labels[idx]
    x=StandardScaler().fit_transform(features)
    if method.lower()=="tsne":
        reducer=TSNE(n_components=2, init="pca", learning_rate="auto", random_state=seed,
                     perplexity=min(30, max(5, (len(x)-1)//3)))
    elif method.lower()=="umap":
        try:
            import umap
        except ImportError as e:
            raise ImportError("Install umap-learn to use UMAP") from e
        reducer=umap.UMAP(n_components=2, random_state=seed)
    else:
        raise ValueError("method must be tsne or umap")
    emb=reducer.fit_transform(x)
    plt.figure(figsize=(9,7))
    sc=plt.scatter(emb[:,0],emb[:,1],c=labels,s=8,cmap="tab10",alpha=.75)
    plt.title(f"{method.upper()} feature visualization"); plt.colorbar(sc)
    plt.tight_layout()
    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".",exist_ok=True); plt.savefig(output_path,dpi=180)
    return emb
