"""Matplotlib figures used by the app."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from .data import RANGES


def histograms(frame):
    figure, axes = plt.subplots(2, 3, figsize=(10, 5.5))
    for axis, column in zip(axes.flat, RANGES):
        axis.hist(frame[column], bins=15)
        axis.set(title=column, ylabel="students")
    axes.flat[-1].axis("off")
    figure.tight_layout()
    return figure


def correlation_map(correlations):
    figure, axis = plt.subplots(figsize=(6, 4.5))
    image = axis.imshow(correlations, vmin=-1, vmax=1, cmap="coolwarm")
    axis.set_xticks(range(len(correlations)), correlations.columns, rotation=45, ha="right")
    axis.set_yticks(range(len(correlations)), correlations.index)
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    return figure


def silhouette_curve(scores):
    figure, axis = plt.subplots(figsize=(6, 3.5))
    axis.plot(scores["k"], scores["silhouette"], marker="o")
    axis.set(xlabel="number of clusters (k)", ylabel="silhouette score")
    figure.tight_layout()
    return figure


def cluster_scatter(matrix, labels):
    points = PCA(n_components=2).fit_transform(matrix)
    figure, axis = plt.subplots(figsize=(6, 4.5))
    scatter = axis.scatter(points[:, 0], points[:, 1], c=labels, cmap="tab10", vmin=0, vmax=9, s=18)
    axis.set(xlabel="PCA component 1", ylabel="PCA component 2")
    axis.legend(*scatter.legend_elements(), title="cluster")
    figure.tight_layout()
    return figure
