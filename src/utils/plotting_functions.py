"""Plotting utilities for common data visualizations using plotly."""

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.tree import plot_tree


def plot_pie(labels: pd.Series, values: pd.Series, title: str, **kwargs) -> go.Figure:
    """Create a donut chart with labeled segments."""
    fig: go.Figure = go.Figure(
        data=[go.Pie(labels=labels, values=values, hole=0.65, **kwargs)]
    )

    fig.update_layout(
        title=title,
    )

    return fig


def plot_hist(data: pd.Series, title: str, xlabel: str, ylabel: str, **kwargs):
    """Create a histogram plot."""
    fig = px.histogram(x=data, title=title, **kwargs)

    fig.update_traces(
        marker_line_width=1,
        marker_line_color="white",
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title=xlabel,
        yaxis_title=ylabel,
    )

    return fig


def plot_bar(x, y, title: str, xlabel: str, ylabel: str, **kwargs):
    """Create a bar plot with labels."""
    fig = px.bar(x=x, y=y, title=title, **kwargs)

    fig.update_layout(
        showlegend=False,
        xaxis_title=xlabel,
        yaxis_title=ylabel,
    )

    return fig


def plot_roc_curve(fpr, tpr, title: str, **kwargs) -> go.Figure:
    """Generate ROC curve plot with diagonal reference line."""
    fig: go.Figure = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color="gray", width=2, dash="dash"),
            hoverinfo="none",
            showlegend=False,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name="ROC curve",
            hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
            fill="tozeroy",
            **kwargs,
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis=dict(range=[-0.01, 1.01]),
        yaxis=dict(range=[-0.01, 1.01]),
        width=800,
        height=700,
    )

    return fig


def _patch_dtree_bin_classifier_box_colors(
    annotations, negative_class_color, positive_class_color
):
    """Modify decision tree node colors based on predicted class."""
    DTREE_GRAY = (0.5019607843137255, 0.5019607843137255, 0.5019607843137255, 1.0)

    for annotation in annotations:
        patch = annotation.get_bbox_patch()
        if patch is not None:
            color = patch.get_facecolor()
            if color == DTREE_GRAY:
                continue

            r, g, b = color[0], color[1], color[2]
            saturation = 1 - min(r, g, b)

            if r > b:
                new_color = (
                    1 - saturation * (1 - negative_class_color[0]),
                    1 - saturation * (1 - negative_class_color[1]),
                    1 - saturation * (1 - negative_class_color[2]),
                    1.0,
                )
            else:
                new_color = (
                    1 - saturation * (1 - positive_class_color[0]),
                    1 - saturation * (1 - positive_class_color[1]),
                    1 - saturation * (1 - positive_class_color[2]),
                    1.0,
                )

            patch.set_facecolor(new_color)


def plot_dtree_bin_classifier(
    tree: object,
    feature_names: list,
    class_names: list,
    ax,
    negative_class_color,
    positive_class_color,
    **kwargs
):
    """Visualize binary classifier decision tree with custom class colors."""
    annotations = plot_tree(
        tree, feature_names=feature_names, class_names=class_names, ax=ax, **kwargs
    )

    _patch_dtree_bin_classifier_box_colors(
        annotations, negative_class_color, positive_class_color
    )

    return ax
