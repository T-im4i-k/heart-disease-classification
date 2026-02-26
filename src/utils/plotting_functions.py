"""Plotting utilities for common data visualizations using plotly."""

import pandas as pd
import plotly.graph_objects as go


def plot_pie(labels: pd.Series, values: pd.Series, title: str, **kwargs) -> go.Figure:
    """Create a donut chart with labeled segments."""
    fig: go.Figure = go.Figure(
        data=[go.Pie(labels=labels, values=values, hole=0.65, **kwargs)]
    )

    fig.update_layout(
        title=title,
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
