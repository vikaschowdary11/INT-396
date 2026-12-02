"""Interactive Plotly visualizations for SchemeMatch (Dark Navy & Blue theme)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import config


def _apply_theme(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=config.THEME["text_primary"])),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 34, 64, 0.65)",
        font=dict(color=config.THEME["text_primary"], family="Inter, Segoe UI, sans-serif"),
        height=height,
        margin=dict(l=30, r=20, t=48, b=35),
        legend=dict(
            bgcolor="rgba(10, 22, 40, 0.6)",
            bordercolor=config.THEME["border"],
            borderwidth=1,
            font=dict(size=11),
        ),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.2)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.2)"),
    )
    return fig


def plot_state_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df["State"].value_counts().reset_index()
    counts.columns = ["State", "Applicants"]
    fig = px.bar(
        counts,
        x="Applicants",
        y="State",
        orientation="h",
        color="Applicants",
        color_continuous_scale=["#1E3A8A", "#3B82F6", "#06B6D4"],
    )
    fig.update_layout(coloraxis_showscale=False, yaxis=dict(categoryorder="total ascending"))
    return _apply_theme(fig, "Beneficiary Distribution by State", height=390)


def plot_occupation_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df["Occupation"].value_counts().reset_index()
    counts.columns = ["Occupation", "Applicants"]
    fig = px.bar(
        counts,
        x="Applicants",
        y="Occupation",
        orientation="h",
        color_discrete_sequence=[config.THEME["accent_cyan"]],
    )
    fig.update_layout(yaxis=dict(categoryorder="total ascending"))
    return _apply_theme(fig, "Occupation Distribution", height=390)


def plot_income_distribution(df: pd.DataFrame) -> go.Figure:
    clean = df.dropna(subset=["Annual_Income"])
    fig = px.histogram(
        clean,
        x="Annual_Income",
        nbins=40,
        color_discrete_sequence=[config.THEME["accent_blue"]],
    )
    fig.update_xaxes(title_text="Annual Household Income (INR)")
    fig.update_yaxes(title_text="Applicants")
    return _apply_theme(fig, "Annual Household Income Distribution", height=350)


def plot_rural_urban_comparison(df: pd.DataFrame) -> go.Figure:
    counts = df["Residence_Type"].value_counts().reset_index()
    counts.columns = ["Residence_Type", "Applicants"]
    fig = px.pie(
        counts,
        names="Residence_Type",
        values="Applicants",
        hole=0.55,
        color_discrete_sequence=[config.THEME["accent_blue"], config.THEME["accent_cyan"]],
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return _apply_theme(fig, "Rural vs. Urban Distribution", height=350)


def plot_cluster_sizes(profiles_df: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        profiles_df,
        x="segment_name",
        y="count",
        color="segment_name",
        text="count",
        color_discrete_sequence=config.THEME["chart_palette"],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title="Beneficiary Segment", yaxis_title="Applicants")
    return _apply_theme(fig, "Cluster Size & Segment Distribution", height=380)


def plot_elbow_curve(elbow_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=elbow_df["k"],
            y=elbow_df["Inertia"],
            mode="lines+markers",
            name="Inertia (WCSS)",
            line=dict(color=config.THEME["accent_blue"], width=3),
            marker=dict(size=8),
        )
    )
    fig.update_xaxes(title_text="Number of Clusters (k)", dtick=1)
    fig.update_yaxes(title_text="Within-Cluster Sum of Squares (Inertia)")
    return _apply_theme(fig, "Elbow Method: Inertia vs. Number of Clusters (k)", height=360)


def plot_silhouette_by_k(elbow_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=elbow_df["k"],
            y=elbow_df["Silhouette_Score"],
            mode="lines+markers",
            name="Silhouette Score",
            line=dict(color=config.THEME["accent_emerald"], width=3),
            marker=dict(size=8),
        )
    )
    fig.update_xaxes(title_text="Number of Clusters (k)", dtick=1)
    fig.update_yaxes(title_text="Silhouette Score")
    return _apply_theme(fig, "Silhouette Score Across Candidate k", height=360)


def plot_pca_clusters(
    pca_df: pd.DataFrame,
    df_clustered: pd.DataFrame,
    explained_var: list[float],
    highlight_point: tuple[float, float] | None = None,
) -> go.Figure:
    merged = pca_df.copy()
    merged["Segment"] = df_clustered["Segment_Name"].values
    merged["Annual_Income"] = df_clustered["Annual_Income"].values
    merged["Occupation"] = df_clustered["Occupation"].values

    sample = merged.sample(n=min(2500, len(merged)), random_state=config.RANDOM_STATE)
    fig = px.scatter(
        sample,
        x="PCA_1",
        y="PCA_2",
        color="Segment",
        hover_data=["Applicant_ID", "Occupation", "Annual_Income"],
        opacity=0.72,
        color_discrete_sequence=config.THEME["chart_palette"],
    )
    if highlight_point is not None:
        fig.add_trace(
            go.Scatter(
                x=[highlight_point[0]],
                y=[highlight_point[1]],
                mode="markers",
                name="New Applicant",
                marker=dict(color="#F59E0B", size=14, symbol="star", line=dict(width=1.5, color="#FFFFFF")),
            )
        )
    pc1_pct = explained_var[0] * 100
    pc2_pct = explained_var[1] * 100
    fig.update_xaxes(title_text=f"Principal Component 1 ({pc1_pct:.1f}% variance)")
    fig.update_yaxes(title_text=f"Principal Component 2 ({pc2_pct:.1f}% variance)")
    return _apply_theme(
        fig,
        "2D PCA Projection of Beneficiary Clusters (Visualization Only — Not Proof of Cluster Quality)",
        height=440,
    )


def plot_income_vs_age(df_clustered: pd.DataFrame) -> go.Figure:
    clean = df_clustered.dropna(subset=["Annual_Income"]).sample(
        n=min(2500, len(df_clustered.dropna(subset=["Annual_Income"]))),
        random_state=config.RANDOM_STATE,
    )
    fig = px.scatter(
        clean,
        x="Age",
        y="Annual_Income",
        color="Segment_Name",
        hover_data=["Applicant_ID", "Occupation", "Residence_Type"],
        opacity=0.68,
        color_discrete_sequence=config.THEME["chart_palette"],
    )
    fig.update_xaxes(title_text="Age (Years)")
    fig.update_yaxes(title_text="Annual Household Income (INR)")
    return _apply_theme(fig, "Annual Income vs. Age by Beneficiary Segment", height=420)


def plot_scheme_eligibility_distribution(summary_df: pd.DataFrame) -> go.Figure:
    melted = summary_df.melt(id_vars="Scheme", var_name="Status", value_name="Applicants")
    color_map = {
        "Potentially eligible": config.THEME["accent_emerald"],
        "Needs additional verification": config.THEME["accent_amber"],
        "Not eligible based on available information": config.THEME["accent_rose"],
    }
    fig = px.bar(
        melted,
        x="Scheme",
        y="Applicants",
        color="Status",
        barmode="stack",
        color_discrete_map=color_map,
    )
    return _apply_theme(fig, "Rule-Based Scheme Screening Distribution (All 5,000 Records)", height=390)


def plot_cluster_comparison(profiles_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Avg Income (₹ Thousands)",
            x=profiles_df["segment_name"],
            y=profiles_df["avg_income"] / 1000.0,
            marker_color=config.THEME["accent_blue"],
        )
    )
    fig.add_trace(
        go.Bar(
            name="Rural Share (%)",
            x=profiles_df["segment_name"],
            y=profiles_df["rural_pct"],
            marker_color=config.THEME["accent_cyan"],
        )
    )
    fig.add_trace(
        go.Bar(
            name="Kutcha/Houseless (%)",
            x=profiles_df["segment_name"],
            y=profiles_df["kutcha_houseless_pct"],
            marker_color=config.THEME["accent_amber"],
        )
    )
    fig.update_layout(barmode="group", xaxis_title="Segment", yaxis_title="Value")
    return _apply_theme(fig, "Cluster Comparison: Income, Rural Share & Housing Deprivation", height=400)


def plot_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    fig = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
    )
    return _apply_theme(fig, "Raw Numerical Feature Correlation Matrix", height=360)


def plot_feature_boxplot(df_clustered: pd.DataFrame, feature: str) -> go.Figure:
    clean = df_clustered.dropna(subset=[feature])
    fig = px.box(
        clean,
        x="Segment_Name",
        y=feature,
        color="Segment_Name",
        color_discrete_sequence=config.THEME["chart_palette"],
    )
    fig.update_layout(showlegend=False, xaxis_title="Beneficiary Segment", yaxis_title=feature.replace("_", " "))
    return _apply_theme(fig, f"{feature.replace('_', ' ')} Distribution Across Segments", height=380)


def plot_fairness_audit(df_clustered: pd.DataFrame, sensitive_col: str) -> go.Figure:
    ct = pd.crosstab(df_clustered["Segment_Name"], df_clustered[sensitive_col].fillna("Missing"), normalize="index") * 100
    ct = ct.reset_index().melt(id_vars="Segment_Name", var_name=sensitive_col, value_name="Share_Pct")
    fig = px.bar(
        ct,
        x="Segment_Name",
        y="Share_Pct",
        color=sensitive_col,
        barmode="stack",
        color_discrete_sequence=config.THEME["chart_palette"],
    )
    fig.update_layout(xaxis_title="Segment", yaxis_title="Share (%)")
    return _apply_theme(fig, f"Post-Hoc Demographic Audit: {sensitive_col.replace('_', ' ')} by Segment", height=370)
