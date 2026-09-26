
import plotly.express as px
import plotly.graph_objects as go

FOREST = "#123c2d"
PLUM = "#68417f"
LAVENDER = "#b69bd3"
SAGE = "#9eb79a"
CREAM = "#f8f4ec"

SPECIES_ORDER = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
SPECIES_LABELS = {
    "Iris-setosa": "Setosa",
    "Iris-versicolor": "Versicolor",
    "Iris-virginica": "Virginica",
}
SPECIES_COLORS = {
    "Iris-setosa": "#b69bd3",
    "Iris-versicolor": "#8eab86",
    "Iris-virginica": "#68417f",
}

def base_layout(fig, height=430):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,.75)",
        font=dict(family="DM Sans", color="#27312d"),
        margin=dict(l=25,r=20,t=55,b=35),
        legend=dict(orientation="h", y=1.08, x=0),
    )
    fig.update_xaxes(showgrid=False, linecolor="#e8e0d7")
    fig.update_yaxes(gridcolor="#eee8df", zeroline=False)
    return fig

def species_scatter(df, x, y, title):
    fig = px.scatter(
        df, x=x, y=y, color="Species",
        category_orders={"Species": SPECIES_ORDER},
        color_discrete_map=SPECIES_COLORS,
        hover_data=["Id"],
        labels={"Species":"Species"},
        title=title,
    )
    return base_layout(fig)

def species_box(df, feature):
    fig = px.box(
        df, x="Species", y=feature, color="Species",
        category_orders={"Species": SPECIES_ORDER},
        color_discrete_map=SPECIES_COLORS,
        points="all",
        title=f"{feature} by Species",
    )
    return base_layout(fig)

def correlation_heatmap(corr):
    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.index,
        zmin=-1, zmax=1,
        colorscale=[
            [0.0, "#68417f"],
            [0.5, "#f8f4ec"],
            [1.0, "#123c2d"],
        ],
        text=[[f"{v:.2f}" for v in row] for row in corr.values],
        texttemplate="%{text}",
        hovertemplate="%{x} × %{y}: %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title="Feature Correlation Matrix",
        height=470,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,.75)",
        margin=dict(l=80,r=25,t=55,b=75),
        font=dict(family="DM Sans", color="#27312d"),
    )
    return fig

def model_bar(df, metric):
    fig = px.bar(
        df, x="Model", y=metric,
        text_auto=".1%",
        title=f"Model {metric.replace('_',' ')}",
    )
    fig.update_traces(marker_color=PLUM)
    return base_layout(fig, 400)

def pca_scatter(scores):
    fig = px.scatter(
        scores, x="PC1", y="PC2", color="Species",
        color_discrete_map=SPECIES_COLORS,
        category_orders={"Species": SPECIES_ORDER},
        hover_data=["Id"],
        title="Species Projection in PCA Space",
    )
    return base_layout(fig, 470)
