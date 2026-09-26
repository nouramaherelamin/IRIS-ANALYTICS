
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go

from utils.data_loader import (
    load_data, load_csv, load_pca_scores, load_clusters, load_model
)
from components.charts import (
    species_scatter, species_box, correlation_heatmap,
    model_bar, pca_scatter, SPECIES_ORDER, SPECIES_LABELS, SPECIES_COLORS
)

st.set_page_config(
    page_title="IRIS ANALYTICS LAB",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
st.markdown((APP_DIR / "theme.css").read_text(encoding="utf-8"), unsafe_allow_html=True)

df = load_data()
features = ["SepalLengthCm","SepalWidthCm","PetalLengthCm","PetalWidthCm"]

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:8px 0 20px">
      <div style="font-family:serif;font-size:34px;font-weight:700">IRIS</div>
      <div style="letter-spacing:.24em;font-size:11px">ANALYTICS LAB</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Species Explorer",
            "Feature Analysis",
            "Relationships",
            "Statistics",
            "PCA & Clustering",
            "Machine Learning",
            "Prediction",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        f"""
        <div class="small-muted" style="color:#d8e6df!important">
        <b style="color:#fff">DATASET INFO</b><br><br>
        🌸 {len(df)} samples<br>
        🍃 {df.Species.nunique()} species<br>
        📊 {len(features)} measurements
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------- Shared hero ----------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">DATA SCIENCE &nbsp;|&nbsp; MACHINE LEARNING &nbsp;|&nbsp; EXPLORATION</div>
  <div class="iris-title">IRIS ANALYTICS</div>
  <div style="font-family:'Playfair Display',serif;font-size:23px;color:#27312d;margin-top:5px">
    Exploring the Anatomy of Iris Species
  </div>
  <div class="iris-subtitle" style="max-width:620px">
    An interactive analytical journey through measurements, species structure,
    statistical evidence, clustering, and predictive modeling.
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------- Overview ----------------
if page == "Overview":
    c1,c2,c3,c4 = st.columns(4)
    metrics = [
        ("Total Samples", f"{len(df)}"),
        ("Species", f"{df.Species.nunique()}"),
        ("Features", f"{len(features)}"),
        ("Avg Petal Length", f"{df.PetalLengthCm.mean():.2f} cm"),
    ]
    for col,(label,value) in zip([c1,c2,c3,c4],metrics):
        col.markdown(
            f'<div class="metric-card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div></div>',
            unsafe_allow_html=True
        )

    st.markdown('<div class="section-title">Dataset at a Glance</div>', unsafe_allow_html=True)
    left,right = st.columns([1,1.45])

    with left:
        counts = df.Species.value_counts().reindex(SPECIES_ORDER)
        fig = px.pie(
            values=counts.values,
            names=[SPECIES_LABELS[x] for x in counts.index],
            hole=.55,
            color=[SPECIES_LABELS[x] for x in counts.index],
            color_discrete_map={
                "Setosa":"#b69bd3","Versicolor":"#8eab86","Virginica":"#68417f"
            },
            title="Species Distribution",
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=20,r=20,t=55,b=20),
            font=dict(family="DM Sans")
        )
        st.plotly_chart(fig,use_container_width=True)

    with right:
        st.plotly_chart(
            species_scatter(
                df,"SepalLengthCm","PetalLengthCm",
                "Sepal Length vs Petal Length"
            ),
            use_container_width=True
        )

    st.markdown('<div class="section-title">Cross-Phase Insights</div>', unsafe_allow_html=True)
    a,b,c = st.columns(3)
    insights = [
        ("EDA", "Petal Length and Petal Width show the strongest feature relationship."),
        ("Statistics", "All four measurements show statistically significant species-level mean differences."),
        ("ML", "OOF errors concentrate on the Versicolor ↔ Virginica boundary."),
    ]
    for col,(tag,text) in zip([a,b,c],insights):
        col.markdown(
            f'<div class="insight-card"><span class="badge">{tag}</span>'
            f'<p style="margin:12px 0 0">{text}</p></div>',
            unsafe_allow_html=True
        )

# ---------------- Species Explorer ----------------
elif page == "Species Explorer":
    st.markdown('<div class="section-title">Species Explorer</div>', unsafe_allow_html=True)
    selected = st.multiselect(
        "Select species",
        SPECIES_ORDER,
        default=SPECIES_ORDER,
        format_func=lambda x: SPECIES_LABELS[x],
    )
    sub = df[df.Species.isin(selected)]

    cols = st.columns(len(selected) if selected else 1)
    asset_names = {
        "Iris-setosa":"setosa.png",
        "Iris-versicolor":"versicolor.png",
        "Iris-virginica":"virginica.png",
    }
    descriptions = {
        "Iris-setosa":"Compact petals and strong separation in the feature space.",
        "Iris-versicolor":"Intermediate measurements with overlap near Virginica.",
        "Iris-virginica":"Larger petal measurements and the main overlap boundary.",
    }
    for col,sp in zip(cols,selected):
        path = APP_DIR / "assets" / asset_names[sp]
        if path.exists():
            col.image(str(path), use_container_width=True)
        col.markdown(
            f'<div class="info-card"><b>{SPECIES_LABELS[sp]}</b>'
            f'<p class="small-muted">{descriptions[sp]}</p></div>',
            unsafe_allow_html=True
        )

    st.plotly_chart(
        species_scatter(sub,"PetalLengthCm","PetalWidthCm",
                        "Petal Measurements — Species Separation"),
        use_container_width=True
    )

    st.dataframe(
        sub[["Id"]+features+["Species"]].reset_index(drop=True),
        use_container_width=True,
        height=380,
    )

# ---------------- Feature Analysis ----------------
elif page == "Feature Analysis":
    st.markdown('<div class="section-title">Feature Analysis</div>', unsafe_allow_html=True)

    feature = st.selectbox("Feature", features)
    st.plotly_chart(species_box(df,feature),use_container_width=True)

    c1,c2 = st.columns(2)
    with c1:
        fig=px.histogram(
            df,x=feature,color="Species",barmode="overlay",
            color_discrete_map=SPECIES_COLORS,
            category_orders={"Species":SPECIES_ORDER},
            title=f"{feature} Distribution"
        )
        st.plotly_chart(fig,use_container_width=True)
    with c2:
        summary=df.groupby("Species")[feature].agg(
            ["mean","median","std","min","max"]
        ).round(3)
        st.dataframe(summary,use_container_width=True)

    st.markdown(
        '<div class="insight-card"><b>Analytical note</b><br>'
        'Feature distributions are interpreted descriptively here. '
        'Formal hypothesis testing is available under Statistics.</div>',
        unsafe_allow_html=True
    )

# ---------------- Relationships ----------------
elif page == "Relationships":
    st.markdown('<div class="section-title">Relationships & Correlations</div>', unsafe_allow_html=True)
    corr=load_csv("correlation_matrix.csv")
    corr=corr.set_index(corr.columns[0])
    st.plotly_chart(correlation_heatmap(corr),use_container_width=True)

    x=st.selectbox("X feature",features,index=2)
    y=st.selectbox("Y feature",features,index=3)
    st.plotly_chart(species_scatter(df,x,y,f"{x} vs {y}"),use_container_width=True)

    st.markdown(
        '<div class="insight-card"><b>Key relationship</b><br>'
        f'Petal Length ↔ Petal Width correlation: '
        f'<b>{corr.loc["PetalLengthCm","PetalWidthCm"]:.3f}</b>.</div>',
        unsafe_allow_html=True
    )

# ---------------- Statistics ----------------
elif page == "Statistics":
    st.markdown('<div class="section-title">Statistical Evidence</div>', unsafe_allow_html=True)
    anova=load_csv("anova_results.csv")
    ci=load_csv("confidence_intervals.csv")

    st.subheader("One-Way ANOVA")
    display=anova[[
        "Feature","F_Statistic","P_Value","Eta_Squared","Omega_Squared"
    ]].copy()
    display["P_Value"]=display["P_Value"].map(lambda x:f"{x:.3e}")
    display=display.round({"F_Statistic":3,"Eta_Squared":3,"Omega_Squared":3})
    st.dataframe(display,use_container_width=True)

    st.subheader("95% Confidence Intervals")
    st.dataframe(ci,use_container_width=True)

    st.markdown(
        '<div class="insight-card"><b>Interpretation</b><br>'
        'The dashboard shows statistical evidence alongside effect sizes. '
        'A small p-value is not treated as a measure of practical importance by itself.</div>',
        unsafe_allow_html=True
    )

# ---------------- PCA & Clustering ----------------
elif page == "PCA & Clustering":
    st.markdown('<div class="section-title">PCA & Unsupervised Structure</div>', unsafe_allow_html=True)
    scores=load_pca_scores()
    ev=load_csv("pca_explained_variance.csv")
    clusters=load_clusters()

    c1,c2=st.columns(2)
    with c1:
        st.plotly_chart(pca_scatter(scores),use_container_width=True)
    with c2:
        fig=px.bar(
            ev,x="Component",y="Explained_Variance_Ratio",
            text_auto=".1%",title="PCA Explained Variance"
        )
        fig.update_traces(marker_color="#68417f")
        fig.update_layout(
            yaxis_tickformat=".0%",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,.75)",
        )
        st.plotly_chart(fig,use_container_width=True)

    st.subheader("Cluster Explorer")
    cluster_col=st.selectbox(
        "Cluster solution",
        [c for c in clusters.columns if c.startswith(("KMeans","Hier_"))]
    )
    merged=scores.merge(
        clusters[["Id",cluster_col]],on="Id",how="left"
    )
    fig=px.scatter(
        merged,x="PC1",y="PC2",color=cluster_col,
        hover_data=["Id","Species"],
        title=f"{cluster_col} in PCA Space"
    )
    st.plotly_chart(fig,use_container_width=True)

    clustering=load_csv("clustering_results.csv")
    st.dataframe(clustering,use_container_width=True)

# ---------------- Machine Learning ----------------
elif page == "Machine Learning":
    st.markdown('<div class="section-title">Machine Learning</div>', unsafe_allow_html=True)
    tuned=load_csv("tuned_model_comparison.csv")
    meta=load_csv("model_metadata.csv")

    st.plotly_chart(model_bar(tuned,"Macro_F1"),use_container_width=True)

    c1,c2=st.columns(2)
    with c1:
        st.subheader("Model Comparison")
        st.dataframe(tuned.round(4),use_container_width=True)
    with c2:
        st.subheader("Candidate Pipeline")
        st.metric("Candidate",meta.loc[0,"Candidate_Model"])
        st.metric("OOF Macro F1",f'{meta.loc[0,"Selection_Value"]:.2%}')
        st.caption("Selection rule: highest out-of-fold Macro F1 among tuned candidates.")

    st.subheader("Permutation Importance")
    imp=load_csv("permutation_importance.csv")
    candidate=meta.loc[0,"Candidate_Model"]
    imp_c=imp[imp.Model==candidate].sort_values("Importance_Mean")
    fig=px.bar(
        imp_c,x="Importance_Mean",y="Feature",orientation="h",
        error_x="Importance_Std",
        title=f"Permutation Importance — {candidate}"
    )
    fig.update_traces(marker_color="#68417f")
    st.plotly_chart(fig,use_container_width=True)

    st.subheader("Error Patterns")
    errors=load_csv("error_pattern_summary.csv")
    st.dataframe(errors,use_container_width=True)

# ---------------- Prediction ----------------
elif page == "Prediction":
    st.markdown('<div class="section-title">Live Species Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="info-card"><b>Enter four flower measurements.</b>'
        '<p class="small-muted">The prediction pipeline excludes Id and uses the trained Phase 6 model artifact.</p></div>',
        unsafe_allow_html=True
    )

    c1,c2,c3,c4=st.columns(4)
    sl=c1.number_input("Sepal Length (cm)",min_value=0.0,max_value=10.0,value=5.8,step=.1)
    sw=c2.number_input("Sepal Width (cm)",min_value=0.0,max_value=10.0,value=3.0,step=.1)
    pl=c3.number_input("Petal Length (cm)",min_value=0.0,max_value=10.0,value=4.2,step=.1)
    pw=c4.number_input("Petal Width (cm)",min_value=0.0,max_value=10.0,value=1.3,step=.1)

    if st.button("Predict Species",type="primary",use_container_width=True):
        model=load_model()
        sample=pd.DataFrame([[sl,sw,pl,pw]],columns=features)
        pred=model.predict(sample)[0]
        st.success(f"Predicted Species: {SPECIES_LABELS.get(pred,pred)}")

        if hasattr(model,"predict_proba"):
            probs=model.predict_proba(sample)[0]
            classes=model.classes_
            prob_df=pd.DataFrame({
                "Species":[SPECIES_LABELS.get(c,c) for c in classes],
                "Probability":probs
            }).sort_values("Probability",ascending=False)
            fig=px.bar(
                prob_df,x="Probability",y="Species",orientation="h",
                text_auto=".1%",title="Prediction Probabilities",
                color="Species",
                color_discrete_map={
                    "Setosa":"#b69bd3","Versicolor":"#8eab86","Virginica":"#68417f"
                }
            )
            fig.update_layout(
                xaxis_tickformat=".0%",
                showlegend=False,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,.75)",
            )
            st.plotly_chart(fig,use_container_width=True)

st.markdown(
    '<div style="text-align:center;color:#8b918d;padding:30px 0 10px;font-size:12px">'
    'IRIS ANALYTICS LAB · Data Analytics + Machine Learning · Phase 7'
    '</div>',
    unsafe_allow_html=True
)
