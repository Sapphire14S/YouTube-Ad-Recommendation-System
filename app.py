import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.pipeline import train_all, recommend, user_segments, segment_summary, ranking_evaluation
from src.visualization import comparison, confusion, roc_plot, distribution, segments_plot, pca_plot
from src.data_generator import CATEGORIES

st.set_page_config(page_title="YouTube Ad Recommendation System",page_icon="assets/youtube.png",layout="wide")
def show_plot(fig):
    st.pyplot(fig)
    plt.close(fig)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Google+Sans:ital,opsz,wght@0,17..18,400..700;1,17..18,400..700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* Global typography */
html, body, .stApp {
    font-family: 'Google Sans', 'Inter', sans-serif !important;
}

/* All headings */
h1, h2, h3, h4, h5, h6,
[data-testid="stSubheader"] h1,
[data-testid="stSubheader"] h2,
[data-testid="stSubheader"] h3 {
    font-family: 'Google Sans', 'Inter', sans-serif !important;
    font-weight: 600 !important;
}

/* Main content */
p, span, label, li,
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] * {
    font-family: 'Google Sans', 'Inter', sans-serif !important;
}

/* Widgets */
button, input, textarea,
[data-baseweb="select"],
[data-baseweb="select"] * {
    font-family: 'Google Sans', 'Inter', 
    sans-serif !important;
}

.block-container{padding-top:1.8rem;max-width:1400px}
.hero{padding:1.1rem 1.4rem;border-radius:16px;background:linear-gradient(115deg,#101827,#243b55);color:white}
.hero h1{margin:0;color:white;font-size:2rem}.hero p{margin:.35rem 0 0;color:#d7e1ee}
div[data-testid="stMetric"] {
    background: #1b2330 !important;
    padding: 14px;
    border: 1px solid #303b4b;
    border-radius: 12px;
    color: white !important;
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] *,
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] * {
    color: #ffffff !important;
    font-family: 'Google Sans', sans-serif !important;
}
</style>
""",unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>▶ YouTube Ad Recommendation System</h1><p>CS306 Machine Learning Mini-Project · Personalized ad click prediction and category ranking</p></div>',unsafe_allow_html=True)
with st.spinner("Training the manually implemented ML models..."):
    @st.cache_resource
    def load_bundle(): return train_all()
    bundle=load_bundle()

st.caption("Synthetic demonstration dataset · 18,000 impressions · reproducible seed 42 · not actual YouTube data")
tab1,tab2,tab3,tab4=st.tabs(["◉ Recommendation","∑ Model evaluation","⌂ User analytics","ⅰ Methodology"])

with tab1:
    left,right=st.columns([1,1],gap="large")
    with left:
        st.subheader("Audience profile")
        age=st.slider("Age",18,65,25)
        gender=st.selectbox("Gender",["Female","Male","Other"])
        device=st.selectbox("Device",["Mobile","Desktop","Tablet","Smart TV"])
        watch=st.slider("Daily watch time (minutes)",5,300,120)
        favourite=st.selectbox("Favourite content category",CATEGORIES)
        time=st.selectbox("Time of day",["Morning","Afternoon","Evening","Night"])
        st.subheader("Advertisement")
        length=st.slider("Ad length (seconds)",6,60,20)
        adtype=st.selectbox("Ad type",["Skippable","Non-skippable","Bumper"])
        model_name=st.selectbox("Prediction model",list(bundle["models"].keys()))
        profile={"age":age,"gender":gender,"device":device,"daily_watch_minutes":watch,
                 "favourite_category":favourite,"time_of_day":time,
                 "ad_length_seconds":length,"ad_type":adtype}
    with right:
        st.subheader("Personalized category ranking")
        ranking=recommend(bundle,profile,model_name)
        top_cat,top_score=ranking[0]
        st.success(f"Top recommendation: **{top_cat}**")
        st.metric("Top category click score",f"{top_score*100:.1f}%")
        for cat,score in ranking:
            c1,c2=st.columns([4,1])
            c1.write(f"**{cat}**")
            c2.write(f"{score*100:.1f}%")
            st.progress(float(np.clip(score,0,1)))
        st.caption("Scores are model estimates on the synthetic dataset; they are not calibrated real-world YouTube CTRs.")

with tab2:
    st.subheader("Held-out test-set performance")
    rows=[]
    for name,m in bundle["results"].items():
        rows.append({"Model":name,**{k:round(m[k],4) for k in ["accuracy","precision","recall","f1","roc_auc"]}})
    perf=pd.DataFrame(rows).sort_values("roc_auc",ascending=False)
    st.dataframe(perf,use_container_width=True,hide_index=True)
    st.caption("Threshold = 0.5. ROC-AUC awards half credit for tied scores. KNN uses 3,500 training rows and CART 6,500; other classifiers use all 14,400.")
    st.subheader("Baseline comparison")
    baseline = pd.DataFrame([{"Model":name, **{k:m[k] for k in ["accuracy","precision","recall","f1","roc_auc"]}} for name,m in bundle["baselines"].items()])
    st.dataframe(baseline.round(4),use_container_width=True,hide_index=True)
    show_plot(comparison(bundle))
    show_plot(roc_plot(bundle))
    chosen=st.selectbox("Confusion matrix model",list(bundle["results"].keys()))
    show_plot(confusion(bundle,chosen))
    st.subheader("Simulated recommendation evaluation")
    @st.cache_data
    def ranking_table():
        return ranking_evaluation(load_bundle())
    st.dataframe(ranking_table().round(4),use_container_width=True,hide_index=True)
    st.caption("300 held-out profiles; compares model choices to uniform random and favourite-category baselines using the generator's noise-free click probability. Not measured CTR or causal uplift.")

with tab3:
    st.subheader("Exploratory impression analytics")
    show_plot(distribution(bundle))
    labels,centers=user_segments(bundle)
    seg=segment_summary(bundle,labels,centers)
    st.write("K-Means groups impressions (not unique users) into four exploratory segments using standardized age, watch time and ad duration.")
    st.dataframe(seg.round(3),use_container_width=True)
    show_plot(segments_plot(bundle))
    show_plot(pca_plot(bundle))
    st.caption("PCA uses 1,200 sampled impressions with all encoded features standardized. It is exploratory and does not feed the classifiers.")

with tab4:
    st.subheader("How the system works")
    st.markdown("""
    1. A labelled impression represents one ad shown to one user in a context.
    2. A stratified 80/20 split is used before fitting the one-hot column schema on training data.
    3. A preference-match indicator is engineered. Logistic Regression, MLP and both KNN models standardize encoded features using only their training observations.
    4. Models estimate the probability of a click for each candidate ad category.
    5. Candidate categories are sorted by predicted score; the highest-ranked category is recommended.

    **Manual implementations:** Logistic Regression with batch gradient descent, KNN, distance-weighted KNN,
    Gaussian Naive Bayes, CART decision tree, and a one-hidden-layer MLP trained with backpropagation.
    K-Means and PCA are also implemented manually for exploratory analysis.

    **Limitations:** Data is synthetic and generated from explicit behavioural assumptions. This validates the
    software pipeline, not real YouTube user behaviour. Scores should be interpreted as ranking scores, not
    guaranteed or calibrated probabilities for real users.
    """)
    st.download_button("Download generated dataset (CSV)",bundle["data"].to_csv(index=False).encode(),
                       "youtube_ad_impressions.csv","text/csv")
    st.download_button("Download model comparison (CSV)",pd.DataFrame([{"model":n, **{k:m[k] for k in ["accuracy","precision","recall","f1","roc_auc"]}} for n,m in bundle["results"].items()]).sort_values("roc_auc",ascending=False).to_csv(index=False).encode(),
                       "model_comparison.csv","text/csv")

st.divider()
st.caption("CS306 · YouTube Ad Recommendation System · Educational prototype")
