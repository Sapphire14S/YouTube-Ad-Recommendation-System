"""Feature encoding, model training, and recommendation ranking."""
import numpy as np
import pandas as pd
from .data_generator import generate_dataset, CATEGORIES, synthetic_logit
from .models import LogisticRegressionGD, KNN, DistanceWeightedKNN, GaussianNB, CARTClassifier, MLPClassifier, KMeans, pca_2d
from .evaluation import stratified_split, metrics

FEATURES=["age","gender","device","daily_watch_minutes","favourite_category",
          "time_of_day","ad_category","ad_length_seconds","ad_type"]

def encode_frame(df, columns=None):
    base=df[FEATURES].copy()
    base["preference_match"]=(base["favourite_category"]==base["ad_category"]).astype(int)
    X=pd.get_dummies(base,columns=["gender","device","favourite_category","time_of_day",
                                           "ad_category","ad_type"],dtype=float)
    if columns is not None: X=X.reindex(columns=columns,fill_value=0)
    return X.astype(float)

def train_all(n=18000,seed=42):
    df=generate_dataset(n,seed)
    y=df.clicked.to_numpy()
    tr,te=stratified_split(y,seed=seed)
    train_frame=encode_frame(df.iloc[tr]); cols=list(train_frame.columns)
    Xtr=train_frame.to_numpy(); Xte=encode_frame(df.iloc[te],cols).to_numpy()
    X=encode_frame(df,cols).to_numpy(); ytr,yte=y[tr],y[te]
    models={}
    log=LogisticRegressionGD().fit(Xtr,ytr); models["Logistic Regression"]=log
    # KNN is trained on a deterministic subset to keep interactive inference responsive.
    rng=np.random.default_rng(42); kn_idx=rng.choice(len(Xtr),min(3500,len(Xtr)),replace=False)
    kn=KNN(k=9).fit(Xtr[kn_idx],ytr[kn_idx])
    models["KNN"]=kn
    weighted=DistanceWeightedKNN(k=9).fit(Xtr[kn_idx],ytr[kn_idx]); models["Distance-Weighted KNN"]=weighted
    gnb=GaussianNB().fit(Xtr,ytr); models["Gaussian Naive Bayes"]=gnb
    tree_idx=rng.choice(len(Xtr),min(6500,len(Xtr)),replace=False)
    tree=CARTClassifier(max_depth=5,min_samples_split=50).fit(Xtr[tree_idx],ytr[tree_idx])
    models["CART Decision Tree"]=tree
    mlp=MLPClassifier(hidden=16,epochs=180).fit(Xtr,ytr); models["MLP (Backpropagation)"]=mlp
    results={}
    probabilities={}
    for name,model in models.items():
        prob=model.predict_proba(Xte)[:,1]
        probabilities[name]=prob
        results[name]=metrics(yte,prob)
    match=(df.iloc[te].favourite_category==df.iloc[te].ad_category).to_numpy(float)
    baselines={"Always no click":metrics(yte,np.zeros(len(te))),"Preference match":metrics(yte,match)}
    return {"probabilities":probabilities,"baselines":baselines,"train_indices":tr,"data":df,"columns":cols,"models":models,"results":results,
            "X":X,"y":y,"X_test":Xte,"y_test":yte,"test_indices":te}

def candidate_rows(profile):
    rows=[]
    for cat in CATEGORIES:
        rows.append({
            "age":profile["age"],"gender":profile["gender"],"device":profile["device"],
            "daily_watch_minutes":profile["daily_watch_minutes"],
            "favourite_category":profile["favourite_category"],"time_of_day":profile["time_of_day"],
            "ad_category":cat,"ad_length_seconds":profile["ad_length_seconds"],"ad_type":profile["ad_type"]
        })
    return pd.DataFrame(rows)

def recommend(bundle,profile,model_name="Logistic Regression"):
    cand=candidate_rows(profile)
    X=encode_frame(cand,bundle["columns"]).to_numpy()
    model=bundle["models"][model_name]
    scores=model.predict_proba(X)[:,1]
    order=np.argsort(-scores,kind="stable")
    return [(CATEGORIES[i],float(scores[i])) for i in order]

def user_segments(bundle):
    df=bundle["data"]
    X=df[["age","daily_watch_minutes","ad_length_seconds"]].to_numpy(float)
    mu=X.mean(0); sd=X.std(0)+1e-8; Z=(X-mu)/sd
    km=KMeans(k=4).fit(Z)
    return km.labels_,km.centers*sd+mu

def pca_projection(bundle):
    df=bundle["data"]
    X=encode_frame(df).to_numpy()
    rng=np.random.default_rng(42); ix=rng.choice(len(X),min(1200,len(X)),replace=False)
    sample=X[ix]; sd=sample.std(0); sd[sd==0]=1.0
    proj,ev=pca_2d((sample-sample.mean(0))/sd)
    return proj,bundle["data"].clicked.to_numpy()[ix],ev


def ranking_evaluation(bundle,n_profiles=300):
    """Compare noise-free synthetic click proxies, not observed CTR."""
    profiles=bundle["data"].iloc[bundle["test_indices"][:n_profiles]]
    candidates=pd.concat([candidate_rows(row) for _,row in profiles.iterrows()],ignore_index=True)
    k=len(CATEGORIES)
    relevance=(1/(1+np.exp(-synthetic_logit(candidates)))).reshape(-1,k)
    X=encode_frame(candidates,bundle["columns"]).to_numpy()
    row=np.arange(len(profiles)); best=relevance.max(axis=1)
    records=[dict(method="Uniform random category",mean_proxy_click=relevance.mean(),top1_oracle_match=np.isclose(relevance,best[:,None]).mean())]
    def add(name,choice):
        selected=relevance[row,choice]
        records.append(dict(method=name,mean_proxy_click=selected.mean(),top1_oracle_match=np.isclose(selected,best).mean()))
    add("Favourite category",np.array([CATEGORIES.index(x) for x in profiles.favourite_category]))
    for name,model in bundle["models"].items():
        add(name,model.predict_proba(X)[:,1].reshape(-1,k).argmax(axis=1))
    return pd.DataFrame(records)


def segment_summary(bundle,labels,centers):
    frame=pd.DataFrame(centers,columns=["Mean age","Mean watch minutes","Mean ad seconds"])
    data=bundle["data"].assign(segment=labels)
    frame["Impressions"]=data.groupby("segment").size().reindex(frame.index,fill_value=0)
    frame["Click rate"]=data.groupby("segment").clicked.mean().reindex(frame.index)
    frame.index.name="Segment"
    return frame
