"""Metrics implemented without scikit-learn."""
import numpy as np

def confusion_matrix(y_true,y_pred):
    y_true=np.asarray(y_true,int); y_pred=np.asarray(y_pred,int)
    return np.array([[np.sum((y_true==a)&(y_pred==b)) for b in (0,1)] for a in (0,1)])

def metrics(y_true,prob,threshold=.5):
    y=np.asarray(y_true,int); p=np.asarray(prob,float); pred=(p>=threshold).astype(int)
    cm=confusion_matrix(y,pred); tn,fp,fn,tp=cm.ravel()
    acc=(tp+tn)/max(1,len(y)); prec=tp/max(1,tp+fp); rec=tp/max(1,tp+fn)
    f1=2*prec*rec/max(1e-12,prec+rec)
    # Rank-based ROC-AUC with average ranks for ties.
    pos=p[y==1]; neg=p[y==0]
    if len(pos) and len(neg):
        _, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
        ends = np.cumsum(counts)
        ranks = ((2*ends-counts+1)/2)[inverse]
        auc=(ranks[y==1].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))
    else: auc=float("nan")
    return {"accuracy":acc,"precision":prec,"recall":rec,"f1":f1,"roc_auc":auc,"confusion_matrix":cm}

def stratified_split(y,test_fraction=.2,seed=42):
    rng=np.random.default_rng(seed); y=np.asarray(y)
    train=[]; test=[]
    for c in np.unique(y):
        idx=np.where(y==c)[0]; rng.shuffle(idx); n=int(round(len(idx)*test_fraction))
        test.extend(idx[:n]); train.extend(idx[n:])
    rng.shuffle(train); rng.shuffle(test)
    return np.array(train),np.array(test)


def roc_curve(y_true, prob):
    """Group identical scores at each threshold."""
    y,p=np.asarray(y_true,int),np.asarray(prob,float)
    order=np.argsort(-p,kind="stable"); y,p=y[order],p[order]
    ends=np.r_[np.flatnonzero(p[:-1]!=p[1:]),len(p)-1]
    tp=np.cumsum(y)[ends]; fp=ends+1-tp
    return np.r_[0,fp/(len(y)-y.sum())],np.r_[0,tp/y.sum()]
