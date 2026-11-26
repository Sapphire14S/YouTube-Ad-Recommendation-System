"""Regression tests for metrics, preprocessing, models and recommendations."""
import numpy as np
from src.evaluation import metrics, roc_curve
from src.pipeline import train_all, recommend, encode_frame, ranking_evaluation, user_segments, pca_projection
from src.models import KMeans

def main():
    for y in ([0,1],[1,0]):
        assert metrics(y,[.5,.5])['roc_auc']==.5
    assert metrics([0,1],[.1,.9])['roc_auc']==1
    assert metrics([0,1],[.9,.1])['roc_auc']==0
    assert metrics([0,0,1,1],[.1,.5,.5,.9])['roc_auc']==.875
    b=train_all(); df=b['data']; tr,te=b['train_indices'],b['test_indices']
    assert len(df)==18000 and not df.isna().any().any()
    assert len(tr)==14400 and len(te)==3600 and not np.intersect1d(tr,te).size
    assert list(encode_frame(df.iloc[tr]).columns)==b['columns']
    profile=dict(age=20,gender='Female',device='Tablet',daily_watch_minutes=200,favourite_category='Education',time_of_day='Morning',ad_length_seconds=28,ad_type='Non-skippable')
    for name, model in b['models'].items():
        prob=model.predict_proba(b['X_test'][:30]); pred=model.predict(b['X_test'][:30])
        assert prob.shape==(30,2) and np.isfinite(prob).all() and np.allclose(prob.sum(1),1)
        assert np.array_equal(pred,(prob[:,1]>=.5).astype(int))
        r=recommend(b,profile,name); assert len(r)==8 and len(set(c for c,p in r))==8
        assert all(0<=p<=1 for c,p in r) and all(r[i][1]>=r[i+1][1] for i in range(7))
        fpr,tpr=roc_curve(b['y_test'],b['probabilities'][name]); area=np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])/2)
        assert np.isclose(area,b['results'][name]['roc_auc'])
        print(name, 'OK')
    labels,centers=user_segments(b); assert len(labels)==len(df) and centers.shape==(4,3)
    km=KMeans(k=2,iterations=1).fit(np.array([[0.],[1.],[5.],[9.]])); assert np.array_equal(km.labels_,km.predict(np.array([[0.],[1.],[5.],[9.]])))
    projection,y,ev=pca_projection(b); assert projection.shape==(1200,2) and 0<=ev.sum()<=1
    assert len(ranking_evaluation(b))==8
    print('All sanity checks passed.')
if __name__=='__main__': main()
