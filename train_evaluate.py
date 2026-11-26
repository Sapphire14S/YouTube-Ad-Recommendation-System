"""Rebuild all exported results and figures from the same trained bundle."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.pipeline import train_all,ranking_evaluation,segment_summary,user_segments,pca_projection,recommend
from src.visualization import figures

def main():
    for directory in ('data','outputs','plots'): Path(directory).mkdir(exist_ok=True)
    bundle=train_all(); cols=['accuracy','precision','recall','f1','roc_auc']
    for filename,results in [('model_metrics',bundle['results']),('baseline_metrics',bundle['baselines'])]:
        table=pd.DataFrame([{'model':name,**{k:m[k] for k in cols}} for name,m in results.items()]).sort_values('roc_auc',ascending=False)
        table.to_csv(f'outputs/{filename}.csv',index=False); print(table.to_string(index=False))
    bundle['data'].to_csv('data/youtube_ad_impressions.csv',index=False)
    ranking_evaluation(bundle).to_csv('outputs/ranking_metrics.csv',index=False)
    labels,centers=user_segments(bundle); segment_summary(bundle,labels,centers).to_csv('outputs/segments.csv')
    _,_,ev=pca_projection(bundle); df=bundle['data']; match=df.favourite_category==df.ad_category
    profile=dict(age=25,gender='Female',device='Mobile',daily_watch_minutes=120,favourite_category='Education',time_of_day='Morning',ad_length_seconds=20,ad_type='Skippable')
    pd.DataFrame(recommend(bundle,profile),columns=['category','score']).to_csv('outputs/example_recommendation.csv',index=False)
    summary=dict(rows=len(df),clicks=int(df.clicked.sum()),missing=int(df.isna().sum().sum()),train=len(bundle['train_indices']),test=len(bundle['test_indices']),test_clicks=int(bundle['y_test'].sum()),match_rate=float(df.loc[match,'clicked'].mean()),nonmatch_rate=float(df.loc[~match,'clicked'].mean()),pca_variance=ev.tolist(),profile=profile)
    Path('outputs/summary.json').write_text(json.dumps(summary,indent=2))
    for filename,fig in figures(bundle):
        fig.savefig(Path('plots')/filename,dpi=220,bbox_inches='tight'); plt.close(fig)
    print('Saved dataset, results and plots.')
if __name__=='__main__': main()
