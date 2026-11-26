"""Shared figure factories for the app and offline exports."""
import numpy as np
import matplotlib.pyplot as plt
from .evaluation import roc_curve
from .pipeline import user_segments,pca_projection

def comparison(bundle):
    items=sorted(bundle['results'].items(),key=lambda item:-item[1]['roc_auc']); x=np.arange(len(items))
    fig,ax=plt.subplots(figsize=(9,4.5)); ax.bar(x-.19,[m['roc_auc'] for n,m in items],.38,label='ROC-AUC'); ax.bar(x+.19,[m['f1'] for n,m in items],.38,label='F1-score')
    ax.set_xticks(x,[n for n,m in items],rotation=22,ha='right'); ax.set_ylim(0,1); ax.set_title('Held-out test performance'); ax.legend(); fig.tight_layout(); return fig

def confusion(bundle,name):
    cm=bundle['results'][name]['confusion_matrix']; fig,ax=plt.subplots(figsize=(5,3.6)); ax.imshow(cm,cmap='Blues')
    ax.set_xticks([0,1],['Predicted no','Predicted yes']); ax.set_yticks([0,1],['Actual no','Actual yes'])
    for i in range(2):
        for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black',fontsize=14)
    ax.set_title(name,fontsize=12); fig.tight_layout(); return fig

def roc_plot(bundle):
    fig,ax=plt.subplots(figsize=(7,5))
    for name,p in bundle['probabilities'].items():
        fpr,tpr=roc_curve(bundle['y_test'],p); ax.plot(fpr,tpr,label=f"{name} ({bundle['results'][name]['roc_auc']:.3f})")
    ax.plot([0,1],[0,1],'--',color='gray',label='Random ranking'); ax.set(xlabel='False positive rate',ylabel='True positive rate',title='ROC curves (held-out test set)',xlim=(0,1),ylim=(0,1.02)); ax.legend(fontsize=8,loc='lower right'); fig.tight_layout(); return fig

def distribution(bundle):
    counts=np.bincount(bundle['y'],minlength=2); fig,ax=plt.subplots(figsize=(6,3.5)); bars=ax.bar(['Not clicked','Clicked'],counts); ax.bar_label(bars); ax.set(ylabel='Impressions',title='Synthetic target distribution',ylim=(0,max(counts)*1.15)); fig.tight_layout(); return fig

def segments_plot(bundle):
    labels,_=user_segments(bundle); counts=np.bincount(labels,minlength=4); fig,ax=plt.subplots(figsize=(7,3.5)); bars=ax.bar(range(4),counts); ax.bar_label(bars); ax.set(xlabel='Segment',ylabel='Impressions',title='K-Means segment sizes',xticks=range(4),ylim=(0,max(counts)*1.15)); fig.tight_layout(); return fig

def pca_plot(bundle):
    proj,y,ev=pca_projection(bundle); fig,ax=plt.subplots(figsize=(7,4.5))
    for label,name in [(0,'Not clicked'),(1,'Clicked')]:
        mask=y==label; ax.scatter(proj[mask,0],proj[mask,1],s=12,alpha=.55,label=name)
    ax.set(xlabel=f'PC1 ({ev[0]:.1%})',ylabel=f'PC2 ({ev[1]:.1%})',title=f'Standardized PCA: {ev.sum():.1%} of total variance'); ax.legend(); fig.tight_layout(); return fig

def figures(bundle):
    yield 'model_comparison.png',comparison(bundle)
    for name in bundle['results']: yield f"confusion_matrix_{name.lower().replace(' ', '_')}.png",confusion(bundle,name)
    yield 'roc_curves.png',roc_plot(bundle)
    yield 'class_distribution.png',distribution(bundle)
    yield 'kmeans_segments.png',segments_plot(bundle)
    yield 'pca_projection.png',pca_plot(bundle)
