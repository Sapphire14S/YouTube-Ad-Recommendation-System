"""Core machine-learning algorithms implemented manually with NumPy."""
import numpy as np

def sigmoid(z):
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))

class LogisticRegressionGD:
    def __init__(self, learning_rate=0.06, epochs=900, l2=0.01):
        self.lr, self.epochs, self.l2 = learning_rate, epochs, l2
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        self.mean_ = X.mean(axis=0); self.std_ = X.std(axis=0) + 1e-8
        Z = (X - self.mean_) / self.std_
        Z = np.c_[np.ones(len(Z)), Z]
        self.w = np.zeros(Z.shape[1])
        for _ in range(self.epochs):
            p = sigmoid(Z @ self.w)
            grad = (Z.T @ (p-y))/len(y)
            grad[1:] += self.l2*self.w[1:]
            self.w -= self.lr*grad
        return self
    def predict_proba(self, X):
        Z = (np.asarray(X)-self.mean_)/self.std_
        p = sigmoid(np.c_[np.ones(len(Z)), Z] @ self.w)
        return np.c_[1-p, p]
    def predict(self, X): return (self.predict_proba(X)[:,1] >= .5).astype(int)

class KNN:
    def __init__(self, k=9):
        self.k = k
    def fit(self, X, y):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        self.X = (X - self.mean_) / self.std_
        self.y = np.asarray(y, int)
        return self
    def predict_proba(self, X, weighted=False):
        X = (np.asarray(X, float) - self.mean_) / self.std_
        out = []
        for start in range(0, len(X), 128):
            batch = X[start:start+128]
            d = np.sqrt(np.maximum((batch**2).sum(1)[:,None] + (self.X**2).sum(1)[None,:] - 2*batch@self.X.T, 0))
            idx = np.argsort(d, axis=1, kind="stable")[:, :self.k]
            rows = np.arange(len(batch))[:,None]
            labels = self.y[idx]
            if weighted:
                weights = 1.0/(d[rows,idx]+1e-6)
                score = (weights*labels).sum(axis=1)/(weights.sum(axis=1)+1e-12)
            else:
                score = labels.mean(axis=1)
            out.extend(score.tolist())
        p = np.asarray(out)
        return np.c_[1-p,p]
    def predict(self, X, weighted=False):
        return (self.predict_proba(X, weighted)[:,1] >= .5).astype(int)

class GaussianNB:
    def fit(self, X, y):
        X=np.asarray(X,float); y=np.asarray(y,int)
        self.classes=np.unique(y); self.prior={}; self.mean={}; self.var={}
        for c in self.classes:
            a=X[y==c]
            self.prior[c]=len(a)/len(y)
            self.mean[c]=a.mean(axis=0)
            self.var[c]=a.var(axis=0)+1e-6
        return self
    def predict_proba(self, X):
        X=np.asarray(X,float); logs=[]
        for c in self.classes:
            v=self.var[c]; m=self.mean[c]
            lp=np.log(self.prior[c])-0.5*np.sum(np.log(2*np.pi*v)+(X-m)**2/v,axis=1)
            logs.append(lp)
        L=np.vstack(logs).T; L-=L.max(axis=1,keepdims=True)
        P=np.exp(L); P/=P.sum(axis=1,keepdims=True)
        return P
    def predict(self, X): return self.classes[np.argmax(self.predict_proba(X),axis=1)]

class CARTClassifier:
    """Binary CART using Gini impurity and exhaustive thresholds on sampled unique values."""
    def __init__(self, max_depth=5, min_samples_split=40, max_features=None):
        self.max_depth=max_depth; self.min_samples_split=min_samples_split; self.max_features=max_features
    def _gini(self,y):
        if len(y)==0: return 0.
        p=np.mean(y); return 2*p*(1-p)
    def _build(self,X,y,depth):
        node={"prob":float(np.mean(y))}
        if depth>=self.max_depth or len(y)<self.min_samples_split or len(np.unique(y))==1:
            return node
        n_features=X.shape[1]
        features=np.arange(n_features)
        if self.max_features and self.max_features<n_features:
            features=self.rng.choice(features,self.max_features,replace=False)
        best=(0,None,None)
        parent=self._gini(y)
        for j in features:
            vals=np.unique(X[:,j])
            if len(vals)>24:
                vals=np.quantile(vals,np.linspace(.05,.95,19))
            for t in (vals[:-1]+vals[1:])/2 if len(vals)>1 else []:
                left=X[:,j]<=t
                if left.sum()<10 or (~left).sum()<10: continue
                gain=parent-(left.mean()*self._gini(y[left])+(~left).mean()*self._gini(y[~left]))
                if gain>best[0]: best=(gain,int(j),float(t))
        if best[1] is None or best[0]<1e-5: return node
        j,t=best[1],best[2]; mask=X[:,j]<=t
        node.update(feature=j,threshold=t,left=self._build(X[mask],y[mask],depth+1),
                    right=self._build(X[~mask],y[~mask],depth+1))
        return node
    def fit(self,X,y):
        self.rng=np.random.default_rng(42); self.tree=self._build(np.asarray(X,float),np.asarray(y,int),0); return self
    def _one(self,row):
        n=self.tree
        while "feature" in n:
            n=n["left"] if row[n["feature"]]<=n["threshold"] else n["right"]
        return n["prob"]
    def predict_proba(self,X):
        p=np.array([self._one(r) for r in np.asarray(X,float)])
        return np.c_[1-p,p]
    def predict(self,X): return (self.predict_proba(X)[:,1]>=.5).astype(int)

class MLPClassifier:
    """One-hidden-layer neural network trained with manual backpropagation."""
    def __init__(self, hidden=16, lr=.04, epochs=180, l2=.001):
        self.hidden=hidden; self.lr=lr; self.epochs=epochs; self.l2=l2
    def fit(self,X,y):
        X=np.asarray(X,float); y=np.asarray(y,float).reshape(-1,1)
        self.mean=X.mean(0); self.std=X.std(0)+1e-8
        X=(X-self.mean)/self.std
        rng=np.random.default_rng(7); n,d=X.shape
        self.W1=rng.normal(0,np.sqrt(2/d),(d,self.hidden)); self.b1=np.zeros((1,self.hidden))
        self.W2=rng.normal(0,np.sqrt(1/self.hidden),(self.hidden,1)); self.b2=np.zeros((1,1))
        for _ in range(self.epochs):
            h=np.tanh(X@self.W1+self.b1); p=sigmoid(h@self.W2+self.b2)
            dz2=(p-y)/n; dW2=h.T@dz2+self.l2*self.W2; db2=dz2.sum(0,keepdims=True)
            dz1=(dz2@self.W2.T)*(1-h*h); dW1=X.T@dz1+self.l2*self.W1; db1=dz1.sum(0,keepdims=True)
            self.W2-=self.lr*dW2; self.b2-=self.lr*db2
            self.W1-=self.lr*dW1; self.b1-=self.lr*db1
        return self
    def predict_proba(self,X):
        X=(np.asarray(X,float)-self.mean)/self.std
        p=sigmoid(np.tanh(X@self.W1+self.b1)@self.W2+self.b2).ravel()
        return np.c_[1-p,p]
    def predict(self,X): return (self.predict_proba(X)[:,1]>=.5).astype(int)

class KMeans:
    def __init__(self,k=4,iterations=100,seed=42): self.k=k; self.iterations=iterations; self.seed=seed
    def fit(self,X):
        X=np.asarray(X,float); rng=np.random.default_rng(self.seed)
        self.centers=X[rng.choice(len(X),self.k,replace=False)].copy()
        for _ in range(self.iterations):
            labels=((X[:,None,:]-self.centers[None,:,:])**2).sum(2).argmin(1)
            new=self.centers.copy()
            for j in range(self.k):
                if np.any(labels==j): new[j]=X[labels==j].mean(0)
            converged = np.allclose(new,self.centers)
            self.centers=new
            if converged: break
        self.labels_=self.predict(X)
        return self
    def predict(self,X):
        X=np.asarray(X,float)
        return ((X[:,None,:]-self.centers[None,:,:])**2).sum(2).argmin(1)

def pca_2d(X):
    X=np.asarray(X,float); mu=X.mean(0); Z=X-mu
    cov=Z.T@Z/max(1,len(Z)-1)
    vals,vecs=np.linalg.eigh(cov); order=np.argsort(vals)[::-1][:2]
    return Z@vecs[:,order], vals[order]/max(vals.sum(),1e-12)


class DistanceWeightedKNN(KNN):
    """KNN classifier using inverse-distance weighted neighbour voting."""
    def predict_proba(self, X):
        return super().predict_proba(X, weighted=True)

    def predict(self, X):
        return (self.predict_proba(X)[:,1] >= .5).astype(int)
