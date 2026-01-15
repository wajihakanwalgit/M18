from numpy import where
from collections import Counter
from sklearn.datasets import make_blobs
from matplotlib import pyplot
X,y=make_blobs(n_samples=1000,n_features=2,centers=3,cluster_std=1.5,random_state=1)
print(X.shape,y.shape)
print(Counter(y))
for i in range(10):
    print(X[i],y[i])
for label, _ in enumerate(Counter(y)):
    row_ix = where(y == label)[0]
    pyplot.scatter(X[row_ix, 0], X[row_ix, 1])
pyplot.legend()
pyplot.show()
