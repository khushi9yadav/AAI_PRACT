#Practical 10 – Bayesian Optimization
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from skopt import BayesSearchCV

x,y = load_iris(return_X_y=True)

m = BayesSearchCV(RandomForestClassifier(),
    {"n_estimators":(10,200),"max_depth":(1,20)},
    n_iter=10,cv=5)

m.fit(x,y)
print(m.best_params_)
print(m.best_score_)
