#Practical 9 – Machine Learning Pipeline
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest,chi2
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV

d = pd.read_csv("Titanic.csv")
x = pd.get_dummies(d[["Age","Fare","Sex","Embarked"]])
y = d["Survived"]

p = make_pipeline(SimpleImputer(),MinMaxScaler(),
                  SelectKBest(chi2,k=4),DecisionTreeClassifier())

g = GridSearchCV(p,{"decisiontreeclassifier__max_depth":[2,3,5]},cv=5)
g.fit(x,y)
print(g.best_params_,g.best_score_)
