#Practical 4- Recommendation System 
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

d = pd.read_csv("Movie Ratings.csv")
d.columns = d.columns.str.strip().str.lower()

r = d.pivot_table(index="userid", columns="movieid", values="rating").fillna(0)
s = cosine_similarity(r)

u = int(input("Enter User ID: "))
p = s[r.index.get_loc(u)] @ r

print(p[r.loc[u] == 0].nlargest(5))
