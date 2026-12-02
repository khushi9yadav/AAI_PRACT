#Practical 2- Sentiment Analysis
from transformers import pipeline

model = pipeline("sentiment-analysis")
texts = ["I love this product","Worst service ever"]

for t in texts:
    print(t,model(t))

