from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

(x,y),(xt,yt) = imdb.load_data(num_words=10000)
x = pad_sequences(x,maxlen=100)
xt = pad_sequences(xt,maxlen=100)

m = Sequential([Embedding(10000,32),
                SimpleRNN(32),Dense(1,activation='sigmoid')])

m.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
m.fit(x,y,epochs=5,batch_size=64)
print(m.evaluate(xt,yt))
