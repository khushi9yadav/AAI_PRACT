#Practical 7-Transfer_Learning
import tensorflow as tf
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D

(x,y),_ = tf.keras.datasets.mnist.load_data()
x = tf.image.grayscale_to_rgb(tf.image.resize(x[:1000,...,None],(32,32)))

b = MobileNet(weights="imagenet",include_top=False,input_shape=(32,32,3))
b.trainable = False

m = tf.keras.Sequential([b,GlobalAveragePooling2D(),Dense(10,activation="softmax")])
m.compile("adam","sparse_categorical_crossentropy",metrics=["accuracy"])
m.fit(x/127.5-1,y[:1000],epochs=2)
