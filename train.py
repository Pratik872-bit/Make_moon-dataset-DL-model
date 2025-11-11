import tensorflow as tf
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

#create toy datasets
x,y=make_moons(n_samples=3000,noise=0.2,random_state=42)

#splittting datasets training and testing 
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

#build model

model=Sequential([
    Dense(256,activation='relu',input_shape=(2,)),
    Dense(128,activation='relu'),
    Dense(56,activation='relu'),
    Dense(28,activation='relu'),
    Dense(12,activation='relu'),
    Dense(1,activation='sigmoid')
])

#model compile
model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['Accuracy'])

#model training
history=model.fit(
    x_train,y_train,
    validation_data=(x_test,y_test),
    epochs=50
)

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt




