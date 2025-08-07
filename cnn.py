import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import Sequential, model_from_json
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split


plants=['Potato_Early_blight', 'Potato_healthy', 'Potato_Late_blight', 'Tomato_Early_blight', 'Tomato_healthy', 'Tomato_Leaf_Mold' ]

X=[]
Y=[]
for idx, plant in enumerate(plants): 
    plant_path = os.path.join('Dataset', plant) 
    for img_name in os.listdir(plant_path): 
        img_path = os.path.join(plant_path, img_name)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (62, 62)) 
            X.append(img)
            Y.append(idx)  
X = np.array(X)  
Y = np.array(Y) 

if not os.path.exists('model'):
    os.makedirs('model')
np.save("model/myimg_data.npy", X)
np.save("model/myimg_labels.npy", Y)

X = np.load("model/myimg_data.npy")
Y = np.load("model/myimg_labels.npy")
X=X.astype('float32') / 255.0  
Y = to_categorical(Y, num_classes=len(plants))  

indices = np.arange(X.shape[0])
np.random.shuffle(indices)  
X = X[indices]
Y = Y[indices]


model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)))
model.add(MaxPooling2D((2, 2)))
model.add(Conv2D(32, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Flatten())
model.add(Dense(128,  activation='relu'))
model.add(Dense(len(plants), activation='softmax')) 
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()


model.fit(X, Y, batch_size=16, epochs=10, validation_split=0.2, verbose=1)


model.save_weights("model/my_model_weights.h5")
model_json = model.to_json()


with open("model/my_model.json", "r") as json_file:
    loaded_model_json = json_file.read()
loaded_model = model_from_json(loaded_model_json)
loaded_model.load_weights("model/my_model_weights.h5")
loaded_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
print(loaded_model.summary())


img = cv2.imread('16.jpg')
img = cv2.resize(img, (64, 64))  
X_pred = np.array(img).reshape(1, 64, 64, 3).astype('float32') / 255.0
preds = loaded_model.predict(X_pred)
predicted_index = np.argmax(preds)
print("Predicted class index:", predicted_index)
print("Predicted plant disease:", plants[predicted_index])


import matplotlib.pyplot as plt
plt.imshow(cv2.cvtColor(cv2.resize(img, (250, 250)), cv2.COLOR_BGR2RGB))
plt.title(plants[predicted_index])
plt.axis('off')
plt.show()