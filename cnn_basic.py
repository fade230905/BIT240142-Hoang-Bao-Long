import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.optimizers import SGD

# Load data
(x_train,y_train),(x_test,y_test)=cifar10.load_data()

x_train=x_train.astype("float32")/255.
x_test=x_test.astype("float32")/255.

model=Sequential([
    Conv2D(32,(3,3),activation='relu',input_shape=(32,32,3)),
    MaxPooling2D(),

    Conv2D(64,(3,3),activation='relu'),
    MaxPooling2D(),

    Flatten(),
    Dense(128,activation='relu'),
    Dense(10,activation='softmax')
])

model.compile(
    optimizer=SGD(learning_rate=0.01),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history=model.fit(
    x_train,
    y_train,
    validation_split=0.2,
    epochs=30,
    batch_size=64
)
loss, acc = model.evaluate(x_test, y_test)

print("Test Loss:", loss)
print("Test Accuracy:", acc)