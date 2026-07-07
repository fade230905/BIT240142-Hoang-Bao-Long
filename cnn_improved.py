import time
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.layers import BatchNormalization, Dropout
from tensorflow.keras.optimizers import SGD, Adam

# Load dữ liệu
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0


# Hàm tạo mô hình
def create_model(dropout_rate=0.3):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
        BatchNormalization(),
        MaxPooling2D(),

        Conv2D(64, (3,3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(),

        Flatten(),

        Dense(128, activation='relu'),
        Dropout(dropout_rate),

        Dense(10, activation='softmax')
    ])

    return model


# Danh sách Optimizer cần so sánh
optimizers = {
    "SGD + Momentum": SGD(learning_rate=0.01, momentum=0.9),
    "Adam": Adam(learning_rate=0.001)
}


# Huấn luyện từng mô hình
for name, opt in optimizers.items():

    print("\n==============================")
    print("Optimizer:", name)

    model = create_model(dropout_rate=0.3)

    model.compile(
        optimizer=opt,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    start = time.time()

    history = model.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=30,
        batch_size=64,
        verbose=1
    )

    end = time.time()

    loss, acc = model.evaluate(x_test, y_test, verbose=0)

    print("Test Loss :", round(loss,4))
    print("Test Accuracy :", round(acc*100,2),"%")
    print("Training Time :", round(end-start,2),"seconds")
