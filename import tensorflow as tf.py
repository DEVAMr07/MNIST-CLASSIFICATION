import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Flatten
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

# Load and normalize dataset
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
X_train, X_test = X_train / 255.0, X_test / 255.0

# Model definition
model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(128, activation='relu'),
    Dense(32, activation='relu'),
    Dense(10, activation='softmax')
])

# Compile model
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train model
history = model.fit(X_train, y_train, epochs=25, validation_split=0.2)

# Evaluate model
y_prob = model.predict(X_test)
y_pred = y_prob.argmax(axis=1)
print(f"Test accuracy: {accuracy_score(y_test, y_pred):.4f}")

# Plot training history
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.show()

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.show()

# Display test image and prediction example
plt.imshow(X_test[1], cmap='gray')
plt.title("Test Image")
plt.show()

print(f"Predicted label for test image 1: {model.predict(X_test[1].reshape(1, 28, 28)).argmax(axis=1)[0]}")
