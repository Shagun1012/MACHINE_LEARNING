import tensorflow as tf
from tensorflow.keras import layers,models
import matplotlib.pyplot as plt
# load the cifar-10 dataset
# Step 1: Load the CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Step 2: Normalize pixel values
x_train, x_test = x_train / 255.0, x_test / 255.0

# Step 3: Define class names
class_names = ['airplane', 'car', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# Step 4: Build the CNN model
model = models.Sequential([
layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
layers.MaxPooling2D((2,2)),
layers.Conv2D(64, (3, 3), activation='relu'),
layers.MaxPooling2D((2, 2)),
    
layers.Conv2D(64, (3, 3), activation='relu'),
layers.Flatten(),
    
layers.Dense(64, activation='relu'),
layers.Dense(10, activation='softmax')
])

# Display the model architecture
model.summary()
#step5
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
# Step 6: Train the model
history = model.fit(x_train, y_train, epochs=10, validation_split=0.1)
# Step 7: Evaluate the model
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f'Test Accuracy: {test_acc:.4f}')
# Step 8: Plot accuracy
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

# Step 8: Plot accuracy

plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training vs Validation Accuracy')

plt.show()