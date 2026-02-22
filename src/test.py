import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model

IMG_SIZE = 48
BATCH_SIZE = 64

# Load saved model
model = load_model("../models/emotion_model.h5")

# Load test dataset
test_dir = "../dataset/test"

test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    class_mode="sparse",
    shuffle=False
)

print("\nRunning Final Test Evaluation...\n")

test_loss, test_acc = model.evaluate(test_generator)

print("\nFinal Test Results:")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")