import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Augmentation settings
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.8,1.2],
    validation_split=0.2
)

# Load dataset
train_data = train_datagen.flow_from_directory(
    'dataset/',
    target_size=(96,96),
    batch_size=16,
    class_mode='categorical',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    'dataset/',
    target_size=(96,96),
    batch_size=16,
    class_mode='categorical',
    subset='validation'
)