import os
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Input, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# ====== CHANGE THIS ======
BASE_DIR = r"D:\SmartFood_new\dataset"  # <-- your new dataset folder

TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR   = os.path.join(BASE_DIR, "val")
TEST_DIR  = os.path.join(BASE_DIR, "test")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

IMG_SIZE = (224, 224)     # MobileNetV2 works best with 224
BATCH_SIZE = 32

print("TensorFlow:", tf.__version__)
print("Train dir:", TRAIN_DIR)

# ---- Data generators (IMPORTANT: use preprocess_input for MobileNetV2) ----
train_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=25,
    width_shift_range=0.12,
    height_shift_range=0.12,
    zoom_range=0.25,
    shear_range=0.1,
    horizontal_flip=True,
).flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical"
)

val_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input
).flow_from_directory(
    VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical"
)

test_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input
).flow_from_directory(
    TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode="categorical", shuffle=False
)

NUM_CLASSES = train_gen.num_classes
print("Classes:", NUM_CLASSES)

# ---- Build model ----
inputs = Input(shape=(*IMG_SIZE, 3))
base = MobileNetV2(include_top=False, weights="imagenet", input_tensor=inputs)
base.trainable = False

x = GlobalAveragePooling2D()(base.output)
x = Dropout(0.3)(x)
outputs = Dense(NUM_CLASSES, activation="softmax")(x)
model = Model(inputs, outputs)

# ---- Callbacks ----
best_path = os.path.join(MODELS_DIR, "mobilenet_best_head.keras")
ckpt = ModelCheckpoint(best_path, monitor="val_accuracy", save_best_only=True, verbose=1)
es = EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1)
rlr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1)

# ===== Phase 1: Train head =====
model.compile(
    optimizer=Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=5, name="top5_acc")]
)

print("\n=== Phase 1: Training head (frozen backbone) ===")
model.fit(train_gen, epochs=15, validation_data=val_gen, callbacks=[ckpt, es, rlr])

# ===== Phase 2: Fine-tune last blocks =====
print("\n=== Phase 2: Fine-tuning backbone ===")
model = tf.keras.models.load_model(best_path)  # start from best head

base = model.layers[1] if isinstance(model.layers[1], tf.keras.Model) else base

# unfreeze last N layers
N_UNFREEZE = 50
for layer in base.layers[:-N_UNFREEZE]:
    layer.trainable = False
for layer in base.layers[-N_UNFREEZE:]:
    layer.trainable = True

# keep BatchNorm frozen (VERY IMPORTANT)
for layer in base.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=Adam(1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=5, name="top5_acc")]
)

best_ft_path = os.path.join(MODELS_DIR, "mobilenet_best_finetuned.keras")
ckpt2 = ModelCheckpoint(best_ft_path, monitor="val_accuracy", save_best_only=True, verbose=1)
es2 = EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1)
rlr2 = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1)

model.fit(train_gen, epochs=12, validation_data=val_gen, callbacks=[ckpt2, es2, rlr2])

# ---- Evaluate ----
print("\n=== Evaluate on TEST ===")
loss, acc, top5 = model.evaluate(test_gen, verbose=1)
print("\n==============================")
print("FINAL TEST LOSS     :", float(loss))
print("FINAL TEST TOP-1 ACC:", float(acc))
print("FINAL TEST TOP-5 ACC:", float(top5))
print("==============================\n")

# ---- Save class mapping for inference ----
labels_path = os.path.join(MODELS_DIR, "class_indices.json")
with open(labels_path, "w") as f:
    json.dump({v: k for k, v in train_gen.class_indices.items()}, f)

print("Saved model:", best_ft_path)
print("Saved labels:", labels_path)
