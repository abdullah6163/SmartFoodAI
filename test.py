import tensorflow as tf
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
MODEL_PATH = r"D:\SmartFood_new\dataset\models\mobilenet_best_finetuned.keras"
TEST_DIR = r"D:\SmartFood_new\dataset\test"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
model = tf.keras.models.load_model(MODEL_PATH)
test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
)

test_gen = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)
pred_probs = model.predict(test_gen)
y_pred = np.argmax(pred_probs, axis=1)
y_true = test_gen.classes
accuracy = np.mean(y_pred == y_true)
print("Test Accuracy:", accuracy)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(14, 12))
sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=test_gen.class_indices.keys(),
    yticklabels=test_gen.class_indices.keys(),
    fmt="d",
    cbar=True
)
report = classification_report(
    y_true,
    y_pred,
    target_names=test_gen.class_indices.keys()
)
print(report)

