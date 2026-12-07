# 🍽️ SmartFoodAI – Food Recognition & Nutrition Analysis

SmartFoodAI is a deep learning-based application that identifies food items from images and provides nutritional insights using an AI-powered food classification model.

## Features

- **Food Recognition:** Classifies images into 50 food categories using a fine-tuned MobileNetV2 model.
- **Top-5 Predictions:** Displays the five most likely food classes with confidence scores.
- **Nutrition Analysis:** Provides calories, protein, fat, sugar, and fiber information.
- **Health Insights:** Generates basic food health assessments and dietary suggestions.
- **Unknown Detection:** Identifies uncertain predictions using a confidence threshold.

## Technologies Used

- Python
- TensorFlow & Keras
- MobileNetV2
- Streamlit
- NumPy & Pandas
- Pillow

## Project Structure

```text
SmartFoodAI/
├── app.py
├── inference.py
├── health_classifier.py
├── train_mobilenet_new.py
├── requirements.txt
├── models/
│   ├── mobilenet_best_finetuned.keras
│   └── class_indices.json
└── data/
    └── nutrition_50_new.csv
```

## Installation & Usage

**1. Clone the repository**

```bash
git clone https://github.com/abdullah6163/SmartFoodAI.git
cd SmartFoodAI
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Run the application**

```bash
streamlit run app.py
```

## Model Information

- Architecture: MobileNetV2
- Input Size: 224 × 224 pixels
- Output Classes: 50
- Training Strategy: Two-phase training with fine-tuning
- Model Format: Keras (.keras)

## Disclaimer

SmartFoodAI is an experimental project intended for educational purposes. Nutritional values and health insights are estimates and should not be considered professional dietary or medical advice.
