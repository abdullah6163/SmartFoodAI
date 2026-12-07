# health_classifier.py

import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NUTRITION_CSV = os.path.join(BASE_DIR, "data", "nutrition_50_new.csv")

_nutrition_df = None


def _load_nutrition_df():
    global _nutrition_df
    if _nutrition_df is None:
        if not os.path.exists(NUTRITION_CSV):
            raise FileNotFoundError(f"Nutrition CSV not found at: {NUTRITION_CSV}")
        df = pd.read_csv(NUTRITION_CSV)
        df.set_index("class_name", inplace=True)
        _nutrition_df = df
    return _nutrition_df


def get_nutrition(class_name: str):
    df = _load_nutrition_df()
    if class_name not in df.index:
        return None
    return df.loc[class_name]


# ✅ simple “healthier alternatives” map (you can expand later)
HEALTHIER_ALTERNATIVES = {
    "pizza": ["greek_salad", "caprese_salad"],
    "hamburger": ["grilled_salmon", "caesar_salad"],
    "french_fries": ["seaweed_salad", "beet_salad"],
    "onion_rings": ["greek_salad", "miso_soup"],
    "donuts": ["macarons", "frozen_yogurt"],
    "chocolate_cake": ["fruit_salad", "frozen_yogurt"],  # if you don't have fruit_salad, remove it
    "ice_cream": ["frozen_yogurt"],
    "pork_chop": ["grilled_salmon", "pho"],
    "fried_calamari": ["scallops", "oysters"],
    "fish_and_chips": ["grilled_salmon", "miso_soup"],
    "chicken_wings": ["chicken_curry", "pho"],
    "breakfast_burrito": ["omelette", "french_toast"],
    "tacos": ["caesar_salad", "greek_salad"],
    "samosa": ["hummus", "guacamole"],
    "cup_cakes": ["macarons", "frozen_yogurt"],
}


def _make_diet_tip(label: str, class_name: str, serving_size_g: int | None = None):
    # Small reusable guidance
    if label == "Healthy":
        base = "Good choice overall. Keep portions reasonable and pair with vegetables/water."
    elif label == "Moderately healthy":
        base = "Okay in moderation. Keep portion medium and balance the day with lighter meals."
    elif label == "Moderately unhealthy":
        base = "Try a smaller portion and avoid adding extra sugary drinks/fried sides."
    elif label == "Unhealthy":
        base = "Best as an occasional treat. Choose a small portion and balance with a lighter meal later."
    else:
        base = "Nutrition data is limited. Try balanced portions and add vegetables/protein."

    # Add healthier alternatives if available
    alts = HEALTHIER_ALTERNATIVES.get(class_name, [])
    if alts:
        readable = [a.replace("_", " ").title() for a in alts]
        base += "\n\n**Healthier alternatives:** " + ", ".join(readable)

    # Optional: portion hint based on serving size
    if serving_size_g is not None:
        if serving_size_g >= 300:
            base += "\n\n**Portion tip:** 300g is a large serving — consider reducing the portion for better balance."
        elif serving_size_g <= 100:
            base += "\n\n**Portion tip:** This is a small serving — good for controlling calories."

    return base


def classify_health(class_name: str, serving_size_g: int | None = None):
    """
    Returns:
      (health_label, reasons, suggestion)
    """
    nut = get_nutrition(class_name)
    if nut is None:
        return (
            "Unknown",
            ["No nutrition data found for this food."],
            "No suggestion available because nutrition information is missing.",
        )

    calories_100 = float(nut["calories_per_100g"])
    fat          = float(nut["fat"])
    sat_fat      = float(nut["saturated_fat"])
    sugar        = float(nut["sugar"])
    protein      = float(nut["protein"])
    fiber        = float(nut["fiber"])
    category     = str(nut["category"])
    is_fried     = int(nut.get("is_fried", 0))
    is_proc      = int(nut.get("is_processed_meat", 0))

    score = 100.0
    reasons = []

    if calories_100 > 320:
        score -= 25; reasons.append("high calorie density")
    elif calories_100 > 240:
        score -= 18; reasons.append("moderate-to-high calories")
    elif calories_100 > 180:
        score -= 10; reasons.append("moderate calories")

    if fat > 20:
        score -= 18; reasons.append("high total fat")
    elif fat > 12:
        score -= 10; reasons.append("moderate fat")

    if sat_fat > 8:
        score -= 15; reasons.append("high saturated fat")
    elif sat_fat > 4:
        score -= 8; reasons.append("moderate saturated fat")

    if sugar > 25:
        score -= 18; reasons.append("very high sugar")
    elif sugar > 15:
        score -= 10; reasons.append("moderate sugar")

    if is_fried:
        score -= 15; reasons.append("fried food")
    if is_proc:
        score -= 18; reasons.append("processed meat")

    if fiber >= 3:
        score += 5; reasons.append("good fiber content")
    if category in ["salad", "soup", "seafood"]:
        score += 5; reasons.append(f"generally lighter {category} dish")

    score = max(0, min(100, score))

    if score >= 80:
        label = "Healthy"
    elif score >= 60:
        label = "Moderately healthy"
    elif score >= 45:
        label = "Moderately unhealthy"
    else:
        label = "Unhealthy"

    suggestion = _make_diet_tip(label, class_name, serving_size_g=serving_size_g)

    if not reasons:
        reasons.append("overall balanced profile")

    return label, reasons, suggestion
