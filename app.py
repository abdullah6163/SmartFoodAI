import os
import tempfile
import streamlit as st

from inference import predict_food
from health_classifier import classify_health, get_nutrition


def build_health_badge(label: str) -> str:
    """Return a small colored badge for health label."""
    if label == "Healthy":
        color = "#16a34a"  # green
        emoji = "✅"
    elif label == "Moderately healthy":
        color = "#facc15"  # yellow-ish
        emoji = "☑️"
    elif label == "Moderately unhealthy":
        color = "#f97316"  # orange
        emoji = "⚠️"
    elif label == "Unhealthy":
        color = "#dc2626"  # red
        emoji = "⛔"
    else:
        color = "#6b7280"  # gray
        emoji = "❔"

    return f"""
    <span style="
        display:inline-block;
        padding:4px 10px;
        border-radius:999px;
        background-color:{color}20;
        color:{color};
        font-weight:600;
        font-size:0.9rem;
    ">{emoji} {label}</span>
    """


def run_app():
    st.set_page_config(
        page_title="SmartFood AI",
        page_icon="🍽",
        layout="wide"
    )

    # ---- Custom minimal CSS ----
    st.markdown(
        """
        <style>
        .main {
            background: radial-gradient(circle at top left, #fef3c7 0, #ffffff 40%, #e0f2fe 100%);
        }
        .stApp {
            font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .smart-header {
            padding: 1.2rem 1.5rem;
            border-radius: 1rem;
            background: linear-gradient(135deg, #0ea5e9 0%, #22c55e 50%, #f97316 100%);
            color: white;
        }
        .smart-card {
            padding: 1rem 1.2rem;
            border-radius: 1rem;
            background-color: #ffffffcc;
            box-shadow: 0 8px 20px rgb(15 23 42 / 0.08);
            border: 1px solid #e5e7eb;
        }
        .smart-section-title {
            font-weight: 600;
            font-size: 1.1rem;
            margin-bottom: 0.35rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # ---- Header ----
    st.markdown(
        """
        <div class="smart-header">
          <h1 style="margin-bottom:0.4rem;">🍽 SmartFood AI</h1>
          <p style="margin:0; opacity:0.9;">
            Deep-learning powered food recognition with nutrition & health analysis.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    # ---- Sidebar ----
    st.sidebar.title("⚙️ Settings")

    serving_size = st.sidebar.slider(
        "Assumed serving size (grams)",
        min_value=50,
        max_value=400,
        value=200,
        step=50,
        help="Used to estimate total calories from per-100 g values.",
    )

    conf_threshold = st.sidebar.slider(
        "Low-confidence warning threshold",
        min_value=0.2,
        max_value=0.8,
        value=0.4,
        step=0.05,
        help="If model confidence is below this, a warning will be shown.",
    )

    st.sidebar.markdown("---")
    st.sidebar.caption("SmartFood AI")

    # ---- Upload area ----
    upload_col, info_col = st.columns([2, 3])

    with upload_col:
        st.subheader("📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a food image (JPG/PNG)", type=["jpg", "jpeg", "png"]
        )

    with info_col:
        st.subheader("ℹ️ How it works")
        st.markdown(
            """
            1. **Detects the food** using a fine-tuned MobileNetV2 model (50 classes).  
            2. **Loads nutrition info** (calories, fat, sugar, etc.) from a custom database.  
            3. **Classifies the meal** as *Healthy*, *Moderately healthy*, *Moderately unhealthy* or *Unhealthy*.  
            4. **Gives diet suggestions** + healthier alternatives when possible.  
            """
        )

    if uploaded_file is None:
        st.info("👆 Upload a food image on the left to start the analysis.")
        return

    # Show uploaded image in a card
    st.write("")
    img_col, analysis_col = st.columns([1.2, 1.8])

    with img_col:
        st.markdown('<div class="smart-card">', unsafe_allow_html=True)
        st.markdown('<div class="smart-section-title">🖼 Uploaded image</div>', unsafe_allow_html=True)
        st.image(uploaded_file, use_column_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Save to temp file for prediction
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    # Run prediction
    with st.spinner("Analyzing image with SmartFood model..."):
        result = predict_food(tmp_path, unknown_threshold=conf_threshold, top_k=5)

    # Clean temp file
    try:
        os.remove(tmp_path)
    except OSError:
        pass

    food_class = result["class_name"]
    confidence = result["confidence"]
    is_unknown = result["is_unknown"]
    top_classes = result.get("top_classes", [])
    top_probs = result.get("top_probs", [])

    readable_main = food_class.replace("_", " ").title()

    # ---- Prediction card ----
    with analysis_col:
        st.markdown('<div class="smart-card">', unsafe_allow_html=True)
        st.markdown('<div class="smart-section-title">🤖 Model prediction</div>', unsafe_allow_html=True)

        top_cols = st.columns([1.3, 1, 1])
        top_cols[0].metric("Predicted class", readable_main)
        top_cols[1].metric("Confidence", f"{confidence*100:.2f}%")
        top_cols[2].metric("Confidence status", "Low" if is_unknown else "OK")

        # ✅ Low confidence UX
        if is_unknown:
            st.warning(
                f" The model is not sure about this prediction (confidence {confidence*100:.1f}%).\n\n"
                "✅ Possible foods (Top-5) are shown below.\n"
                "📸 Please upload a clearer image (good lighting, close-up, single food item)."
            )
            st.info(
                "📷 Photo tips to improve accuracy:\n"
                "- Take the photo closer (food should fill most of the frame)\n"
                "- Avoid heavy shadows / low light\n"
                "- Use one food item (not multiple dishes)\n"
                "- Reduce background clutter"
            )

        # ---- Top-5 list (Top-1 highlighted more) ----
        if top_classes and top_probs:
            st.markdown("---")
            st.markdown("**Top-5 predictions:**")
            for i, (cls, prob) in enumerate(zip(top_classes, top_probs), start=1):
                name = cls.replace("_", " ").title()
                if i == 1:
                    st.markdown(
                        f"""
                        <div style="
                            padding:10px 12px;
                            border-radius:12px;
                            border:1px solid #e5e7eb;
                            background:#f8fafc;
                            font-weight:700;
                            font-size:1.05rem;
                            ">
                            ⭐ <span>{i}. {name}</span>
                            <span style="float:right;">{prob*100:.1f}%</span>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(f"{i}. **{name}** — {prob*100:.1f}%")

        st.markdown("</div>", unsafe_allow_html=True)

    # ---- Nutrition + health analysis ----
    nut = get_nutrition(food_class)
    if nut is None:
        st.error("No nutrition data available for this food class in nutrition_50_new.csv.")
        return

    calories_100 = float(nut["calories_per_100g"])
    fat = float(nut["fat"])
    sat_fat = float(nut["saturated_fat"])
    sugar = float(nut["sugar"])
    protein = float(nut["protein"])
    fiber = float(nut["fiber"])
    category = str(nut["category"])

    est_calories_serving = calories_100 * (serving_size / 100.0)

    # ✅ Health classification + diet suggestion (portion-aware)
    health_label, reasons, suggestion = classify_health(food_class, serving_size_g=serving_size)
    badge_html = build_health_badge(health_label)

    st.write("")
    bottom_left, bottom_right = st.columns([1.3, 1.7])

    with bottom_left:
        st.markdown('<div class="smart-card">', unsafe_allow_html=True)
        st.markdown('<div class="smart-section-title">📊 Nutrition overview</div>', unsafe_allow_html=True)

        st.markdown(f"**Category:** `{category}`")
        st.markdown("**Per 100 g (approx):**")
        st.markdown(
            f"- Calories: **{calories_100:.1f} kcal**  \n"
            f"- Fat: **{fat:.1f} g** (saturated: {sat_fat:.1f} g)  \n"
            f"- Sugar: **{sugar:.1f} g**  \n"
            f"- Protein: **{protein:.1f} g**  \n"
            f"- Fiber: **{fiber:.1f} g**"
        )

        st.markdown("---")
        st.markdown(
            f"**Assumed serving size:** `{serving_size} g`  \n"
            f"🔥 **Estimated calories for this serving:** **{est_calories_serving:.1f} kcal**"
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with bottom_right:
        st.markdown('<div class="smart-card">', unsafe_allow_html=True)
        st.markdown('<div class="smart-section-title">❤️ Health assessment</div>', unsafe_allow_html=True)

        st.markdown(badge_html, unsafe_allow_html=True)
        st.write("")
        st.markdown("**Why this decision?**")
        for r in reasons:
            st.markdown(f"- {r}")

        st.markdown("")
        st.markdown("**Diet suggestion:**")
        st.success(suggestion)

        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.caption("SmartFood AI")


if __name__ == "__main__":
    run_app()
