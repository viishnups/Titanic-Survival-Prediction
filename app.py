import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ==========================================
# LOAD TRAINED MODEL AND IMPUTER
# ==========================================

model = joblib.load('titanic_model.pkl')
imputer = joblib.load('titanic_imputer.pkl')

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main-title {
    text-align: center;
    font-size: 35px;
    font-weight: bold;
    color: #2196F3;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: 16px;
}

.result-card {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    margin-top: 15px;
}

.success-card {
    background-color: #E8F5E9;
    border: 2px solid #4CAF50;
}

.failure-card {
    background-color: #FFEBEE;
    border: 2px solid #EF5350;
}

.result-heading {
    font-size: 30px;
    font-weight: bold;
}

.probability {
    font-size: 42px;
    font-weight: bold;
}

.small-text {
    font-size: 14px;
    color: #666;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🚢 Titanic Survival Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Based Survival Analysis</div>',
    unsafe_allow_html=True
)

st.divider()

st.write(
    "Enter passenger details below to predict "
    "whether the passenger would have survived."
)

# ==========================================
# PASSENGER INPUT SECTION
# ==========================================

st.subheader("👤 Passenger Information")

col1, col2 = st.columns(2)

with col1:

    pclass = st.selectbox(
        "Passenger Class",
        [1, 2, 3],
        index=None,
        format_func=lambda x: f"Class {x}",
        placeholder="Select Passenger Class"
    )

    sex = st.selectbox(
        "Sex",
        ["male", "female"],
        index=None,
        placeholder="Select Gender"
    )

    age = st.number_input(
        "Age",
        min_value=0.0,
        max_value=100.0,
        value=None,
        step=1.0,
        placeholder="Enter Age"
    )

    title = st.selectbox(
        "Title",
        ["Mr", "Mrs", "Miss", "Master", "Rare"],
        index=None,
        placeholder="Select Title"
    )

with col2:

    sibsp = st.number_input(
        "Siblings / Spouses Aboard",
        min_value=0,
        max_value=10,
        value=None,
        placeholder="Enter Number"
    )

    parch = st.number_input(
        "Parents / Children Aboard",
        min_value=0,
        max_value=10,
        value=None,
        placeholder="Enter Number"
    )

    fare = st.number_input(
        "Ticket Fare ($)",
        min_value=0.0,
        max_value=600.0,
        value=None,
        step=1.0,
        placeholder="Enter Ticket Fare"
    )

    embarked = st.selectbox(
        "Port of Embarkation",
        ["S", "C", "Q"],
        index=None,
        placeholder="Select Port",
        format_func=lambda x: {
            "S": "Southampton (S)",
            "C": "Cherbourg (C)",
            "Q": "Queenstown (Q)"
        }[x]
    )

has_cabin = st.checkbox(
    "Passenger had a registered Cabin",
    value=False
)

st.divider()

# ==========================================
# PREDICTION BUTTON
# ==========================================

if st.button(
    "🔍 Predict Survival",
    type="primary",
    use_container_width=True
):

    # ======================================
    # INPUT VALIDATION
    # ======================================

    if any(value is None for value in [
        pclass, sex, age, title,
        sibsp, parch, fare, embarked
    ]):

        st.warning("⚠️ Please fill in all required fields.")

    else:

        # ==================================
        # INPUT DATA
        # ==================================

        input_data = pd.DataFrame([{
            'PassengerId': 0,
            'Pclass': pclass,
            'Age': age,
            'SibSp': sibsp,
            'Parch': parch,
            'Fare': fare,
            'Has_Cabin': 1 if has_cabin else 0,
            'Embarked_Q': 1 if embarked == 'Q' else 0,
            'Embarked_S': 1 if embarked == 'S' else 0,
            'Title_Miss': 1 if title == 'Miss' else 0,
            'Title_Mr': 1 if title == 'Mr' else 0,
            'Title_Mrs': 1 if title == 'Mrs' else 0,
            'Title_Rare': 1 if title == 'Rare' else 0,
            'Sex_male': 1 if sex == 'male' else 0
        }])

        # ==================================
        # APPLY IMPUTER
        # ==================================

        input_imputed = imputer.transform(input_data)

        # ==================================
        # MODEL PREDICTION
        # ==================================

        prediction = model.predict(input_imputed)[0]

        probabilities = model.predict_proba(input_imputed)[0]

        # Get probability using actual model class order

        survival_index = list(model.classes_).index(1)
        death_index = list(model.classes_).index(0)

        survival_probability = probabilities[survival_index] * 100
        death_probability = probabilities[death_index] * 100

        # ======================================
        # FINAL PREDICTION DASHBOARD
        # ======================================

        st.divider()

        st.subheader("📊 Final Prediction Result")

        if prediction == 1:

            st.markdown("""
            <div class="result-card success-card">
                <div class="result-heading" style="color:#2E7D32;">
                    🎉 PASSENGER SURVIVED
                </div>
                <p style="color:#333;">
                    The Logistic Regression model predicts
                    that this passenger survived.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-card failure-card">
                <div class="result-heading" style="color:#C62828;">
                    💀 DID NOT SURVIVE
                </div>
                <p style="color:#333;">
                    The Logistic Regression model predicts
                    that this passenger did not survive.
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        # ==================================
        # SURVIVAL PROBABILITY
        # ==================================

        st.subheader("Survival Probability")

        st.markdown(
            f"""
            <div style="text-align:center;">
                <div class="probability"
                     style="color:#2E86DE;">
                    {survival_probability:.2f}%
                </div>
                <div class="small-text">
                    Estimated Probability of Survival
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(float(survival_probability / 100))

        st.write("")

        # ==================================
        # PROBABILITY COMPARISON
        # ==================================

        st.subheader("📈 Probability Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                label="✅ Survived",
                value=f"{survival_probability:.2f}%"
            )

        with col2:
            st.metric(
                label="❌ Did Not Survive",
                value=f"{death_probability:.2f}%"
            )

        # ==================================
        # PROBABILITY BAR CHART
        # ==================================

        fig, ax = plt.subplots(figsize=(9, 5))

        outcomes = ["Survived", "Did Not Survive"]

        probability_values = [
            survival_probability,
            death_probability
        ]

        bars = ax.bar(
            outcomes,
            probability_values,
            width=0.5
        )

        ax.set_xlabel("Prediction Outcome")
        ax.set_ylabel("Probability (%)")

        ax.set_title("Titanic Survival Probability Analysis")

        ax.set_ylim(0, 110)

        # X-axis Labels Horizontal

        ax.tick_params(
            axis='x',
            labelrotation=0
        )

        # Display Percentage Above Bars

        for bar in bars:

            height = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 1,
                f"{height:.2f}%",
                ha='center',
                fontsize=11
            )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.divider()

        # ==================================
        # PASSENGER SUMMARY
        # ==================================

        st.subheader("👤 Passenger Details Summary")

        summary_col1, summary_col2 = st.columns(2)

        with summary_col1:

            st.write(f"**Passenger Class:** {pclass}")
            st.write(f"**Gender:** {sex.title()}")
            st.write(f"**Age:** {age}")
            st.write(f"**Title:** {title}")

        with summary_col2:

            st.write(f"**Siblings / Spouses:** {sibsp}")
            st.write(f"**Parents / Children:** {parch}")
            st.write(f"**Ticket Fare:** ${fare:.2f}")
            st.write(
                f"**Cabin Registered:** {'Yes' if has_cabin else 'No'}"
            )

        port_names = {
            'S': 'Southampton',
            'C': 'Cherbourg',
            'Q': 'Queenstown'
        }

        st.write(
            f"**Embarkation Port:** {port_names[embarked]}"
        )

        st.divider()

        st.success(
            "Prediction analysis completed successfully! 🚢"
        )