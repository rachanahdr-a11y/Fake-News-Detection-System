
import streamlit as st
from app.predict_news import predict_news_details

# Page configuration
st.set_page_config(
    page_title="Fake and Real News Detection",
    page_icon="📰",
    layout="centered"
)

# Application title
st.title("📰 Fake and Real News Detection System")

st.write(
    "Enter a news headline, a full news article, "
    "or both to get a machine learning prediction."
)

st.divider()

# User inputs
st.subheader("Enter News Information")

headline = st.text_input(
    "News Headline",
    placeholder="Enter the news headline here..."
)

article = st.text_area(
    "Full News Article",
    placeholder="Paste the complete news article here...",
    height=250
)

# Prediction button
if st.button("🔍 Detect News", use_container_width=True):

    if not headline.strip() and not article.strip():

        st.warning("Please enter a headline or news article.")

    else:

        # Combine headline and article
        news_text = headline.strip() + " " + article.strip()

        try:
            with st.spinner("Analyzing news..."):

                result = predict_news_details(news_text)

            st.divider()
            st.subheader("Prediction Result")

            if result["prediction"] == "Fake News":

                st.error("🚨 FAKE NEWS")

            else:

                st.success("✅ REAL NEWS")

            # Confidence
            st.metric(
                "Model Confidence",
                f'{result["confidence"]}%'
            )

            # Probability details
            st.write("### Prediction Probabilities")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Fake News",
                    f'{result["fake_probability"]}%'
                )

            with col2:
                st.metric(
                    "Real News",
                    f'{result["real_probability"]}%'
                )

            # Short input warning
            if not article.strip() or len(news_text.split()) < 30:

                st.warning(
                    "You provided limited news content. "
                    "Predictions from short headlines may be less reliable. "
                    "For better results, provide the complete article."
                )

            st.info(
                "Note: This system predicts using patterns learned "
                "from its training dataset. It does not independently "
                "verify the factual accuracy of news."
            )

        except Exception as e:

            st.error(f"Prediction Error: {e}")

# Footer
st.divider()

st.caption(
    "Fake and Real News Detection System | "
    "Python | Machine Learning | Random Forest | TF-IDF"
)
