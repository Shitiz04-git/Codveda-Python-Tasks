# predict_sentiment.py - INTERACTIVE SENTIMENT PREDICTION
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import re

print("="*60)
print("🤖 SENTIMENT ANALYSIS PREDICTOR")
print("="*60)

# ====================== LOAD MODEL & TOKENIZER ======================
print("\n🔄 Loading model and tokenizer...")

try:
    model = tf.keras.models.load_model('sentiment_model.keras')
    with open('tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
    print("✅ Model and tokenizer loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("💡 Please train the model first by running: python final_train.py")
    exit()

# ====================== TEXT CLEANING FUNCTION ======================
def clean_text(text):
    """Clean and preprocess text for prediction"""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    text = re.sub(r'\d+', '', text)      # Remove numbers
    text = re.sub(r'\s+', ' ', text)     # Remove extra spaces
    return text.strip()

# ====================== PREDICTION FUNCTION ======================
def predict_sentiment(text):
    """Predict sentiment of input text"""
    cleaned = clean_text(text)

    if not cleaned:
        return "NEUTRAL", 0.5, "Empty or invalid text"

    sequence = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(sequence, maxlen=2, padding='post', truncating='post')
    prediction = model.predict(padded, verbose=0)[0][0]

    if prediction >= 0.7:
        sentiment = "POSITIVE 👍"
        confidence = "High"
    elif prediction >= 0.6:
        sentiment = "POSITIVE 👍"
        confidence = "Medium"
    elif prediction >= 0.4:
        sentiment = "NEUTRAL 😐"
        confidence = "Low"
    elif prediction >= 0.3:
        sentiment = "NEGATIVE 👎"
        confidence = "Medium"
    else:
        sentiment = "NEGATIVE 👎"
        confidence = "High"

    return sentiment, prediction, confidence

# ====================== DISPLAY PREDICTION ======================
def display_prediction(text, sentiment, score, confidence):
    """Display prediction results nicely"""
    print(f"\n📝 Input Text: '{text}'")
    print(f"🧹 Cleaned Text: '{clean_text(text)}'")
    print(f"🎯 Sentiment: {sentiment}")
    print(f"📊 Score: {score:.4f}")
    print(f"🎚️  Confidence: {confidence}")
    print("-" * 50)

# ====================== MAIN INTERACTIVE LOOP ======================
def main():
    print("\n💬 Welcome to Sentiment Analysis Predictor!")
    print("📝 Enter text to analyze sentiment (or 'quit' to exit)")
    print("💡 Tip: Try movie reviews, comments, or any text!")

    while True:
        try:
            user_input = input("\n🔍 Enter text: ").strip()

            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Thanks for using Sentiment Analysis Predictor!")
                break

            if not user_input:
                print("⚠️  Please enter some text!")
                continue

            # Get prediction
            sentiment, score, confidence = predict_sentiment(user_input)

            # Display result
            display_prediction(user_input, sentiment, score, confidence)

        except KeyboardInterrupt:
            print("\n\n👋 Interrupted by user. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            print("💡 Please try again with different text.")

# ====================== QUICK TEST MODE ======================
def quick_test():
    """Run quick test with sample texts"""
    print("\n🧪 Running quick test with sample texts...")

    test_texts = [
        "I loved this movie so much!",
        "This film was absolutely terrible",
        "It was okay, nothing special",
        "Brilliant acting and amazing story",
        "Waste of time, don't watch",
        "The best movie I've ever seen",
        "Horrible plot and bad effects",
        "Decent film with good moments"
    ]

    for text in test_texts:
        sentiment, score, confidence = predict_sentiment(text)
        print(".3f")

    print("\n✅ Quick test completed!")

# ====================== SCRIPT ENTRY POINT ======================
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        quick_test()
    else:
        main()