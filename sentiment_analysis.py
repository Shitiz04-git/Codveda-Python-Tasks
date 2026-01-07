import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
import nltk
from nltk.corpus import stopwords
import re
import warnings
warnings.filterwarnings('ignore')

# Download stopwords (first time only)
nltk.download('stopwords')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ====================== 1. LOAD DATASET ======================
print("📂 Loading dataset...")

# आप अपना dataset यहाँ load करें
# यहाँ मैं एक example dataset का link दे रहा हूँ (IMDB reviews)
# अगर आपके पास अपना CSV/Excel है तो उसे load करें
try:
    # Option 1: Load from CSV (अगर आपके पास file है)
    # df = pd.read_csv('your_dataset.csv')
    
    # Option 2: Load IMDB dataset from TensorFlow (example)
    import tensorflow_datasets as tfds
    print("Downloading IMDB dataset...")
    (train_data, test_data), info = tfds.load('imdb_reviews/subwords8k', 
                                              split=['train', 'test'], 
                                              as_supervised=True, 
                                              with_info=True)
    
    # Convert to numpy arrays
    train_sentences, train_labels = [], []
    test_sentences, test_labels = [], []
    
    for sent, lab in train_data.take(25000):  # 25k samples
        train_sentences.append(sent.numpy().decode('utf-8'))
        train_labels.append(lab.numpy())
    
    for sent, lab in test_data.take(2500):  # 2.5k samples
        test_sentences.append(sent.numpy().decode('utf-8'))
        test_labels.append(lab.numpy())
    
    df_train = pd.DataFrame({'text': train_sentences, 'label': train_labels})
    df_test = pd.DataFrame({'text': test_sentences, 'label': test_labels})
    
    print(f"✅ Training samples: {len(df_train)}")
    print(f"✅ Test samples: {len(df_test)}")
    
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    print("Creating dummy dataset for testing...")
    # Dummy data if no dataset available
    data = {
        'text': [
            "I loved this movie! It was amazing.",
            "Terrible film, waste of time.",
            "It was okay, not great not bad.",
            "The acting was brilliant!",
            "I hated every minute of it.",
            "A masterpiece of cinema.",
            "Boring and predictable.",
            "One of the best films I've seen."
        ],
        'label': [1, 0, 1, 1, 0, 1, 0, 1]  # 1=positive, 0=negative
    }
    df = pd.DataFrame(data)
    df_train, df_test = train_test_split(df, test_size=0.25, random_state=42)

# ====================== 2. TEXT PREPROCESSING ======================
print("🔄 Preprocessing text...")

def clean_text(text):
    """Clean and preprocess text"""
    if not isinstance(text, str):
        return ""
    # Convert to lowercase
    text = text.lower()
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Remove mentions and hashtags
    text = re.sub(r'@\w+|#\w+', '', text)
    # Remove punctuation and numbers
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Apply cleaning
if 'df_train' in locals():
    df_train['cleaned_text'] = df_train['text'].apply(clean_text)
    df_test['cleaned_text'] = df_test['text'].apply(clean_text)
    texts = list(df_train['cleaned_text']) + list(df_test['cleaned_text'])
    train_labels = list(df_train['label'])
    test_labels = list(df_test['label'])
else:
    df['cleaned_text'] = df['text'].apply(clean_text)
    texts = list(df['cleaned_text'])
    labels = list(df['label'])
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )

# ====================== 3. TOKENIZATION ======================
print("🔤 Tokenizing text...")

VOCAB_SIZE = 10000
MAX_LENGTH = 200
OOV_TOKEN = "<OOV>"

tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token=OOV_TOKEN)
if 'train_texts' in locals():
    tokenizer.fit_on_texts(train_texts)
    train_sequences = tokenizer.texts_to_sequences(train_texts)
    test_sequences = tokenizer.texts_to_sequences(test_texts)
else:
    tokenizer.fit_on_texts(texts)
    train_sequences = tokenizer.texts_to_sequences(df_train['cleaned_text'])
    test_sequences = tokenizer.texts_to_sequences(df_test['cleaned_text'])

# Padding sequences
train_padded = pad_sequences(train_sequences, maxlen=MAX_LENGTH, padding='post', truncating='post')
test_padded = pad_sequences(test_sequences, maxlen=MAX_LENGTH, padding='post', truncating='post')

# Convert to numpy arrays
train_padded = np.array(train_padded)
test_padded = np.array(test_padded)
train_labels = np.array(train_labels)
test_labels = np.array(test_labels)

print(f"✅ Vocabulary size: {len(tokenizer.word_index)}")
print(f"✅ Training data shape: {train_padded.shape}")
print(f"✅ Testing data shape: {test_padded.shape}")

# ====================== 4. BUILD MODEL ======================
print("🧠 Building LSTM model...")

EMBEDDING_DIM = 128
LSTM_UNITS = 64

model = Sequential([
    Embedding(VOCAB_SIZE, EMBEDDING_DIM, input_length=MAX_LENGTH),
    Bidirectional(LSTM(LSTM_UNITS, return_sequences=True)),
    Dropout(0.5),
    Bidirectional(LSTM(LSTM_UNITS // 2)),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()

# ====================== 5. TRAIN MODEL ======================
print("🚀 Training model...")

EPOCHS = 10
BATCH_SIZE = 32

# Early stopping to prevent overfitting
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

history = model.fit(
    train_padded,
    train_labels,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)

# ====================== 6. EVALUATE MODEL ======================
print("📊 Evaluating model...")

loss, accuracy = model.evaluate(test_padded, test_labels, verbose=0)
print(f"✅ Test Loss: {loss:.4f}")
print(f"✅ Test Accuracy: {accuracy*100:.2f}%")

# ====================== 7. SAVE MODEL & PLOTS ======================
print("💾 Saving model...")

# Save model
model.save('sentiment_model.keras')
print("✅ Model saved as 'sentiment_model.keras'")

# Save tokenizer (important for predictions)
import pickle
with open('tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
print("✅ Tokenizer saved as 'tokenizer.pickle'")

# Plot training history
plt.figure(figsize=(12, 4))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('training_history.png', dpi=300)
plt.show()
print("✅ Training plot saved as 'training_history.png'")

print("\n🎉 Training completed successfully!")
print("📁 Files created:")
print("   - sentiment_model.keras")
print("   - tokenizer.pickle")
print("   - training_history.png")