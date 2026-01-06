# final_train.py - FINAL COMPREHENSIVE TRAINING SCRIPT
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split

print("="*60)
print("🎯 FINAL SENTIMENT ANALYSIS TRAINING")
print("="*60)

# ====================== 1. ENHANCED DATASET ======================
print("\n📊 Creating enhanced dataset...")

# Expanded dataset with more variety
positive_reviews = [
    "good excellent amazing fantastic superb awesome brilliant",
    "I loved this movie it was wonderful",
    "Great acting and direction",
    "One of the best films I have seen",
    "Highly recommended must watch",
    "Beautiful cinematography and music",
    "Emotional and heart touching",
    "Inspiring and motivational",
    "Funny and entertaining comedy",
    "Action sequences were thrilling",
    "Outstanding performance by the cast",
    "Masterpiece of cinema",
    "Absolutely brilliant screenplay",
    "Captivating story from start to finish",
    "Exceptional visual effects",
    "Heartwarming and uplifting",
    "Hilarious and laugh-out-loud funny",
    "Thrilling and suspenseful",
    "Perfectly directed and edited",
    "A cinematic triumph"
]

negative_reviews = [
    "bad terrible horrible awful worst poor disgusting",
    "This film was terrible waste of time",
    "Poor script and bad acting",
    "One of the worst movies ever",
    "Do not watch avoid this film",
    "Boring and slow pointless",
    "Annoying and frustrating",
    "Depressing and sad",
    "Not funny at all boring",
    "Fight scenes were poorly done",
    "Disappointing and underwhelming",
    "Complete waste of money",
    "Awful dialogue and plot",
    "Terrible special effects",
    "Boring and predictable",
    "Painfully slow pacing",
    "Unbearable to watch",
    "Worst movie I've ever seen",
    "Pathetic attempt at storytelling",
    "Should be avoided at all costs"
]

reviews = positive_reviews + negative_reviews
labels = [1] * len(positive_reviews) + [0] * len(negative_reviews)

print(f"✅ Total samples: {len(reviews)}")
print(f"✅ Positive: {sum(labels)} | Negative: {len(labels)-sum(labels)}")

# ====================== 2. TOKENIZER ======================
print("\n🔤 Creating tokenizer...")

tokenizer = Tokenizer(num_words=1000, oov_token="<OOV>")
tokenizer.fit_on_texts(reviews)

word_index = tokenizer.word_index
print(f"✅ Unique words: {len(word_index)}")

# Save tokenizer
with open('tokenizer.pickle', 'wb') as f:
    pickle.dump(tokenizer, f, protocol=pickle.HIGHEST_PROTOCOL)
print("💾 tokenizer.pickle SAVED!")

# ====================== 3. DATA AUGMENTATION ======================
print("\n🔄 Applying data augmentation...")

def augment_text(text):
    """Simple text augmentation for better training"""
    augmented = []

    # Original
    augmented.append(text)

    # Remove some words randomly (simple augmentation)
    words = text.split()
    if len(words) > 3:
        # Remove 1-2 random words
        for _ in range(min(2, len(words)//3)):
            if len(words) > 2:
                import random
                idx = random.randint(0, len(words)-1)
                words.pop(idx)
                augmented.append(' '.join(words))

    return augmented

# Apply augmentation
augmented_reviews = []
augmented_labels = []

for review, label in zip(reviews, labels):
    augmented = augment_text(review)
    augmented_reviews.extend(augmented)
    augmented_labels.extend([label] * len(augmented))

reviews = augmented_reviews
labels = augmented_labels

print(f"✅ After augmentation: {len(reviews)} samples")

# ====================== 4. PREPARE DATA ======================
sequences = tokenizer.texts_to_sequences(reviews)
padded = pad_sequences(sequences, maxlen=20, padding='post', truncating='post')

X = np.array(padded)
y = np.array(labels)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"✅ Train shape: {X_train.shape} | Test shape: {X_test.shape}")

# ====================== 4. IMPROVED MODEL ======================
print("\n🤖 Building improved model...")

model = tf.keras.Sequential([
    tf.keras.layers.Embedding(1000, 16, input_length=20),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("📋 Model summary:")
model.summary()

# ====================== 5. TRAINING ======================
print("\n🚀 Training for 20 epochs...")

history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=8,
    validation_data=(X_test, y_test),
    verbose=1,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True
        )
    ]
)

# ====================== 6. EVALUATION ======================
print("\n📊 Evaluating model...")
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(".4f")

# ====================== 7. SAVE MODEL ======================
print("\n💾 Saving model...")
model.save('sentiment_model.keras')
print("✅ sentiment_model.keras SAVED!")

# ====================== 8. TEST PREDICTIONS ======================
print("\n🎯 Testing predictions:")

test_cases = [
    "I loved this amazing film",
    "Terrible waste of time",
    "Good but not great",
    "Excellent superb fantastic",
    "Boring and bad",
    "Wonderful experience",
    "Absolutely horrible movie",
    "Brilliant masterpiece"
]

for text in test_cases:
    seq = tokenizer.texts_to_sequences([text])
    pad_seq = pad_sequences(seq, maxlen=20, padding='post', truncating='post')
    pred = model.predict(pad_seq, verbose=0)[0][0]

    sentiment = "POSITIVE 👍" if pred > 0.5 else "NEGATIVE 👎"
    print(".3f")

# ====================== 9. PLOT TRAINING HISTORY ======================
print("\n📈 Generating training plots...")

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.plot(history.history['accuracy'], label='Train', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation', linewidth=2)
plt.title('Accuracy', fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(alpha=0.3)

plt.subplot(1, 3, 2)
plt.plot(history.history['loss'], label='Train', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation', linewidth=2)
plt.title('Loss', fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(alpha=0.3)

plt.subplot(1, 3, 3)
epochs = range(1, len(history.history['accuracy']) + 1)
plt.scatter(epochs, history.history['accuracy'], label='Train Acc', alpha=0.7)
plt.scatter(epochs, history.history['val_accuracy'], label='Val Acc', alpha=0.7)
plt.title('Accuracy Scatter', fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
print("✅ training_history.png SAVED!")

# ====================== 10. VERIFY FILES ======================
print("\n📁 Checking created files:")

files = ['sentiment_model.keras', 'tokenizer.pickle', 'training_history.png']
for file in files:
    if os.path.exists(file):
        print(f"✅ {file} - EXISTS ({os.path.getsize(file)} bytes)")
    else:
        print(f"❌ {file} - MISSING")

print("\n" + "="*60)
print("🎉 FINAL TRAINING COMPLETED SUCCESSFULLY!")
print("="*60)
print("\n➡️ Now run: python predict_sentiment.py")