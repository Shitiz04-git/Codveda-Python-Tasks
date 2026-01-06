# train_model.py - पहले यह run करें
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

print("="*50)
print("🚀 SENTIMENT ANALYSIS MODEL TRAINING")
print("="*50)

# ====================== 1. CREATE DATASET ======================
print("\n📂 Creating dataset...")

# Movie reviews
reviews = [
    "I loved this movie it was amazing fantastic",
    "Terrible film waste of time horrible",
    "Great acting but weak story average",
    "One of the best films ever excellent",
    "Boring and predictable bad",
    "Absolutely fantastic loved it good",
    "Worst movie ever made terrible",
    "Brilliant performance by actors awesome",
    "Not worth watching poor",
    "Masterpiece of cinema superb",
    "I enjoyed it very much nice",
    "Disappointing would not recommend",
    "The plot was engaging interesting",
    "Too long and dragged boring",
    "Superb direction and acting",
    "Complete waste of money",
    "Heartwarming story beautiful",
    "Awful script and acting",
    "Must watch highly recommend",
    "Skip it not good"
]

# Labels: 1 = Positive, 0 = Negative
labels = [1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]

print(f"✅ Total samples: {len(reviews)}")

# ====================== 2. TOKENIZATION ======================
print("\n🔤 Tokenizing text...")

tokenizer = Tokenizer(num_words=1000, oov_token="<OOV>")
tokenizer.fit_on_texts(reviews)

word_index = tokenizer.word_index
print(f"✅ Vocabulary size: {len(word_index)}")

# Convert to sequences
sequences = tokenizer.texts_to_sequences(reviews)

# Pad sequences (all same length)
padded = pad_sequences(sequences, maxlen=20, padding='post', truncating='post')

# Convert to numpy arrays
X = np.array(padded)
y = np.array(labels)

print(f"✅ Training data shape: {X.shape}")

# ====================== 3. BUILD MODEL ======================
print("\n🧠 Building neural network...")

model = tf.keras.Sequential([
    tf.keras.layers.Embedding(1000, 16, input_length=20),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

print("✅ Model architecture:")
model.summary()

# ====================== 4. TRAIN MODEL ======================
print("\n🚀 Training model...")

history = model.fit(
    X, y,
    epochs=100,
    batch_size=4,
    validation_split=0.2,
    verbose=1
)

# ====================== 5. SAVE MODEL & TOKENIZER ======================
print("\n💾 Saving model and tokenizer...")

# Save model
model.save('sentiment_model.keras')
print("✅ Model saved: 'sentiment_model.keras'")

# Save tokenizer
with open('tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
print("✅ Tokenizer saved: 'tokenizer.pickle'")

# ====================== 6. TEST PREDICTIONS ======================
print("\n🎯 Testing predictions...")

test_texts = [
    "I loved this film it was fantastic",
    "Worst movie ever terrible",
    "Good but not great average",
    "Amazing performance brilliant",
    "Boring waste of time",
    "Excellent must watch",
    "Poor acting bad",
    "Superb direction awesome"
]

print("\n" + "-"*50)
for text in test_texts:
    seq = tokenizer.texts_to_sequences([text])
    padded_seq = pad_sequences(seq, maxlen=20, padding='post', truncating='post')
    prediction = model.predict(padded_seq, verbose=0)[0][0]
    
    sentiment = "POSITIVE 👍" if prediction >= 0.5 else "NEGATIVE 👎"
    confidence = prediction if prediction >= 0.5 else 1 - prediction
    
    print(f"📝 '{text[:30]}...'")
    print(f"   🎯 {sentiment}")
    print(f"   📊 Score: {prediction:.4f} | Confidence: {confidence*100:.1f}%")
    print()

# ====================== 7. PLOT RESULTS ======================
print("\n📈 Creating training visualization...")

plt.figure(figsize=(12, 4))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
plt.title('Model Accuracy', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
plt.title('Model Loss', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
print("✅ Training plot saved: 'training_history.png'")
plt.show()

# ====================== 8. FINAL MESSAGE ======================
print("\n" + "="*50)
print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
print("="*50)
print("\n📁 Generated files:")
print("   1. sentiment_model.keras - Trained model")
print("   2. tokenizer.pickle     - Text tokenizer")
print("   3. training_history.png - Training graphs")
print("\n➡️  Now run prediction script:")
print("   python predicate.sentiment.py")
print("="*50)