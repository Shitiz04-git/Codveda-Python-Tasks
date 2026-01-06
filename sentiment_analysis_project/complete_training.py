# complete_training.py
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

print("="*60)
print("🧠 COMPLETE SENTIMENT ANALYSIS TRAINING")
print("="*60)

# ====================== 1. DATASET ======================
print("\n📊 Creating dataset...")

reviews = [
    "good excellent amazing fantastic superb awesome brilliant",
    "bad terrible horrible awful worst poor disgusting",
    "I loved this movie it was wonderful",
    "This film was terrible waste of time",
    "Great acting and direction",
    "Poor script and bad acting",
    "One of the best films I have seen",
    "One of the worst movies ever",
    "Highly recommended must watch",
    "Do not watch avoid this film",
    "Beautiful cinematography and music",
    "Boring and slow pointless",
    "Emotional and heart touching",
    "Annoying and frustrating",
    "Inspiring and motivational",
    "Depressing and sad",
    "Funny and entertaining comedy",
    "Not funny at all boring",
    "Action sequences were thrilling",
    "Fight scenes were poorly done"
]

labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]

print(f"✅ Samples: {len(reviews)}")
print(f"✅ Positive: {sum(labels)} | Negative: {len(labels)-sum(labels)}")

# ====================== 2. TOKENIZER ======================
print("\n🔤 Creating tokenizer...")

tokenizer = Tokenizer(num_words=500, oov_token="<OOV>")
tokenizer.fit_on_texts(reviews)

word_index = tokenizer.word_index
print(f"✅ Unique words: {len(word_index)}")

# Save tokenizer IMMEDIATELY
with open('tokenizer.pickle', 'wb') as f:
    pickle.dump(tokenizer, f, protocol=pickle.HIGHEST_PROTOCOL)
print("💾 tokenizer.pickle SAVED!")

# ====================== 3. PREPARE DATA ======================
sequences = tokenizer.texts_to_sequences(reviews)
padded = pad_sequences(sequences, maxlen=15, padding='post', truncating='post')

X = np.array(padded)
y = np.array(labels)

print(f"✅ Data shape: {X.shape}")

# ====================== 4. SIMPLE MODEL ======================
print("\n🤖 Building model...")

model = tf.keras.Sequential([
    tf.keras.layers.Embedding(500, 8, input_length=15),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(10, activation='relu'),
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
print("\n🚀 Training for 50 epochs...")

history = model.fit(
    X, y,
    epochs=50,
    batch_size=4,
    validation_split=0.2,
    verbose=1
)

# ====================== 6. SAVE MODEL ======================
print("\n💾 Saving model...")
model.save('sentiment_model.keras')
print("✅ sentiment_model.keras SAVED!")

# ====================== 7. TEST ======================
print("\n🎯 Testing predictions:")

test_cases = [
    "I loved this amazing film",
    "Terrible waste of time",
    "Good but not great",
    "Excellent superb fantastic",
    "Boring and bad",
    "Wonderful experience"
]

for text in test_cases:
    seq = tokenizer.texts_to_sequences([text])
    pad_seq = pad_sequences(seq, maxlen=15, padding='post', truncating='post')
    pred = model.predict(pad_seq, verbose=0)[0][0]
    
    sentiment = "POSITIVE 👍" if pred > 0.5 else "NEGATIVE 👎"
    print(f"📝 '{text[:25]}...' → {sentiment} (Score: {pred:.3f})")

# ====================== 8. VERIFY FILES ======================
print("\n📁 Checking created files:")

files = ['sentiment_model.keras', 'tokenizer.pickle']
for file in files:
    if os.path.exists(file):
        print(f"✅ {file} - EXISTS ({os.path.getsize(file)} bytes)")
    else:
        print(f"❌ {file} - MISSING")

# ====================== 9. PLOT ======================
print("\n📈 Generating plot...")

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation', linewidth=2)
plt.title('Accuracy', fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation', linewidth=2)
plt.title('Loss', fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300)
print("✅ training_history.png SAVED!")
plt.show()

print("\n" + "="*60)
print("🎉 ALL FILES CREATED SUCCESSFULLY!")
print("="*60)
print("\n➡️  Now run: python predicate.sentiment.py")