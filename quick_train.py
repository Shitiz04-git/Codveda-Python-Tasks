# quick_train.py
import tensorflow as tf
import numpy as np
import pickle
import os

print("="*50)
print("🚀 QUICK SENTIMENT ANALYSIS TRAINING")
print("="*50)

# Check if tokenizer exists
if not os.path.exists('tokenizer.pickle'):
    print("❌ tokenizer.pickle not found! Run create_tokenizer.py first")
    exit()

print("✅ Tokenizer found, loading...")
with open('tokenizer.pickle', 'rb') as f:
    tokenizer = pickle.load(f)

# Simple dataset
texts = ["good movie", "bad film", "excellent show", "terrible watch"]
labels = [1, 0, 1, 0]

# Encode
sequences = tokenizer.texts_to_sequences(texts)

# Simple model
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(500, 8, input_length=2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Convert to numpy
import tensorflow.keras.preprocessing.sequence as seq
padded = seq.pad_sequences(sequences, maxlen=2, padding='post')

# Train
print("\n🧠 Training...")
model.fit(padded, np.array(labels), epochs=10, verbose=0)

# Save
model.save('sentiment_model.keras')
print("✅ sentiment_model.keras SAVED!")

# Test
print("\n🎯 Quick test:")
test_text = "good film"
seq_test = tokenizer.texts_to_sequences([test_text])
pad_test = seq.pad_sequences(seq_test, maxlen=2, padding='post')
pred = model.predict(pad_test, verbose=0)[0][0]
print(f"'{test_text}' → {'POSITIVE' if pred > 0.5 else 'NEGATIVE'} ({pred:.3f})")

print("\n🎉 DONE! Now run: python predicate.sentiment.py")