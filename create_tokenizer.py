# create_tokenizer.py
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer

print("="*50)
print("🔤 CREATING SENTIMENT TOKENIZER")
print("="*50)

# Dataset (same as complete_training.py)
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

print(f"📊 Training on {len(reviews)} sample reviews...")

# Create and fit tokenizer
tokenizer = Tokenizer(num_words=500, oov_token="<OOV>")
tokenizer.fit_on_texts(reviews)

word_index = tokenizer.word_index
print(f"✅ Unique words: {len(word_index)}")

# Save tokenizer
with open('tokenizer.pickle', 'wb') as f:
    pickle.dump(tokenizer, f, protocol=pickle.HIGHEST_PROTOCOL)

print("💾 tokenizer.pickle SAVED!")
print("\n➡️ Now you can run: python quick_train.py")