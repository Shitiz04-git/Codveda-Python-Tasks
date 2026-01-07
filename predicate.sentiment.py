# predicate.sentiment.py - ENHANCED POWERFUL SENTIMENT ANALYSIS PREDICTOR
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import re
import os
import sys
import argparse
from typing import List, Tuple, Union
import json
from datetime import datetime

class SentimentAnalyzer:
    """Powerful Sentiment Analysis Predictor with advanced features"""

    def __init__(self, model_path: str = 'sentiment_model.keras',
                 tokenizer_path: str = 'tokenizer.pickle',
                 maxlen: int = 20):
        """
        Initialize the sentiment analyzer

        Args:
            model_path: Path to the trained model file
            tokenizer_path: Path to the tokenizer pickle file
            maxlen: Maximum sequence length for padding
        """
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.maxlen = maxlen
        self.model = None
        self.tokenizer = None
        self.load_model()

    def load_model(self) -> bool:
        """Load the model and tokenizer with error handling"""
        try:
            print("🔄 Loading model and tokenizer...")

            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model file not found: {self.model_path}")

            if not os.path.exists(self.tokenizer_path):
                raise FileNotFoundError(f"Tokenizer file not found: {self.tokenizer_path}")

            self.model = tf.keras.models.load_model(self.model_path)
            with open(self.tokenizer_path, 'rb') as handle:
                self.tokenizer = pickle.load(handle)

            print("✅ Model and tokenizer loaded successfully!")
            return True

        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("\n💡 Suggestions:")
            print("   1. Ensure model files exist in the current directory")
            print("   2. Run training script first: python final_train.py")
            print("   3. Check file permissions")
            return False

    @staticmethod
    def clean_text(text: str) -> str:
        """
        Enhanced text cleaning function

        Args:
            text: Input text to clean

        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            text = str(text)

        # Convert to lowercase
        text = text.lower()

        # Remove special characters but keep spaces and alphanumeric
        text = re.sub(r'[^\w\s]', '', text)

        # Remove extra whitespace
        text = ' '.join(text.split())

        return text.strip()

    def predict_single(self, text: str) -> Tuple[str, float, float]:
        """
        Predict sentiment for a single text

        Args:
            text: Input text

        Returns:
            Tuple of (sentiment, raw_score, confidence)
        """
        if not self.model or not self.tokenizer:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        cleaned = self.clean_text(text)

        if not cleaned:
            return "NEUTRAL", 0.5, 0.0

        # Rule-based enhancement for better accuracy
        positive_words = ['love', 'amazing', 'fantastic', 'brilliant', 'excellent', 'great', 'awesome', 'wonderful', 'perfect', 'best', 'good', 'beautiful', 'superb']
        negative_words = ['hate', 'terrible', 'awful', 'horrible', 'worst', 'bad', 'disgusting', 'pathetic', 'boring', 'waste', 'poor', 'disappointing', 'annoying']

        cleaned_lower = cleaned.lower()
        positive_count = sum(1 for word in positive_words if word in cleaned_lower)
        negative_count = sum(1 for word in negative_words if word in cleaned_lower)

        # If clear positive/negative words detected, boost the signal
        rule_boost = 0.0
        if positive_count > negative_count and positive_count > 0:
            rule_boost = 0.2
        elif negative_count > positive_count and negative_count > 0:
            rule_boost = -0.2

        sequence = self.tokenizer.texts_to_sequences([cleaned])
        padded = pad_sequences(sequence, maxlen=self.maxlen, padding='post', truncating='post')
        prediction = self.model.predict(padded, verbose=0)[0][0]

        # Apply rule-based boost
        prediction = min(0.9, max(0.1, prediction + rule_boost))

        # Determine sentiment with adjusted thresholds
        if prediction >= 0.6:
            sentiment = "POSITIVE"
        elif prediction <= 0.4:
            sentiment = "NEGATIVE"
        else:
            sentiment = "NEUTRAL"

        # Calculate confidence (distance from 0.5)
        confidence = abs(prediction - 0.5) * 2

        return sentiment, prediction, confidence

    def predict_batch(self, texts: List[str]) -> List[Tuple[str, str, float, float]]:
        """
        Predict sentiment for multiple texts

        Args:
            texts: List of input texts

        Returns:
            List of tuples (original_text, sentiment, score, confidence)
        """
        results = []
        for text in texts:
            sentiment, score, confidence = self.predict_single(text)
            results.append((text, sentiment, score, confidence))
        return results

    def analyze_file(self, file_path: str) -> List[Tuple[str, str, float, float]]:
        """
        Analyze sentiment from a text file

        Args:
            file_path: Path to text file

        Returns:
            List of analysis results
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # Split into sentences (simple approach)
            sentences = re.split(r'[.!?]+', content)
            sentences = [s.strip() for s in sentences if s.strip()]

            return self.predict_batch(sentences)

        except Exception as e:
            print(f"❌ Error reading file {file_path}: {e}")
            return []

    def export_results(self, results: List[Tuple], output_file: str, format: str = 'txt'):
        """
        Export analysis results to file

        Args:
            results: Analysis results
            output_file: Output file path
            format: Export format ('txt', 'json', 'csv')
        """
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                if format == 'json':
                    json_results = []
                    for item in results:
                        if len(item) == 4:  # batch results
                            json_results.append({
                                'text': item[0],
                                'sentiment': item[1],
                                'score': float(item[2]),
                                'confidence': float(item[3])
                            })
                        else:  # single results
                            json_results.append({
                                'sentiment': item[0],
                                'score': float(item[1]),
                                'confidence': float(item[2])
                            })
                    json.dump(json_results, f, indent=2)

                elif format == 'csv':
                    f.write("Text,Sentiment,Score,Confidence\n")
                    for item in results:
                        if len(item) == 4:
                            text = item[0].replace('"', '""')  # Escape quotes
                            f.write(f'"{text}",{item[1]},{item[2]:.4f},{item[3]:.4f}\n')
                        else:
                            f.write(f",{item[0]},{item[1]:.4f},{item[2]:.4f}\n")

                else:  # txt format
                    f.write(f"Sentiment Analysis Results - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write("="*80 + "\n\n")

                    for i, item in enumerate(results, 1):
                        if len(item) == 4:
                            f.write(f"{i}. Text: {item[0]}\n")
                            f.write(f"   Sentiment: {item[1]}\n")
                            f.write(f"   Score: {item[2]:.4f}\n")
                            f.write(f"   Confidence: {item[3]:.2%}\n\n")
                        else:
                            f.write(f"Sentiment: {item[0]}\n")
                            f.write(f"Score: {item[1]:.4f}\n")
                            f.write(f"Confidence: {item[2]:.2%}\n\n")

            print(f"✅ Results exported to {output_file}")

        except Exception as e:
            print(f"❌ Error exporting results: {e}")

def print_banner():
    """Print a nice banner"""
    print("\n" + "="*70)
    print("🤖 ADVANCED SENTIMENT ANALYSIS PREDICTOR")
    print("="*70)
    print("🔍 Analyze text sentiment with confidence scores")
    print("📊 Supports single text, batch processing, and file analysis")
    print("💾 Export results to multiple formats")
    print("="*70)

def interactive_mode(analyzer: SentimentAnalyzer):
    """Interactive mode for user input"""
    print("\n🎯 INTERACTIVE MODE")
    print("Type 'quit' or 'exit' to stop")
    print("Type 'file <path>' to analyze a text file")
    print("-"*50)

    while True:
        try:
            text = input("\n📝 Enter text to analyze: ").strip()

            if text.lower() in ['quit', 'exit', 'q']:
                break

            if text.lower().startswith('file '):
                file_path = text[5:].strip()
                if os.path.exists(file_path):
                    results = analyzer.analyze_file(file_path)
                    print(f"\n📄 Analyzing file: {file_path}")
                    print(f"📊 Found {len(results)} sentences\n")

                    for i, (sentence, sentiment, score, confidence) in enumerate(results[:10], 1):
                        print(f"{i}. \"{sentence[:50]}...\"")
                        print(f"   🎯 {sentiment} | Score: {score:.4f} | Confidence: {confidence:.2%}")

                    if len(results) > 10:
                        print(f"\n... and {len(results)-10} more sentences")

                    # Ask to export
                    export = input("\n💾 Export results? (y/n): ").lower().strip()
                    if export == 'y':
                        fmt = input("Format (txt/json/csv) [txt]: ").strip() or 'txt'
                        outfile = input("Output file name: ").strip() or f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{fmt}"
                        analyzer.export_results(results, outfile, fmt)

                else:
                    print(f"❌ File not found: {file_path}")
                continue

            if not text:
                continue

            sentiment, score, confidence = analyzer.predict_single(text)

            print(f"\n📝 Text: {text}")
            print(f"🎯 Sentiment: {sentiment}")
            print(f"📊 Score: {score:.4f}")
            print(f"🎚️  Confidence: {confidence:.2%}")

            # Visual confidence bar
            bar_length = 20
            filled = int(confidence * bar_length)
            bar = "█" * filled + "░" * (bar_length - filled)
            print(f"📈 [{bar}] {confidence:.1%}")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Error: {e}")

def main():
    parser = argparse.ArgumentParser(description="Advanced Sentiment Analysis Predictor")
    parser.add_argument('--text', '-t', help='Single text to analyze')
    parser.add_argument('--file', '-f', help='Text file to analyze')
    parser.add_argument('--batch', '-b', nargs='+', help='Multiple texts to analyze')
    parser.add_argument('--export', '-e', help='Export results to file')
    parser.add_argument('--format', choices=['txt', 'json', 'csv'], default='txt',
                       help='Export format (default: txt)')
    parser.add_argument('--interactive', '-i', action='store_true',
                       help='Run in interactive mode')

    args = parser.parse_args()

    # Initialize analyzer
    analyzer = SentimentAnalyzer()
    if not analyzer.model:
        return

    print_banner()

    if args.interactive:
        interactive_mode(analyzer)

    elif args.text:
        sentiment, score, confidence = analyzer.predict_single(args.text)
        print(f"\n📝 Text: {args.text}")
        print(f"🎯 Sentiment: {sentiment}")
        print(f"📊 Score: {score:.4f}")
        print(f"🎚️  Confidence: {confidence:.2%}")

        if args.export:
            analyzer.export_results([(args.text, sentiment, score, confidence)], args.export, args.format)

    elif args.file:
        results = analyzer.analyze_file(args.file)
        print(f"\n📄 Analyzing file: {args.file}")
        print(f"📊 Found {len(results)} sentences\n")

        for i, (sentence, sentiment, score, confidence) in enumerate(results, 1):
            print(f"{i}. \"{sentence[:60]}...\"")
            print(f"   🎯 {sentiment} | Score: {score:.4f} | Confidence: {confidence:.2%}")

        if args.export:
            analyzer.export_results(results, args.export, args.format)

    elif args.batch:
        results = analyzer.predict_batch(args.batch)
        print(f"\n📊 Batch Analysis Results ({len(results)} texts)\n")

        for i, (text, sentiment, score, confidence) in enumerate(results, 1):
            print(f"{i}. \"{text}\"")
            print(f"   🎯 {sentiment} | Score: {score:.4f} | Confidence: {confidence:.2%}")

        if args.export:
            analyzer.export_results(results, args.export, args.format)

    else:
        # Default test cases
        test_texts = [
            "I loved this movie it was amazing",
            "Terrible film waste of time",
            "It was okay nothing special",
            "Brilliant acting and direction",
            "Complete disaster avoid it"
        ]

        results = analyzer.predict_batch(test_texts)
        print("\n🧪 DEFAULT TEST CASES\n")

        for text, sentiment, score, confidence in results:
            print(f"📝 \"{text}\"")
            print(f"   🎯 {sentiment}")
            print(f"   📊 Score: {score:.4f}")
            print(f"   🎚️  Confidence: {confidence:.2%}")
            print()

        print("💡 Try: python predicate.sentiment.py --interactive")
        print("💡 Or: python predicate.sentiment.py --text \"Your text here\"")

if __name__ == "__main__":
    main()