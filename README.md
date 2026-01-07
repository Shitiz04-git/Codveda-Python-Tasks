# 🤖 Advanced Sentiment Analysis System

A powerful, feature-rich sentiment analysis system built with TensorFlow and Keras. This project provides comprehensive text sentiment analysis with multiple input methods, confidence scoring, and export capabilities.

## ✨ Features

- **🎯 Advanced Sentiment Classification**: Classifies text as POSITIVE, NEGATIVE, or NEUTRAL with confidence scores
- **📊 Multiple Input Methods**: Single text, batch processing, file analysis, and interactive mode
- **💾 Export Capabilities**: Save results in TXT, JSON, or CSV formats
- **🎚️ Confidence Scoring**: Provides confidence percentages for each prediction
- **🔧 Robust Error Handling**: Comprehensive error checking and user-friendly messages
- **📈 Visual Feedback**: Progress bars and formatted output
- **🖥️ Interactive Mode**: Real-time sentiment analysis with user input
- **📁 File Processing**: Analyze entire text files sentence by sentence

## 📋 Requirements

- Python 3.7 - 3.12
- TensorFlow 2.x
- NumPy
- Matplotlib (for training visualization)

## 🚀 Installation

1. **Clone or download the project**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🏃‍♂️ Usage

### Training the Model
First, train the sentiment analysis model:
```bash
python final_train.py
```
This creates `sentiment_model.keras` and `tokenizer.pickle`.

### Basic Prediction
Run default test cases:
```bash
python predicate.sentiment.py
```

### Single Text Analysis
```bash
python predicate.sentiment.py --text "This movie is amazing!"
```

### Batch Analysis
```bash
python predicate.sentiment.py --batch "Great film!" "Terrible movie" "Okay I guess"
```

### File Analysis
```bash
python predicate.sentiment.py --file reviews.txt
```

### Interactive Mode
```bash
python predicate.sentiment.py --interactive
```
In interactive mode, you can:
- Type text for instant analysis
- Use `file <path>` to analyze text files
- Type `quit` to exit

### Export Results
```bash
# Export to JSON
python predicate.sentiment.py --text "Sample text" --export results.json --format json

# Export file analysis to CSV
python predicate.sentiment.py --file input.txt --export analysis.csv --format csv
```

## 📖 Command Line Options

| Option | Short | Description |
|--------|-------|-------------|
| `--text` | `-t` | Analyze single text |
| `--file` | `-f` | Analyze text file |
| `--batch` | `-b` | Analyze multiple texts |
| `--export` | `-e` | Export results to file |
| `--format` | | Export format: txt, json, csv |
| `--interactive` | `-i` | Run in interactive mode |

## 🧠 Model Architecture

- **Embedding Layer**: Word vector representations
- **Global Average Pooling**: Sequence aggregation
- **Dense Layers**: Feature extraction with dropout
- **Sigmoid Output**: Binary classification with confidence

## 📊 Output Format

Each prediction includes:
- **Sentiment**: POSITIVE/NEGATIVE/NEUTRAL
- **Score**: Raw prediction value (0.0-1.0)
- **Confidence**: Certainty percentage

Example:
```
📝 Text: This movie is fantastic!
🎯 Sentiment: POSITIVE
📊 Score: 0.8923
🎚️  Confidence: 78.46%
📈 [████████████████████░░░░] 78.5%
```

## 🔧 Troubleshooting

### Model Loading Issues
- Ensure `sentiment_model.keras` and `tokenizer.pickle` exist
- Run training script first: `python final_train.py`

### File Encoding Problems
- Text files should be UTF-8 encoded
- Use: `python -c "with open('file.txt', 'w', encoding='utf-8') as f: f.write('text')"`

### Performance Issues
- Model trained on limited data (40 samples)
- For better accuracy, use larger datasets or pre-trained models

## 📈 Improving Model Performance

To enhance accuracy:
1. **More Training Data**: Add diverse positive/negative examples
2. **Pre-trained Embeddings**: Use GloVe or Word2Vec embeddings
3. **Advanced Architectures**: Try BERT or transformer models
4. **Hyperparameter Tuning**: Experiment with learning rates, layers

## 🤝 Contributing

Feel free to enhance this project by:
- Adding more training data
- Implementing pre-trained models
- Adding support for multiple languages
- Improving the user interface

## 📄 License

This project is open-source and available under the MIT License.