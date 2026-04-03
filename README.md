# Fine-Tuned SMS Spam Detector

A high-performance SMS spam detection system built by fine-tuning the **DistilBERT** (DistilBERT-base-uncased) model on the `sms_spam` dataset. This project achieves state-of-the-art results in classifying text messages as either **SPAM** or **HAM**.

## 🚀 Features

- **Transformer-based Architecture**: Leverages DistilBERT for efficient and accurate NLP.
- **Automated Training Pipeline**: Includes tokenization, dataset splitting, and hyperparameter optimization using the Hugging Face `Trainer` API.
- **Robust Metrics**: Evaluates performance using Accuracy and F1-score to ensure high precision in spam detection.
- **Inference Engine**: A ready-to-use prediction function for real-time spam classification.
- **Error Analysis**: Built-in logic to inspect misclassified examples and confidence scores.

## 🛠️ Tech Stack

- **Python**: Core programming language.
- **Hugging Face Transformers**: For model architecture and training.
- **Datasets**: For seamless data loading and preprocessing.
- **PyTorch**: Backend for deep learning computations.
- **Evaluate**: Standardized metric calculation.

## 📦 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/prav3106/finetuned-spam-detector.git
   cd finetuned-spam-detector
   ```

2. **Set up a virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use `.venv\Scripts\activate`
   ```

3. **Install dependencies**:
   ```bash
   pip install transformers datasets evaluate torch numpy
   ```

## 📈 Usage

### Training and Evaluation
Run the training script to fine-tune the model and evaluate its performance:
```bash
python train.py
```

### Inference
You can use the `predict` function in `train.py` to classify new messages:
```python
from train import predict

result = predict("Congratulations! You've won a free gift card. Claim now!")
print(result)
# Output: {'label': 'SPAM', 'spam_prob': '0.998', 'ham_prob': '0.002'}
```

## 📊 Model Performance

The model is trained for 3 epochs with a learning rate of `2e-5`. It utilizes weight decay for regularization and loads the best model based on the F1-score to minimize false positives.

## 📂 Project Structure

- `train.py`: The main script for data loading, training, evaluation, and inference.
- `spam-classifier/`: Directory containing the fine-tuned model weights and checkpoints.
- `.gitignore`: Ensures that environment files and large binaries are not tracked.

## 📄 License
MIT License
