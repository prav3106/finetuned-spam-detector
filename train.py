from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
import evaluate
import numpy as np
import torch
from torch.nn.functional import softmax
import collections

# ─── 1. Load dataset ───────────────────────────────────────────────────────────

dataset = load_dataset("sms_spam")

print("Dataset:", dataset)
print("\nSample:", dataset["train"][0])

labels = [ex["label"] for ex in dataset["train"]]
print("\nClass distribution:", collections.Counter(labels))
# 0 = ham, 1 = spam

# ─── 2. Tokenize ───────────────────────────────────────────────────────────────

MODEL_NAME = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(
        batch["sms"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

tokenized = dataset.map(tokenize, batched=True)
tokenized = tokenized.rename_column("label", "labels")
tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# ─── 3. Load model ─────────────────────────────────────────────────────────────

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

total     = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTotal params:     {total:,}")
print(f"Trainable params: {trainable:,}")

# ─── 4. Metrics ────────────────────────────────────────────────────────────────

accuracy_metric = evaluate.load("accuracy")
f1_metric       = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_metric.compute(
            predictions=predictions, references=labels
        )["accuracy"],
        "f1": f1_metric.compute(
            predictions=predictions, references=labels, average="binary"
        )["f1"]
    }

# ─── 5. Train ──────────────────────────────────────────────────────────────────

split    = tokenized["train"].train_test_split(test_size=0.2, seed=42)
train_ds = split["train"]
eval_ds  = split["test"]

args = TrainingArguments(
    output_dir="spam-classifier",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_steps=50,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    compute_metrics=compute_metrics,
)

trainer.train()

# ─── 6. Evaluate ───────────────────────────────────────────────────────────────

results = trainer.evaluate()
print("\nEval results:", results)

# Detect device
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model.to(device)
model.eval()

# ─── 7. Inspect errors ─────────────────────────────────────────────────────────

wrong = []

for ex in eval_ds.select(range(200)):
    inputs = {
        "input_ids":      ex["input_ids"].unsqueeze(0).to(device),
        "attention_mask": ex["attention_mask"].unsqueeze(0).to(device)
    }
    with torch.no_grad():
        logits = model(**inputs).logits
    pred = logits.argmax(-1).item()
    conf = softmax(logits, dim=-1).max().item()

    if pred != ex["labels"].item():
        wrong.append({
            "text":       tokenizer.decode(ex["input_ids"], skip_special_tokens=True),
            "true":       "spam" if ex["labels"] == 1 else "ham",
            "pred":       "spam" if pred == 1 else "ham",
            "confidence": f"{conf:.2f}"
        })

print(f"\nErrors: {len(wrong)} / 200")
for w in wrong[:5]:
    print(w)

# ─── 8. Predict ────────────────────────────────────────────────────────────────

def predict(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding="max_length"
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = softmax(logits, dim=-1)[0]
    label = "SPAM" if logits.argmax(-1).item() == 1 else "HAM"
    return {
        "label":     label,
        "spam_prob": f"{probs[1]:.3f}",
        "ham_prob":  f"{probs[0]:.3f}"
    }

print("\n--- Predictions ---")
print(predict("Congratulations! You've won a free iPhone. Click now to claim!"))
print(predict("Hey, are we still on for dinner tonight?"))
print(predict("URGENT: Your account has been compromised. Verify immediately."))