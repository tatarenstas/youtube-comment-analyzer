import pandas as pd
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from tqdm import tqdm

MODEL_NAME = 's-nlp/roberta_toxicity_classifier'

def check_toxicity_roberta(text_series: pd.Series):
    tokenizer = RobertaTokenizer.from_pretrained(MODEL_NAME)
    model = RobertaForSequenceClassification.from_pretrained(MODEL_NAME)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Using device: {device}")

    toxicity_labels = []

    print(f"Checking {len(text_series)} comments for toxicity...")
    for text in text_series.tolist():
        if not isinstance(text, str) or not text.strip():
            toxicity_labels.append('nontoxic')
            continue

        inputs = tokenizer.encode(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = inputs.to(device)

        with torch.no_grad():
            output = model(inputs)

        prediction = torch.argmax(output.logits, dim=1).item()

        if prediction == 1:
            toxicity_labels.append('toxic')
        else:
            toxicity_labels.append('nontoxic')

    return toxicity_labels

input_file = "sentiment_results.csv"
output_file = "toxicity_results.csv"

df = pd.read_csv(input_file)
print(f"Loaded {len(df)} comments from {input_file}")

df.dropna(subset=['processed_text'], inplace=True)
df['toxicity'] = check_toxicity_roberta(df['processed_text'])
df.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"Result saved to {output_file}")
print("Toxicity distribution:")
print(df['toxicity'].value_counts())