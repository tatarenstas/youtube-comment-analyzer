import pandas as pd
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

def analyze_sentiment(text_series: pd.Series):
    sentiment_pipeline = pipeline("sentiment-analysis", model=MODEL_NAME, tokenizer=MODEL_NAME)
    print(f"Analyzing sentiment for {len(text_series)} comments")
    results = sentiment_pipeline(text_series.tolist(), truncation=True, max_length=512)
    sentiments = [result['label'] for result in results]

    return sentiments

input_file = "processed_comments.csv"
output_file = "sentiment_results.csv"

df = pd.read_csv(input_file)
df.dropna(subset=['processed_text'], inplace=True)
df['sentiment'] = analyze_sentiment(df['processed_text'])
df.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"Results saved to {output_file}")

print("Sentiment distribution:")
print(df['sentiment'].value_counts())