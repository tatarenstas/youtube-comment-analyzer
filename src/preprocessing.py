import pandas as pd
import spacy
import re

nlp = spacy.load("en_core_web_sm")

def preprocess_text(text: str):
    if not isinstance(text, str) or not nlp:
        return ""

    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'@\w+', '', text)

    doc = nlp(text)

    lemmas = [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and token.is_alpha
    ]

    return " ".join(lemmas)


input_file = "youtube_comments.csv"
output_file = "processed_comments.csv"

df = pd.read_csv(input_file)
print(f"Loaded {len(df)} comments from {input_file}")
df['processed_text'] = df['text'].apply(preprocess_text)
df.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"Results saved to {output_file}")