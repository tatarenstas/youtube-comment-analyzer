import pandas as pd
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer

def find_topics(text_series: pd.Series):
    vectorizer_model = CountVectorizer(stop_words="english")

    topic_model = BERTopic(
        verbose=True,
        min_topic_size=5,
        vectorizer_model=vectorizer_model,
        language="english"
    )

    topics, _ = topic_model.fit_transform(text_series.tolist())

    print("Found topics:")
    print(topic_model.get_topic_info())

    return topics, topic_model


input_file = "toxicity_results.csv"
output_file = "full_analysis.csv"

df = pd.read_csv(input_file)
print(f"Loaded {len(df)} comments from {input_file}")

df.dropna(subset=['processed_text'], inplace=True)
topics, topic_model = find_topics(df['processed_text'])
df['topic_id'] = topics
topic_info = topic_model.get_topic_info()
topic_info['clean_name'] = topic_info['Name'].apply(lambda name: '_'.join(name.split('_')[1:]))
id_to_name_map = topic_info.set_index('Topic')['clean_name'].to_dict()
df['topic_name'] = df['topic_id'].map(id_to_name_map)
df.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"Results saved to {output_file}")
