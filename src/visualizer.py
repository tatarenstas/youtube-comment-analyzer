import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os

if not os.path.exists('visualizations'):
    os.makedirs('visualizations')

sns.set_style("whitegrid")

def plot_sentiment_distribution(df: pd.DataFrame, save_path: str):
    plt.figure(figsize=(8, 8))
    sentiment_counts = df['sentiment'].value_counts()
    colors = {'Positive': '#4CAF50', 'Negative': '#F44336', 'Neutral': '#FFC107'}

    plt.pie(
        sentiment_counts,
        labels=sentiment_counts.index,
        autopct='%1.1f%%',
        startangle=140,
        colors=[colors.get(x, '#9E9E9E') for x in sentiment_counts.index]
    )
    plt.title('Sentiment Distribution', fontsize=16)
    plt.ylabel('')
    plt.savefig(save_path)
    plt.close()
    print(f"Sentiment distribution chart saved to {save_path}")


def plot_toxicity_distribution(df: pd.DataFrame, save_path: str):
    plt.figure(figsize=(8, 6))
    sns.countplot(x='toxicity', data=df, palette={'toxic': '#F44336', 'nontoxic': '#4CAF50'})
    plt.title('Toxicity Distribution', fontsize=16)
    plt.xlabel('Category', fontsize=12)
    plt.ylabel('Number of Comments', fontsize=12)
    plt.savefig(save_path)
    plt.close()
    print(f"Toxicity distribution chart saved to {save_path}")


def plot_top_topics(df: pd.DataFrame, save_path: str, top_n=5):
    top_topics = df[df['topic_id'] != -1]['topic_name'].value_counts().nlargest(top_n)

    plt.figure(figsize=(10, 7))
    sns.barplot(x=top_topics.values, y=top_topics.index, palette='viridis')
    plt.title(f'Top {top_n} Discussion Topics', fontsize=16)
    plt.xlabel('Number of Comments', fontsize=12)
    plt.ylabel('Topic Keywords', fontsize=12)
    plt.savefig(save_path)
    plt.close()
    print(f"Top topics chart saved to {save_path}")


def create_word_cloud(df: pd.DataFrame, save_path: str):
    text = " ".join(comment for comment in df['processed_text'].dropna())

    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color='white',
        collocations=False
    ).generate(text)

    plt.figure(figsize=(12, 8))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis("off")
    plt.title('Most Frequent Words', fontsize=16)
    plt.savefig(save_path)
    plt.close()
    print(f"Word cloud saved to {save_path}")


input_file = "full_analysis.csv"

df = pd.read_csv(input_file)
print(f"Loaded {len(df)} comments from {input_file}")

plot_sentiment_distribution(df, 'visualizations/sentiment_pie_chart.png')
plot_toxicity_distribution(df, 'visualizations/toxicity_bar_chart.png')
plot_top_topics(df, 'visualizations/top_topics_chart.png')
create_word_cloud(df, 'visualizations/word_cloud.png')
