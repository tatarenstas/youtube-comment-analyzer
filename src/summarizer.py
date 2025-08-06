import os
import openai
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

def get_statistics(df: pd.DataFrame):
    sentiment_dist = df['sentiment'].value_counts(normalize=True).mul(100).round(1).to_dict()
    toxicity_dist = df['toxicity'].value_counts(normalize=True).mul(100).round(1).to_dict()
    top_topics = df[df['topic_id'] != -1]['topic_name'].value_counts().nlargest(3).to_dict()

    stats = {
        "total_comments": len(df),
        "sentiment": sentiment_dist,
        "toxicity": toxicity_dist,
        "top_topics": top_topics
    }
    return stats


def create_prompt_for_gpt(stats: dict):
    prompt = f"""
    Based on the following statistics, provide a summary of the user comments.

    **Analysis Data:**
    - Total Comments Analyzed: {stats['total_comments']}
    - Sentiment: Positive {stats['sentiment'].get('positive', 0)}%, Negative {stats['sentiment'].get('negative', 0)}%, Neutral {stats['sentiment'].get('neutral', 0)}%
    - Toxicity: {stats['toxicity'].get('toxic', 0)}% of comments were toxic.
    - Top 3 Discussion Topics:
    """

    if stats['top_topics']:
        for i, (topic, count) in enumerate(stats['top_topics'].items()):
            prompt += f"      {i + 1}. '{topic}' (in {count} comments)\n"
    else:
        prompt += "      No significant topics were identified.\n"

    return prompt


def get_summary_from_gpt(prompt: str):
    if not openai.api_key:
        return "Error: OPENAI_API_KEY not found. Please check your .env file."

    response = openai.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are an expert analyst summarizing YouTube comment sections."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.5,
        max_tokens=200
    )
    summary = response.choices[0].message.content
    return summary


input_file = "full_analysis.csv"

df = pd.read_csv(input_file)
print(f"Loaded {len(df)} comments from {input_file}.")

statistics = get_statistics(df)
prompt = create_prompt_for_gpt(statistics)
print("Sending the following prompt to OpenAI")
print(prompt)

print("AI-Generated Summary")
summary = get_summary_from_gpt(prompt)
print(summary)