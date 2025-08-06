import os
import argparse
import pandas as pd
from dotenv import load_dotenv

from yt_scraper import get_all_comments
from preprocessing import preprocess_text
from sentiment_model import analyze_sentiment
from toxicity_checker import check_toxicity_roberta
from topic_modeling import find_topics
from summarizer import get_statistics, create_prompt_for_gpt, get_summary_from_gpt

def run_full_pipeline(video_id: str):
    load_dotenv()
    youtube_api_key = os.getenv("YOUTUBE_API_KEY")
    openai_api_key = os.getenv("OPENAI_API_KEY")

    if not youtube_api_key or not openai_api_key:
        print("Error: Missing API keys.")
        return

    print("Fetching comments...")
    comments_df = get_all_comments(youtube_api_key, video_id)
    if comments_df.empty:
        print("No comments found.")
        return
    print(f"{len(comments_df)} comments fetched.")

    comments_df.dropna(subset=['text'], inplace=True)
    comments_df['processed_text'] = comments_df['text'].apply(preprocess_text)
    comments_df.dropna(subset=['processed_text'], inplace=True)
    comments_df = comments_df[comments_df['processed_text'] != '']

    print("Analyzing sentiment...")
    comments_df['sentiment'] = analyze_sentiment(comments_df['processed_text'])

    print("Checking toxicity...")
    comments_df['toxicity'] = check_toxicity_roberta(comments_df['processed_text'])

    print("Extracting topics...")
    topics, topic_model = find_topics(comments_df['processed_text'])
    comments_df['topic_id'] = topics
    topic_info = topic_model.get_topic_info()
    topic_info['clean_name'] = topic_info['Name'].apply(lambda name: '_'.join(name.split('_')[1:]))
    id_to_name_map = topic_info.set_index('Topic')['clean_name'].to_dict()
    comments_df['topic_name'] = comments_df['topic_id'].map(id_to_name_map)

    output_filename = f"data/full_analysis_{video_id}.csv"
    os.makedirs('data', exist_ok=True)
    comments_df.to_csv(output_filename, index=False, encoding='utf-8-sig')
    print(f"Saved to: {output_filename}")

    print("Generating summary...")
    statistics = get_statistics(comments_df)
    prompt = create_prompt_for_gpt(statistics)
    summary = get_summary_from_gpt(prompt)

    print("\n=== Summary ===")
    print(summary)
    print("===============")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full YouTube comment analysis.")
    parser.add_argument("video_id", type=str, help="YouTube video ID.")
    args = parser.parse_args()
    run_full_pipeline(args.video_id)
