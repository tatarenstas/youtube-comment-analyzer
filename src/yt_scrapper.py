import os
import pandas as pd
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("YOUTUBE_API_KEY")
VIDEO_ID = "7E50B4z9ZjU" #https://www.youtube.com/watch?v=7E50B4z9ZjU

def get_all_comments(api_key, video_id):
    all_comments = []
    print("Starting to fetch comments")
    try:
        youtube = build('youtube', 'v3', developerKey=api_key)

        request = youtube.commentThreads().list(
            part="snippet,replies",
            videoId=video_id,
            textFormat="plainText",
            maxResults=100
        )

        while request:
            response = request.execute()
            for item in response['items']:
                comment = item['snippet']['topLevelComment']
                comment_id = comment['id']
                all_comments.append({
                    'comment_id': comment_id,
                    'text': comment['snippet']['textDisplay'],
                    'author': comment['snippet']['authorDisplayName'],
                    'published_at': comment['snippet']['publishedAt'],
                    'like_count': comment['snippet']['likeCount'],
                    'parent_id': None
                })

                if item['snippet']['totalReplyCount'] > 0:
                    reply_request = youtube.comments().list(
                        part="snippet",
                        parentId=comment_id,
                        textFormat="plainText",
                        maxResults=100
                    )
                    while reply_request:
                        reply_response = reply_request.execute()
                        for reply_item in reply_response['items']:
                            all_comments.append({
                                'comment_id': reply_item['id'],
                                'text': reply_item['snippet']['textDisplay'],
                                'author': reply_item['snippet']['authorDisplayName'],
                                'published_at': reply_item['snippet']['publishedAt'],
                                'like_count': reply_item['snippet']['likeCount'],
                                'parent_id': reply_item['snippet']['parentId']
                            })

                        if 'nextPageToken' in reply_response:
                            reply_request = youtube.comments().list_next(reply_request, reply_response)
                        else:
                            break

            if 'nextPageToken' in response:
                request = youtube.commentThreads().list_next(request, response)
            else:
                break

    except HttpError as e:
        print(f"An HTTP error {e.resp.status} occurred:\n{e.content}")
        return pd.DataFrame()

    return pd.DataFrame(all_comments)


comments_df = get_all_comments(API_KEY, VIDEO_ID)

if not comments_df.empty:
    output_file = "youtube_comments.csv"
    comments_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"Successfully saved {len(comments_df)} comments to {output_file}")
else:
    print("No comments found")
