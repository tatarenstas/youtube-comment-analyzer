```python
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

```

    Starting to fetch comments
    Successfully saved 522 comments to youtube_comments.csv
    


```python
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
```

    Loaded 522 comments from youtube_comments.csv
    Results saved to processed_comments.csv
    


```python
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
```

    Device set to use cuda:0
    

    Analyzing sentiment for 510 comments
    

    /usr/local/lib/python3.11/dist-packages/torch/nn/modules/module.py:1750: FutureWarning: `encoder_attention_mask` is deprecated and will be removed in version 4.55.0 for `XLMRobertaSdpaSelfAttention.forward`.
      return forward_call(*args, **kwargs)
    

    Results saved to sentiment_results.csv
    Sentiment distribution:
    sentiment
    neutral     312
    positive    103
    negative     95
    Name: count, dtype: int64
    


```python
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
```

    Loaded 510 comments from sentiment_results.csv
    

    Some weights of the model checkpoint at s-nlp/roberta_toxicity_classifier were not used when initializing RobertaForSequenceClassification: ['roberta.pooler.dense.bias', 'roberta.pooler.dense.weight']
    - This IS expected if you are initializing RobertaForSequenceClassification from the checkpoint of a model trained on another task or with another architecture (e.g. initializing a BertForSequenceClassification model from a BertForPreTraining model).
    - This IS NOT expected if you are initializing RobertaForSequenceClassification from the checkpoint of a model that you expect to be exactly identical (initializing a BertForSequenceClassification model from a BertForSequenceClassification model).
    /usr/local/lib/python3.11/dist-packages/torch/nn/modules/module.py:1750: FutureWarning: `encoder_attention_mask` is deprecated and will be removed in version 4.55.0 for `RobertaSdpaSelfAttention.forward`.
      return forward_call(*args, **kwargs)
    

    Using device: cuda
    Checking 510 comments for toxicity...
    Result saved to final_analysis.csv
    Toxicity distribution:
    toxicity
    nontoxic    493
    toxic        17
    Name: count, dtype: int64
    


```python
df[df['toxicity'] == 'toxic']
```





  <div id="df-f2bad93c-1076-4a2a-95e3-599eb345f6cc" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>comment_id</th>
      <th>text</th>
      <th>author</th>
      <th>published_at</th>
      <th>like_count</th>
      <th>parent_id</th>
      <th>processed_text</th>
      <th>sentiment</th>
      <th>toxicity</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>16</th>
      <td>UgyLzWKLfMFrZgsLYwB4AaABAg</td>
      <td>In the beginning, there was stupid. And stupid...</td>
      <td>@parsimoniousdialog</td>
      <td>2024-09-06T09:42:29Z</td>
      <td>2</td>
      <td>NaN</td>
      <td>beginning stupid stupid stupid stupid stupid</td>
      <td>negative</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>46</th>
      <td>Ugy2rwv1TYL7gd9v5y54AaABAg</td>
      <td>Wow\nI like this hikaru\nNot a dick one</td>
      <td>@andrewchebyrek9364</td>
      <td>2024-02-19T03:59:01Z</td>
      <td>1</td>
      <td>NaN</td>
      <td>wow like hikaru dick</td>
      <td>positive</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>54</th>
      <td>UgyfQSqoI911VNTwrhZ4AaABAg</td>
      <td>4:27 OMG! Is that a shit trophy he's holding? 💩 🏆</td>
      <td>@AbrahamKato</td>
      <td>2024-01-25T07:17:13Z</td>
      <td>0</td>
      <td>NaN</td>
      <td>omg shit trophy hold</td>
      <td>positive</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>62</th>
      <td>Ugwd9mrK3LqnAKNnGLx4AaABAg</td>
      <td>this guy fucks</td>
      <td>@eirik2813</td>
      <td>2024-01-08T09:38:24Z</td>
      <td>0</td>
      <td>NaN</td>
      <td>guy fuck</td>
      <td>negative</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>104</th>
      <td>UgwG44_Q0lHsRohHZpp4AaABAg</td>
      <td>Cut the stupid “music” noise in the background.</td>
      <td>@vbertrand</td>
      <td>2023-12-23T06:36:53Z</td>
      <td>0</td>
      <td>NaN</td>
      <td>cut stupid music noise background</td>
      <td>negative</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>121</th>
      <td>UgxME6-yli9UaIjgDUt4AaABAg</td>
      <td>109 IQ describes him perfectly, dumb but hardw...</td>
      <td>@JA_BRE</td>
      <td>2023-12-20T22:06:45Z</td>
      <td>1</td>
      <td>NaN</td>
      <td>iq describe perfectly dumb hardworking</td>
      <td>negative</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>178</th>
      <td>UgwavD6Ttpew7hhGXux4AaABAg.9yUro3Am2ozA2ecne4ahA8</td>
      <td>@@captainobvious8037 Do you look at a speed li...</td>
      <td>@BuckSledlacek</td>
      <td>2024-04-25T15:26:32Z</td>
      <td>2</td>
      <td>UgwavD6Ttpew7hhGXux4AaABAg</td>
      <td>look speed limit sign say mph km limit kind cl...</td>
      <td>neutral</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>183</th>
      <td>UgwavD6Ttpew7hhGXux4AaABAg.9yUro3Am2ozA2gz3_FrvaR</td>
      <td>@@BuckSledlacek I agree to that you can still ...</td>
      <td>@lifeking1259</td>
      <td>2024-04-26T13:19:34Z</td>
      <td>0</td>
      <td>UgwavD6Ttpew7hhGXux4AaABAg</td>
      <td>agree lead good life average iq make hard unde...</td>
      <td>negative</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>242</th>
      <td>UgxfG9AtOYrNWbzJve54AaABAg.9yUDZjmJq4P9y_YVr9EaSU</td>
      <td>@@blender_wiki bit silly saying blitz all time...</td>
      <td>@nazzcity99</td>
      <td>2023-12-21T09:27:06Z</td>
      <td>1</td>
      <td>UgxfG9AtOYrNWbzJve54AaABAg</td>
      <td>bit silly say blitz time time refer classical ...</td>
      <td>negative</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>282</th>
      <td>UgxYeF_LoudsgfTy6fJ4AaABAg.9yU3GTL8fTh9yUVDrMgNk7</td>
      <td>He did that test while streaming and doing som...</td>
      <td>@everoy7196</td>
      <td>2023-12-19T01:02:59Z</td>
      <td>0</td>
      <td>UgxYeF_LoudsgfTy6fJ4AaABAg</td>
      <td>test stream shit skip question etc test mean y...</td>
      <td>neutral</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>324</th>
      <td>UgxR02Wxve4Ubs19_VR4AaABAg.9yU1DJ_E5nR9yW9WpL3N5V</td>
      <td>@@incredulouschordate \nIf you look at FIDE ra...</td>
      <td>@Tauren444</td>
      <td>2023-12-19T16:31:49Z</td>
      <td>21</td>
      <td>UgxR02Wxve4Ubs19_VR4AaABAg</td>
      <td>look fide ranking classical blitz world magnu ...</td>
      <td>neutral</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>363</th>
      <td>Ugx9K3vSkKoKuzYugA54AaABAg</td>
      <td>This is fairly masturbatory garbage… is it not...</td>
      <td>@alanfox8928</td>
      <td>2023-12-18T20:26:45Z</td>
      <td>0</td>
      <td>NaN</td>
      <td>fairly masturbatory garbage people want watch ...</td>
      <td>negative</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>381</th>
      <td>UgwjWGltfK14EZ1JAu54AaABAg</td>
      <td>Damn, so this video was recorded on October 10...</td>
      <td>@MasterInHD</td>
      <td>2023-12-18T19:55:38Z</td>
      <td>1</td>
      <td>NaN</td>
      <td>damn video record october release lol</td>
      <td>neutral</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>391</th>
      <td>UgzyG6_R9hMxNHHDGvV4AaABAg.9yTvpMKZwhP9yVtdsXAtBk</td>
      <td>@@shadowgaming4198 But he isnt a top 2 or 3 rn...</td>
      <td>@swaghettiyolognese8177</td>
      <td>2023-12-19T14:04:22Z</td>
      <td>0</td>
      <td>UgzyG6_R9hMxNHHDGvV4AaABAg</td>
      <td>not rn lmfao fucking talk fabi wesley nepo din...</td>
      <td>positive</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>462</th>
      <td>Ugy_iXrH7AynDf3KW5d4AaABAg.9yTs54pqw6t9yTuB8bx-M7</td>
      <td>Hikaru knows if he continues to make Kramnik l...</td>
      <td>@ultrafly100</td>
      <td>2023-12-18T19:30:34Z</td>
      <td>4</td>
      <td>Ugy_iXrH7AynDf3KW5d4AaABAg</td>
      <td>hikaru know continue kramnik look silly start ...</td>
      <td>negative</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>479</th>
      <td>Ugz6OorpxSFVGuNINU94AaABAg</td>
      <td>Heard his electro swing playlist before, damn ...</td>
      <td>@forgexgames</td>
      <td>2023-12-18T19:09:01Z</td>
      <td>1</td>
      <td>NaN</td>
      <td>hear electro swing playlist damn chess think g...</td>
      <td>neutral</td>
      <td>toxic</td>
    </tr>
    <tr>
      <th>504</th>
      <td>Ugyc1NI36Ajagc2FiN54AaABAg.9yTr1OGnKcc9yTsDP78xN4</td>
      <td>Right because if it's done once before it's ne...</td>
      <td>@7Beanss</td>
      <td>2023-12-18T19:13:24Z</td>
      <td>0</td>
      <td>Ugyc1NI36Ajagc2FiN54AaABAg</td>
      <td>right allow nice youtube steal nice profile pi...</td>
      <td>neutral</td>
      <td>toxic</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-f2bad93c-1076-4a2a-95e3-599eb345f6cc')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-f2bad93c-1076-4a2a-95e3-599eb345f6cc button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-f2bad93c-1076-4a2a-95e3-599eb345f6cc');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    <div id="df-263df01c-78f7-4461-a7ff-c151be221399">
      <button class="colab-df-quickchart" onclick="quickchart('df-263df01c-78f7-4461-a7ff-c151be221399')"
                title="Suggest charts"
                style="display:none;">

<svg xmlns="http://www.w3.org/2000/svg" height="24px"viewBox="0 0 24 24"
     width="24px">
    <g>
        <path d="M19 3H5c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2V5c0-1.1-.9-2-2-2zM9 17H7v-7h2v7zm4 0h-2V7h2v10zm4 0h-2v-4h2v4z"/>
    </g>
</svg>
      </button>

<style>
  .colab-df-quickchart {
      --bg-color: #E8F0FE;
      --fill-color: #1967D2;
      --hover-bg-color: #E2EBFA;
      --hover-fill-color: #174EA6;
      --disabled-fill-color: #AAA;
      --disabled-bg-color: #DDD;
  }

  [theme=dark] .colab-df-quickchart {
      --bg-color: #3B4455;
      --fill-color: #D2E3FC;
      --hover-bg-color: #434B5C;
      --hover-fill-color: #FFFFFF;
      --disabled-bg-color: #3B4455;
      --disabled-fill-color: #666;
  }

  .colab-df-quickchart {
    background-color: var(--bg-color);
    border: none;
    border-radius: 50%;
    cursor: pointer;
    display: none;
    fill: var(--fill-color);
    height: 32px;
    padding: 0;
    width: 32px;
  }

  .colab-df-quickchart:hover {
    background-color: var(--hover-bg-color);
    box-shadow: 0 1px 2px rgba(60, 64, 67, 0.3), 0 1px 3px 1px rgba(60, 64, 67, 0.15);
    fill: var(--button-hover-fill-color);
  }

  .colab-df-quickchart-complete:disabled,
  .colab-df-quickchart-complete:disabled:hover {
    background-color: var(--disabled-bg-color);
    fill: var(--disabled-fill-color);
    box-shadow: none;
  }

  .colab-df-spinner {
    border: 2px solid var(--fill-color);
    border-color: transparent;
    border-bottom-color: var(--fill-color);
    animation:
      spin 1s steps(1) infinite;
  }

  @keyframes spin {
    0% {
      border-color: transparent;
      border-bottom-color: var(--fill-color);
      border-left-color: var(--fill-color);
    }
    20% {
      border-color: transparent;
      border-left-color: var(--fill-color);
      border-top-color: var(--fill-color);
    }
    30% {
      border-color: transparent;
      border-left-color: var(--fill-color);
      border-top-color: var(--fill-color);
      border-right-color: var(--fill-color);
    }
    40% {
      border-color: transparent;
      border-right-color: var(--fill-color);
      border-top-color: var(--fill-color);
    }
    60% {
      border-color: transparent;
      border-right-color: var(--fill-color);
    }
    80% {
      border-color: transparent;
      border-right-color: var(--fill-color);
      border-bottom-color: var(--fill-color);
    }
    90% {
      border-color: transparent;
      border-bottom-color: var(--fill-color);
    }
  }
</style>

      <script>
        async function quickchart(key) {
          const quickchartButtonEl =
            document.querySelector('#' + key + ' button');
          quickchartButtonEl.disabled = true;  // To prevent multiple clicks.
          quickchartButtonEl.classList.add('colab-df-spinner');
          try {
            const charts = await google.colab.kernel.invokeFunction(
                'suggestCharts', [key], {});
          } catch (error) {
            console.error('Error during call to suggestCharts:', error);
          }
          quickchartButtonEl.classList.remove('colab-df-spinner');
          quickchartButtonEl.classList.add('colab-df-quickchart-complete');
        }
        (() => {
          let quickchartButtonEl =
            document.querySelector('#df-263df01c-78f7-4461-a7ff-c151be221399 button');
          quickchartButtonEl.style.display =
            google.colab.kernel.accessAllowed ? 'block' : 'none';
        })();
      </script>
    </div>

    </div>
  </div>





```python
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

```

    2025-08-06 01:11:07,695 - BERTopic - Embedding - Transforming documents to embeddings.
    

    Loaded 510 comments from toxicity_results.csv
    


    Batches:   0%|          | 0/16 [00:00<?, ?it/s]


    2025-08-06 01:11:10,681 - BERTopic - Embedding - Completed ✓
    2025-08-06 01:11:10,686 - BERTopic - Dimensionality - Fitting the dimensionality reduction algorithm
    2025-08-06 01:11:11,737 - BERTopic - Dimensionality - Completed ✓
    2025-08-06 01:11:11,738 - BERTopic - Cluster - Start clustering the reduced embeddings
    2025-08-06 01:11:11,759 - BERTopic - Cluster - Completed ✓
    2025-08-06 01:11:11,762 - BERTopic - Representation - Fine-tuning topics using representation models.
    2025-08-06 01:11:11,791 - BERTopic - Representation - Completed ✓
    

    Found topics:
        Topic  Count                                      Name  \
    0      -1     95                  -1_hikaru_make_yeah_work   
    1       0     76              0_chess_player_time_champion   
    2       1     54             1_iq_intelligence_people_test   
    3       2     39                 2_hikaru_cool_thank_actor   
    4       3     35            3_nakamura_hikaru_shinsuke_wwe   
    5       4     24               4_say_xenophobic_second_ego   
    6       5     23             5_course_dose_definitely_near   
    7       6     23                  6_video_steal_nice_start   
    8       7     18  7_magnus_scandinavian_relate_interesting   
    9       8     18           8_reply_answer_premove_question   
    10      9     14                   9_obviously_lol_ed_lmao   
    11     10     12                10_bro_think_hikaru_humble   
    12     11     11                  11_kramnik_peak_tbh_beat   
    13     12     10               12_head_look_wire_different   
    14     13      9                13_lift_play_hikaru_knight   
    15     14      9            14_shin_shinsuke_soo_pronounce   
    16     15      8      15_fabiano_caruana_viswanathan_anand   
    17     16      7                 16_fabi_height_tall_photo   
    18     17      7            17_law_school_political_lawyer   
    19     18      7        18_interesting_surprising_whoa_wow   
    20     19      6                 19_goat_heel_horsey_coach   
    21     20      5               20_brother_fight_spamme_wtf   
    
                                           Representation  \
    0   [hikaru, make, yeah, work, brother, look, tour...   
    1   [chess, player, time, champion, play, classica...   
    2   [iq, intelligence, people, test, average, use,...   
    3   [hikaru, cool, thank, actor, okay, love, lot, ...   
    4   [nakamura, hikaru, shinsuke, wwe, wrestler, ha...   
    5   [say, xenophobic, second, ego, hate, mean, sto...   
    6   [course, dose, definitely, near, hollycow, bud...   
    7   [video, steal, nice, start, music, youtube, pi...   
    8   [magnus, scandinavian, relate, interesting, ma...   
    9   [reply, answer, premove, question, barely, goo...   
    10  [obviously, lol, ed, lmao, lolz, woah, way, sm...   
    11  [bro, think, hikaru, humble, ego, love, hater,...   
    12  [kramnik, peak, tbh, beat, ask, wrong, start, ...   
    13  [head, look, wire, different, logo, style, typ...   
    14  [lift, play, hikaru, knight, fav, crucial, int...   
    15  [shin, shinsuke, soo, pronounce, hear, speak, ...   
    16  [fabiano, caruana, viswanathan, anand, carlsen...   
    17  [fabi, height, tall, photo, source, meet, tour...   
    18  [law, school, political, lawyer, science, hand...   
    19   [interesting, surprising, whoa, wow, , , , , , ]   
    20  [goat, heel, horsey, coach, piece, maybe, , , , ]   
    21  [brother, fight, spamme, wtf, retired, sis, ph...   
    
                                      Representative_Docs  
    0   [pretty sure hikaru work lot hard look time sp...  
    1   [mind think kramnik well anand terrible win re...  
    2   [look speed limit sign say mph km limit kind c...  
    3                     [hikaru hikaru, hikaru, hikaru]  
    4   [hikaru nakamura actually hikaru nakamura, hik...  
    5   [say, right say basically correct hate, hilary...  
    6                            [course, course, course]  
    7   [hikaru start video welcome todayyyyyz video a...  
    8                          [magnus, magnus, magnus m]  
    9   [premove answer slow, premove answer, reply re...  
    10                  [obviously, obviously, obviously]  
    11  [bro think hikaru, bro think hikaru, bro think...  
    12  [kramnik peak marginally high kramnik time hik...  
    13  [normal like castle head, man wire look differ...  
    14  [wear lift way, ok important question dose hik...  
    15  [hikaru say shin sukey instead shins kay cring...  
    16  [fabiano caruana hikaru nakamura viswanathan a...  
    17  [source say fabi source say fabi cm recall see...  
    18  [not study law lawyer think political science ...  
    19            [interesting, interesting, interesting]  
    20                             [goat, goat, s s goat]  
    21  [mean scandinavian brother keep fight, thank a...  
    Results saved to full_analysis.csv
    


```python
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
```

    Successfully loaded 510 comments from full_analysis.csv.
    
    --- Sending the following prompt to the AI ---
    
        Generate a brief, neutral summary of the user comments on a YouTube video based on the following statistics.
        The summary should be structured and easy to read.
    
        **Analysis Data:**
        - Total Comments Analyzed: 510
    
        - **Sentiment Analysis:**
          - Positive: 20.2%
          - Negative: 18.6%
          - Neutral: 61.2%
    
        - **Toxicity Analysis:**
          - Toxic Comments: 3.3%
          - Non-Toxic Comments: 96.7%
    
        - **Top 3 Discussion Topics:**
              1. Topic Keywords: 'chess_player_time_champion' (mentioned in 76 comments)
          2. Topic Keywords: 'iq_intelligence_people_test' (mentioned in 54 comments)
          3. Topic Keywords: 'hikaru_cool_thank_actor' (mentioned in 39 comments)
    
    **Summary:**
    
    
    --- AI-Generated Summary ---
    Here is a brief, neutral summary of the user comments:
    
    **Summary of YouTube Comments:**
    
    *   **Total Comments Analyzed:** 510 comments were analyzed.
    *   **Sentiment Distribution:**
        *   **Neutral:** 61.2%
        *   **Positive:** 20.2%
        *   **Negative:** 18.6%
    *   **Toxicity Levels:**
        *   **Non-Toxic:** 96.7%
        *   **Toxic:** 3.3%
    *   **Top 3 Discussion Topics:**
        1.  'chess_player_time_champion' (mentioned in 76 comments)
        2.  'iq_intelligence_people_test' (mentioned in 54 comments)
        3.  'hikaru_cool_thank_actor' (mentioned in 39 comments)
    


```python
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

```

    Loaded 510 comments from full_analysis.csv
    Sentiment distribution chart saved to visualizations/sentiment_pie_chart.png
    Toxicity distribution chart saved to visualizations/toxicity_bar_chart.png
    Top topics chart saved to visualizations/top_topics_chart.png
    Word cloud saved to visualizations/word_cloud.png
    


```python
from IPython.display import Image, display

image_paths = [
    'visualizations/sentiment_pie_chart.png',
    'visualizations/toxicity_bar_chart.png',
    'visualizations/top_topics_chart.png',
    'visualizations/word_cloud.png'
]

for path in image_paths:
    print(f"--- Displaying {path} ---")
    display(Image(filename=path))
```

    --- Displaying visualizations/sentiment_pie_chart.png ---
    


    
![png](notebook_files/notebook_8_1.png)
    


    --- Displaying visualizations/toxicity_bar_chart.png ---
    


    
![png](notebook_files/notebook_8_3.png)
    


    --- Displaying visualizations/top_topics_chart.png ---
    


    
![png](notebook_files/notebook_8_5.png)
    


    --- Displaying visualizations/word_cloud.png ---
    


    
![png](notebook_files/notebook_8_7.png)
    

