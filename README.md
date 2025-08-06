# YouTube Comment Analyzer

The YouTube Comment Analyzer is a powerful tool designed to extract, analyze, and summarize comments from any YouTube video. It leverages advanced natural language processing (NLP) techniques to provide deep insights into audience sentiment, identify key discussion topics, detect toxic language, and generate concise, AI-powered summaries of the comment section. Understand what your audience thinks and talks about with ease!

## 🚀 Key Features

*   **Comment Scraping**: Efficiently scrape comments, replies, and associated metadata from any public YouTube video using its ID.
*   **Sentiment Analysis**: Determine the overall sentiment (positive, negative, neutral) of comments to gauge audience reception.
*   **Topic Modeling**: Identify main themes and recurring discussion topics within the comment section.
*   **Toxicity Detection**: Flag and quantify potentially toxic, offensive, or inappropriate comments.
*   **AI Summarization**: Generate concise, intelligent summaries of the entire comment section, highlighting key takeaways.
*   **Data Visualization**: Create insightful charts and graphs (e.g., sentiment distribution, topic word clouds) to visualize analysis results.
*   **Data Export**: Export processed comments and analysis results into structured formats (e.g., CSV) for further exploration.

## 🔧 Tech Stack

| Category            | Technology / Library          | Purpose                                               |
| :------------------ | :---------------------------- | :---------------------------------------------------- |
| **Language**        | Python                        | Core programming language for the entire project      |
| **API Interaction** | Google API Python Client      | Interfacing with YouTube Data API v3 for comment data |
| **Data Handling**   | Pandas                        | Efficient data manipulation and analysis              |
| **NLP (Models)**    | Transformers (Hugging Face)   | Pre-trained models for sentiment, summarization, toxicity |
| **NLP (Tools)**     | NLTK, spaCy                   | Text preprocessing, tokenization, and linguistic analysis |
| **Visualization**   | Matplotlib, Seaborn           | Creating static, interactive, and animated visualizations |
| **Environment Mgmt**| `venv` (Python's built-in)    | Isolating project dependencies and ensuring reproducibility |
| **Configuration**   | `python-dotenv`               | Loading environment variables from `.env` files       |

## 📂 Repository Structure

```
youtube-comment-analyzer/
├── .env
├── .gitignore
├── notebook.ipynb
├── README.md
├── requirements.txt
│
├── data/
│   ├── full_analysis.csv
│   ├── processed_comments.csv
│   ├── sentiment_results.csv
│   └── ... (other intermediate data files)
│
├── src/
│   ├── main.py
│   ├── preprocessing.py
│   ├── sentiment_model.py
│   ├── summarizer.py
│   ├── topic_modeling.py
│   ├── toxicity_checker.py
│   ├── visualizer.py
│   └── yt_scraper.py
│
└── visualizations/
    ├── sentiment_pie_chart.png
    └── ... (other generated charts)
```

## ⚙️ Setup

Follow these steps to get your YouTube Comment Analyzer up and running:

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/youtube-comment-analyzer.git
    cd youtube-comment-analyzer
    ```

2.  **Create and activate a virtual environment:**
    It's highly recommended to use a virtual environment to manage project dependencies.
    ```bash
    python -m venv venv
    # On Windows
    .\venv\Scripts\activate
    # On macOS/Linux
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    All required Python packages are listed in `requirements.txt`.
    ```bash
    pip install -r requirements.txt
    ```

4.  **Google API Key Configuration:**
    *   Obtain a **YouTube Data API v3 key** from the [Google Cloud Console](https://console.cloud.google.com/apis/credentials). Ensure the YouTube Data API v3 is enabled for your project.
    *   Create a file named `.env` in the root directory of the project (`youtube-comment-analyzer/`).
    *   Add your API key to the `.env` file in the following format:
        ```
        YOUTUBE_API_KEY="YOUR_API_KEY_HERE"
        ```
        **Important:** Replace `"YOUR_API_KEY_HERE"` with your actual API key.

## ▶️ Usage

Once the setup is complete, you can run the analyzer by executing the `main.py` script and providing the YouTube video ID as an argument.

```bash
python src/main.py --video_id YOUR_YOUTUBE_VIDEO_ID
```

Replace `YOUR_YOUTUBE_VIDEO_ID` with the actual ID of the video you wish to analyze (e.g., `dQw4w9WgXcQ` for Rick Astley's "Never Gonna Give You Up").

The script will scrape comments, perform analysis, generate visualizations, and save results in the `data/` and `visualizations/` directories.

## 📊 Example Results

Here's an example of an AI-generated summary for a video's comment section:

> "The AI summary indicates that the comments largely revolve around the video's unexpected plot twist and the high quality of the special effects. A significant portion of viewers expressed surprise and appreciation for the ending, with some speculating on potential sequels. There's also a recurring theme of nostalgia for the creator's earlier work. Sentiment analysis shows overwhelmingly positive reactions, though a small percentage of comments contained humorous, lighthearted negativity or constructive criticism regarding minor pacing issues. Toxic comments were minimal, mainly consisting of playful banter among long-time fans."