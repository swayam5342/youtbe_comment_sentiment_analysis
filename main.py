import re
import pandas as pd
import matplotlib.pyplot as plt
from googleapiclient.discovery import build
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from dotenv import load_dotenv
import os
load_dotenv()

API_KEY = os.getenv("API")
if not API_KEY:
    raise ValueError("Api key not found in environment variables")

VIDEO_ID = "dQw4w9WgXcQ" #Example video id for testing replace or use input for feature data

def get_comments(youtube, video_id, max_results=100):
    comments = []
    try:
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=max_results,
            textFormat="plainText"
        )
        response = request.execute()
        for item in response["items"]:
            comment = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
            comments.append(comment)
    except Exception as e:
        print("Error (maybe comments disabled):", e)
    return comments


def clean_text(text):
    text = re.sub(r"http\S+", "", text)          
    text = re.sub(r"[^A-Za-z0-9\s!?.,]", "", text)
    text = text.lower()
    return text

analyzer = SentimentIntensityAnalyzer()

def get_sentiment(comment):
    score = analyzer.polarity_scores(comment)["compound"]
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"


youtube = build("youtube", "v3", developerKey=API_KEY)
print("Fetching comments...")
raw_comments = get_comments(youtube, VIDEO_ID)

if not raw_comments:
    print("No comments found. Check video ID or API key.")
else:
    df = pd.DataFrame(raw_comments, columns=["raw_comment"])
    df["cleaned_comment"] = df["raw_comment"].apply(clean_text)
    df["sentiment"] = df["cleaned_comment"].apply(get_sentiment)
    
    # === VISUALIZATION ===
    sentiment_counts = df["sentiment"].value_counts()
    
    # Pie Chart
    plt.figure(figsize=(6,6))
    plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct="%1.1f%%", startangle=90, colors=["green","gray","red"])
    plt.title(f"Sentiment Distribution for Video ID: {VIDEO_ID}")
    plt.show()
    
    # Bar Graph
    plt.figure(figsize=(6,4))
    sentiment_counts.plot(kind="bar", color=["green","gray","red"])
    plt.title("Comment Sentiment Counts")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Comments")
    plt.xticks(rotation=0)
    plt.show()
    
    # Sample output
    print("\n--- Sample Comments with Sentiment ---")
    print(df[["raw_comment", "sentiment"]].head(10))