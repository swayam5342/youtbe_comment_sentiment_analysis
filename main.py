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
    raise ValueError("API key not found in environment variables")

def extract_video_id(url):
    patterns = [
        r'(?:youtube\.com\/watch\?v=)([\w-]+)',
        r'(?:youtu\.be\/)([\w-]+)',
        r'(?:youtube\.com\/embed\/)([\w-]+)',
        r'(?:youtube\.com\/v\/)([\w-]+)'
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return url

def get_video_details(youtube, video_id):
    try:
        request = youtube.videos().list(
            part="snippet",
            id=video_id
        )
        response = request.execute()
        
        if response["items"]:
            snippet = response["items"][0]["snippet"]
            video_title = snippet["title"]
            channel_name = snippet["channelTitle"]
            return video_title, channel_name
        else:
            return "Unknown Video", "Unknown Channel"
    except Exception as e:
        return "Unknown Video", "Unknown Channel"

def get_comments(youtube, video_id, max_results=1000):
    comments = []
    next_page_token = None
    
    try:
        while len(comments) < max_results:
            request = youtube.commentThreads().list(
                part="snippet",
                videoId=video_id,
                maxResults=min(100, max_results - len(comments)),
                pageToken=next_page_token,
                textFormat="plainText"
            )
            response = request.execute()
            
            for item in response["items"]:
                comment = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
                comments.append(comment)
            
            next_page_token = response.get("nextPageToken")
            if not next_page_token:
                break
                
            print(f"Fetched {len(comments)} comments...")
            
    except Exception as e:
        print("Error:", e)
    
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

def truncate_text(text, max_length=50):
    if len(text) > max_length:
        return text[:max_length-3] + "..."
    return text

def plot_sentiment_graphs(sentiment_counts, video_title, channel_name, total_comments):
    fig = plt.figure(figsize=(14, 8))
    
    truncated_title = truncate_text(video_title, 50)
    truncated_channel = truncate_text(channel_name, 50)
    
    fig.suptitle(
        f'YouTube Comments Sentiment Analysis\n'
        f'{truncated_title}\n'
        f'Channel: {truncated_channel} | Total Comments: {total_comments}',
        fontsize=12,
        fontweight='bold',
        ha='center'
    )
    
    ax1 = plt.subplot(1, 2, 1)
    ax2 = plt.subplot(1, 2, 2)
    
    colors = {"Positive": "#2ecc71", "Neutral": "#95a5a6", "Negative": "#e74c3c"}
    plot_colors = [colors[s] for s in sentiment_counts.index]
    
    wedges, texts, autotexts = ax1.pie(
        sentiment_counts, 
        labels=sentiment_counts.index, 
        autopct="%1.1f%%", 
        startangle=90, 
        colors=plot_colors, 
        explode=(0.05, 0, 0),
        textprops={'fontsize': 11}
    )
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    ax1.set_title("Sentiment Distribution", fontsize=12, fontweight='bold', pad=15)
    
    bars = ax2.bar(sentiment_counts.index, sentiment_counts.values, color=plot_colors, width=0.6)
    ax2.set_title("Comment Sentiment Counts", fontsize=12, fontweight='bold', pad=15)
    ax2.set_xlabel("Sentiment", fontsize=11)
    ax2.set_ylabel("Number of Comments", fontsize=11)
    ax2.tick_params(axis='both', labelsize=10)
    
    for bar in bars:
        height = bar.get_height()
        ax2.annotate(f'{int(height)}', 
                    xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 5), 
                    textcoords="offset points", 
                    ha='center', 
                    va='bottom',
                    fontsize=11,
                    fontweight='bold')
    
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.82)
    plt.show()

print("\n" + "="*60)
print("YouTube Comments Sentiment Analyzer")
print("="*60)

youtube_url = input("\nEnter YouTube video URL or Video ID: ").strip()
VIDEO_ID = extract_video_id(youtube_url)
print(f"\nExtracted Video ID: {VIDEO_ID}")

youtube = build("youtube", "v3", developerKey=API_KEY)

print("\nFetching video information...")
video_title, channel_name = get_video_details(youtube, VIDEO_ID)
print(f"Video Title: {truncate_text(video_title, 50)}")
print(f"Channel: {truncate_text(channel_name, 50)}")

print(f"\nFetching up to 1000 comments...")
raw_comments = get_comments(youtube, VIDEO_ID, max_results=1000)

if not raw_comments:
    print("\nNo comments found.")
else:
    print(f"\nSuccessfully fetched {len(raw_comments)} comments")
    
    df = pd.DataFrame(raw_comments, columns=["raw_comment"])
    df["cleaned_comment"] = df["raw_comment"].apply(clean_text)
    df["sentiment"] = df["cleaned_comment"].apply(get_sentiment)
    
    sentiment_counts = df["sentiment"].value_counts()
    total = len(df)
    
    print("\n" + "="*60)
    print("SENTIMENT ANALYSIS RESULTS")
    print("="*60)
    print(f"{truncate_text(video_title, 60)}")
    print(f"{truncate_text(channel_name, 60)}")
    print("-"*40)
    for sentiment, count in sentiment_counts.items():
        percentage = (count/total)*100
        print(f"{sentiment}: {count} comments ({percentage:.1f}%)")
    print(f"\nTotal Comments Analyzed: {total}")
    
    print("\n" + "="*60)
    print("SAMPLE COMMENTS WITH SENTIMENT")
    print("="*60)
    for i, row in df.head(15).iterrows():
        comment_preview = row["raw_comment"][:55] + "..." if len(row["raw_comment"]) > 55 else row["raw_comment"]
        print(f"[{row['sentiment'][:3]:3}] {comment_preview}")
    
    print("\nGenerating visualization...")
    plot_sentiment_graphs(sentiment_counts, video_title, channel_name, total)
    
    export = input("\nExport results to CSV? (y/n): ").lower()
    if export == 'y':
        filename = f"sentiment_{VIDEO_ID}.csv"
        df.to_csv(filename, index=False)
        print(f"Exported to {filename}")
        
        summary_file = f"summary_{VIDEO_ID}.txt"
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write(f"YouTube Comments Sentiment Analysis Report\n")
            f.write(f"="*50 + "\n")
            f.write(f"Video: {video_title}\n")
            f.write(f"Channel: {channel_name}\n")
            f.write(f"Video ID: {VIDEO_ID}\n")
            f.write(f"Total Comments Analyzed: {total}\n\n")
            for sentiment, count in sentiment_counts.items():
                percentage = (count/total)*100
                f.write(f"{sentiment}: {count} ({percentage:.1f}%)\n")
        print(f"Summary exported to {summary_file}")

print("\nAnalysis complete.")