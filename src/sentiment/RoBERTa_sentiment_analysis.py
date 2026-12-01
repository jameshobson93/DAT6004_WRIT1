import os
from pathlib import Path

import pandas as pd
import torch

# Hugging Face Xet downloads can return 403 errors on restricted networks.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax



PROJECT_ROOT = Path(__file__).resolve().parents[2]

# RoBERTa model specifically designed for Twitter sentiment analysis
MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"


def preprocess_tweet(tweet):
    """
    Preprocess tweets in the format recommended for Twitter-RoBERTa.

    User mentions are replaced with @user.
    URLs are replaced with http.
    """
    words = str(tweet).split()

    processed_words = []

    for word in words:
        if word.startswith("@") and len(word) > 1:
            word = "@user"
        elif word.startswith("http"):
            word = "http"

        processed_words.append(word)

    return " ".join(processed_words)


def process_sentiment_and_merge():

    print("Loading data...")

    #
    # 1. Load in the data


    # Load tweets from the specific sheet
    tweets_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "COVID-19_Tweets_expanded_policy_filter_tokenised.xlsx"
    )

    tweets_df = pd.read_excel(
        tweets_path,
        sheet_name="Expanded_Filter"
    )

    # Load network edges
    edges_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "covid19_edges.xlsx"
    )

    edges_df = pd.read_excel(edges_path)

    
    # 2. Load RoBERTa model
    

    print("Loading Twitter-RoBERTa model...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    )

    # Put model into evaluation mode
    model.eval()

    # Use GPU if available, otherwise CPU
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)

    print(f"Using device: {device}")

    
    # 3. Sentiment function
    

    def get_roberta_sentiment(tweet):

        # Replace missing values
        if pd.isna(tweet):
            tweet = ""

        # Apply Twitter-specific preprocessing
        tweet = preprocess_tweet(tweet)

        # Convert the tweet into tokens that RoBERTa understands
        encoded_input = tokenizer(
            tweet,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        # Move tokens onto CPU/GPU
        encoded_input = {
            key: value.to(device)
            for key, value in encoded_input.items()
        }

        # Run the tweet through RoBERTa
        with torch.no_grad():
            output = model(**encoded_input)

        # Convert raw model output into probabilities
        scores = output.logits[0].detach().cpu().numpy()

        scores = softmax(scores)

        # Scores correspond to:
        # 0 = Negative
        # 1 = Neutral
        # 2 = Positive

        negative = float(scores[0])
        neutral = float(scores[1])
        positive = float(scores[2])

        # Determine the sentiment with the highest probability
        sentiment_labels = [
            "Negative",
            "Neutral",
            "Positive"
        ]

        sentiment_label = sentiment_labels[scores.argmax()]

        return pd.Series(
            [
                negative,
                neutral,
                positive,
                sentiment_label
            ]
        )

    
    # 4. Calculate sentiment scores using RoBERTa
    

    print("Calculating RoBERTa sentiment scores...")

    tweets_df[
        [
            "roberta_neg",
            "roberta_neu",
            "roberta_pos",
            "roberta_sentiment"
        ]
    ] = tweets_df["Tweet"].apply(
        get_roberta_sentiment
    )

    
    # 5. Prepare data for merging with network edges

    sentiment_data_to_merge = tweets_df[
        [
            "Source row",
            "roberta_neg",
            "roberta_neu",
            "roberta_pos",
            "roberta_sentiment"
        ]
    ]

    # Deduplicate in case several records have the same Source row
    sentiment_data_to_merge = (
        sentiment_data_to_merge
        .drop_duplicates(subset=["Source row"])
    )

    
    # 6. Merge with nework edges
    

    print("Merging data...")

    updated_edges_df = pd.merge(
        edges_df,
        sentiment_data_to_merge,
        on="Source row",
        how="left"
    )

    
    # 7. Export the results to an Excel file
   

    output_filename = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "covid19_edges_with_roberta_sentiment.xlsx"
    )

    updated_edges_df.to_excel(
        output_filename,
        index=False
    )

    print(
        f"Success! Network edges with RoBERTa sentiment "
        f"scores have been saved to '{output_filename}'."
    )


if __name__ == "__main__":
    process_sentiment_and_merge()