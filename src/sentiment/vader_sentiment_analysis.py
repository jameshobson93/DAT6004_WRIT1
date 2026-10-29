from pathlib import Path

import nltk
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Download the VADER lexicon 
nltk.download('vader_lexicon')

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def process_sentiment_and_merge():
    print("Loading data...")
    # Load the tweets from the specific sheet
    tweets_path = PROJECT_ROOT / 'data' / 'processed' / 'COVID-19_Tweets_expanded_policy_filter_tokenised.xlsx'
    tweets_df = pd.read_excel(tweets_path, sheet_name='Expanded_Filter')
    
    # Load the network edges
    edges_path = PROJECT_ROOT / 'data' / 'processed' / 'covid19_edges.xlsx'
    edges_df = pd.read_excel(edges_path)

    # Initialize VADER sentiment analyzer
    sid = SentimentIntensityAnalyzer()

    print("Calculating sentiment scores...")
    # Apply VADER to the 'Tweet' column. We cast to string to avoid errors on empty cells.
    # polarity_scores returns a dictionary: {'neg': 0.0, 'neu': 0.0, 'pos': 0.0, 'compound': 0.0}
    sentiment_scores = tweets_df['Tweet'].apply(lambda tweet: sid.polarity_scores(str(tweet)))

    # Extract the scores into separate columns in our tweets DataFrame
    tweets_df['sentiment_compound'] = sentiment_scores.apply(lambda d: d['compound'])
    tweets_df['sentiment_pos'] = sentiment_scores.apply(lambda d: d['pos'])
    tweets_df['sentiment_neg'] = sentiment_scores.apply(lambda d: d['neg'])
    tweets_df['sentiment_neu'] = sentiment_scores.apply(lambda d: d['neu'])

    # Isolate the data we want to merge
    # We only need the join key ('Source row') and our new sentiment columns
    sentiment_data_to_merge = tweets_df[['Source row', 'sentiment_compound', 'sentiment_pos', 'sentiment_neg', 'sentiment_neu']]

    # Deduplicate in case there are multiple entries for the same Source row in the tweets file
    sentiment_data_to_merge = sentiment_data_to_merge.drop_duplicates(subset=['Source row'])

    print("Merging data...")
    # Merge the sentiment data into the edges DataFrame
    # A left join ensures we keep all existing edges, attaching sentiment where 'Source row' matches
    updated_edges_df = pd.merge(edges_df, sentiment_data_to_merge, on='Source row', how='left')

    # Export the final dataset
    output_filename = PROJECT_ROOT / 'data' / 'processed' / 'covid19_edges_with_sentiment.xlsx'
    updated_edges_df.to_excel(output_filename, index=False)
    
    print(f"Success! Network edges with sentiment scores have been saved to '{output_filename}'.")

if __name__ == "__main__":
    process_sentiment_and_merge()