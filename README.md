# DAT6004 WRIT1

## Project structure

- `data/raw/` contains the original tweet workbook.
- `data/processed/` contains the tokenised workbook and network edge/node data.
- `src/` contains preprocessing, network analysis, and sentiment scripts.
- `output/` separates network, temporal, and sentiment results.
- `report/` contains the project report.

## Running the analyses

Run commands from the project root; script defaults use paths rooted at the
project directory, so they also work when launched from another working
directory.

```powershell
python src/sentiment/vader_sentiment_analysis.py
python src/network/network_analysis.py
python src/network/covid19_network_analysis.py --export
```

Sentiment analysis reads the tokenised workbook and edge list from
`data/processed/`, then writes the sentiment-annotated edge workbook there.
Network analysis writes figures and tables under `output/network/`; topic
trends are written under `output/temporal/`.

The preprocessing script expects a semicolon-delimited CSV input. Its default
input is `data/raw/COVID-19_Tweets.csv`; pass a different input path if your raw
CSV has another name. Its cleaned CSV is saved under `data/processed/`. The
lockdown subset script uses that cleaned CSV by default.
