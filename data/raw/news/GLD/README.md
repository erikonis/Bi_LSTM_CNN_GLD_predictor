# News about GLD

- `urls/`: addresses of the articles by period, from the GDELT project.
- `articles/`: address, state of the download and kind of source of each article. The texts belong to their publishers
  and are not part of this repository. `other/fetch_summaries.py` downloads them again where they are still online.
- `sentiments.json`: mean FinBERT sentiment and number of articles for each day. The training uses only this file.
