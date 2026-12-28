"""The news of Yahoo must reach the network: the format of the entries, the time window, and the mean per article."""

import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

# Loaded before the replacement below, because Python can load numpy only once.
import numpy  # noqa: F401
import pandas  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python_engine"))

# The packages for downloads and the language model are large and not needed here.
SENTIMENT = "src.python_engine.fetch_data.News.finBERT_process"
with mock.patch.dict(sys.modules, {name: mock.MagicMock() for name in ("yfinance", "trafilatura", SENTIMENT)}):
    from src.python_engine.fetch_data.News import yahoo_fetch


def entry(hours_ago, url="https://example.org/a"):
    time = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    return {"id": "1", "content": {
        "title": "Gold rises", "summary": "", "pubDate": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provider": {"displayName": "Paper"}, "canonicalUrl": {"url": url}, "clickThroughUrl": None,
    }}


class News(unittest.TestCase):
    def run_pipeline(self, entries, texts, scores):
        with mock.patch.object(yahoo_fetch.yf, "Ticker") as ticker, \
                mock.patch.object(yahoo_fetch, "fetch_article_text", side_effect=texts.get), \
                mock.patch.object(yahoo_fetch, "get_article_score", side_effect=scores.get):
            ticker.return_value.news = entries
            return yahoo_fetch.news_inference_pipeline("GLD", 1)

    def test_reads_an_entry(self):
        article = yahoo_fetch.read_article(entry(2))
        self.assertEqual((article.title, article.publisher, article.link), ("Gold rises", "Paper", "https://example.org/a"))
        self.assertIsNotNone(article.pub_date.tzinfo)

    def test_score_is_the_mean_over_articles(self):
        entries = [entry(1, "a"), entry(2, "b"), entry(30, "old"), entry(3, "unreadable")]
        score, count = self.run_pipeline(entries, {"a": "good", "b": "bad", "old": "good"}, {"good": 0.8, "bad": -0.4})
        self.assertAlmostEqual(score, 0.2)
        self.assertEqual(count, 2)

    def test_a_day_gets_only_its_own_news(self):
        today = datetime.now(timezone.utc).date()
        with mock.patch.object(yahoo_fetch.yf, "Ticker") as ticker, \
                mock.patch.object(yahoo_fetch, "fetch_article_text", side_effect=lambda url: url), \
                mock.patch.object(yahoo_fetch, "get_article_score", side_effect={"new": 0.9, "old": -0.5}.get):
            ticker.return_value.news = [entry(0, "new"), entry(48, "old")]
            news = yahoo_fetch.news_by_day("GLD", today - timedelta(days=5))
        self.assertEqual(news, {today: (0.9, 1), today - timedelta(days=2): (-0.5, 1)})

    def test_no_news_is_neutral(self):
        self.assertEqual(self.run_pipeline([], {}, {}), (0.0, 0))

    def test_unknown_format_is_not_read_as_no_news(self):
        with self.assertRaises(KeyError):
            yahoo_fetch.read_article({"title": "Old format", "providerPublishTime": 1})


if __name__ == "__main__":
    unittest.main()
