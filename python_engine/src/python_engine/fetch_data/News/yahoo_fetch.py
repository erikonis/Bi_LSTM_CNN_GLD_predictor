"""Utilities to fetch and prepare news articles for a ticker.

Provides light wrappers around yfinance news metadata and scraping helpers
used by the sentiment pipeline.
"""

import yfinance as yf
import pandas as pd
import trafilatura
import numpy as np
from datetime import date, datetime, timedelta, timezone
from dataclasses import dataclass
from typing import List


def get_article_score(text: str) -> float:
    """Sentiment of a text. The language model is loaded with the first text, because it needs seconds and 440 MB."""
    from src.python_engine.fetch_data.News import finBERT_process

    return finBERT_process.get_article_score(text)


@dataclass
class NewsArticle:
    title: str
    publisher: str
    link: str
    pub_date: datetime
    summary: str


class NewsCollection:
    def __init__(self, ticker: str, articles: List[NewsArticle]):
        self.ticker = ticker
        self.articles = articles
        self.count = len(articles)


def read_article(item: dict) -> NewsArticle:
    """Read one news entry of yfinance.

    The fields are nested in `content`, and the time is a text in UTC. An entry without a time
    raises a KeyError, so that a new change of the format is reported and not taken for a day without news.
    """
    content = item["content"]
    url = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}
    return NewsArticle(
        title=content.get("title") or "No Title",
        publisher=(content.get("provider") or {}).get("displayName", "Unknown"),
        link=url.get("url", ""),
        pub_date=datetime.fromisoformat(content["pubDate"]).astimezone(timezone.utc),
        summary=content.get("summary") or "No summary available.",
    )


def fetch_ticker_news(ticker_symbol: str, days: int = 1) -> NewsCollection:
    """Fetch recent news metadata for `ticker_symbol` within the past `days` days.

    Args:
        ticker_symbol: Stock ticker to query via yfinance.
        days: Lookback window in days to include recent items.

    Returns:
        NewsCollection: Container with `articles` list and `count`.
    """
    ticker = yf.Ticker(ticker_symbol)
    raw_news = ticker.news
    
    cutoff_date = datetime.now(timezone.utc) - timedelta(days=days)
    articles = [read_article(item) for item in raw_news]
    processed_articles = [a for a in articles if a.pub_date >= cutoff_date]

    return NewsCollection(ticker_symbol, processed_articles)

def get_all_urls(news_collection) -> List[str]:
    """Extract article URL strings from a `NewsCollection`.

    Args:
        news_collection: NewsCollection instance returned by `fetch_ticker_news`.

    Returns:
        List[str]: List of article URLs (may contain empty strings).
    """
    return [article.link for article in news_collection.articles]

def fetch_article_text(url: str) -> str:
    """Fetch full article text using `trafilatura`.

    Args:
        url: Article URL to download and extract.

    Returns:
        str: Extracted article text, or empty string if extraction failed.
    """
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            text = trafilatura.extract(downloaded)
            return text if text else ""
    except Exception:
        # Swallow network/parsing errors; caller handles empty text.
        pass
    return ""

def process_sentiment(texts: List[str], sentiment_func) -> float:
    """Compute mean sentiment over a list of article texts using `sentiment_func`.

    Args:
        texts: List of article text strings.
        sentiment_func: Callable that maps text -> numeric sentiment score.

    Returns:
        float: Mean sentiment score across processed articles (0.0 if none).
    """
    if not texts:
        return 0.0
    
    scores = []
    for text in texts:
        if text.strip(): # Only process if there is actual content
            try:
                # We assume import_func returns a float/int
                score = sentiment_func(text)
                scores.append(score)
            except Exception:
                continue
    
    return float(np.mean(scores)) if scores else 0.0

def score_articles(articles: List[NewsArticle]) -> tuple:
    """Load the text of the articles and return (mean sentiment, number of readable articles)."""
    texts = [fetch_article_text(article.link) for article in articles]
    texts = [text for text in texts if text]
    return process_sentiment(texts, get_article_score), len(texts)


def news_inference_pipeline(ticker: str, days: int) -> tuple:
    """Return (sentiment, number of articles) for the news of the past `days` days, or (0.0, 0) after an error."""
    try:
        return score_articles(fetch_ticker_news(ticker, days=days).articles)
    except Exception as e:
        print(f"Pipeline encountered an issue: {e}. Defaulting to neutral values.")
        return 0.0, 0


def news_by_day(ticker: str, first_day: date) -> dict:
    """Return {day: (sentiment, number of articles)} since `first_day`, each with the news of that day only.

    Days are counted in UTC. Yahoo lists only the latest articles, so earlier days are missing in the result.
    """
    try:
        days = (datetime.now(timezone.utc).date() - first_day).days + 1
        articles = {}
        for article in fetch_ticker_news(ticker, days=days).articles:
            articles.setdefault(article.pub_date.date(), []).append(article)
        return {day: score_articles(group) for day, group in articles.items()}
    except Exception as e:
        print(f"Pipeline encountered an issue: {e}. Defaulting to neutral values.")
        return {}
