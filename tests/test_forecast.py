"""The entered day must reach the network, prepared exactly like the data of the training.

Needs the packages of the application (python_engine), and is skipped without them.
"""

import importlib.util
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python_engine"))
INSTALLED = all(importlib.util.find_spec(name) for name in ("pandas_ta", "dtale", "yfinance", "trafilatura"))
if INSTALLED:
    # The language model for the news would be downloaded.
    sys.modules.setdefault("src.python_engine.fetch_data.News.finBERT_process", mock.MagicMock())
    from src.python_engine.inference import inference
    from src.python_engine.training.dataset_former import MarketDataset, one_row_per_day

RAW = ["Date", "Year", "Open", "High", "Low", "Close", "Volume", "Sentiment", "Count"]


@unittest.skipUnless(INSTALLED, "needs the packages of the application")
class Forecast(unittest.TestCase):
    def setUp(self):
        self.dataset = MarketDataset.load("GLD")
        self.engine = inference.ModelInference("GLD", "predictor_bilstmCNN_GLD")
        # The data of the training. Later rows were appended by an update that used too few days for the indicators.
        stored = one_row_per_day(self.dataset.dataframe)
        self.stored = stored[stored["Date"] <= "2025-11-24"]

    def sample(self, day, days_between=None, **changes):
        values = {name.lower(): day[name] for name in ("Open", "High", "Low", "Close", "Volume", "Sentiment")}
        return self.dataset.form_inference_sample(
            **{**values, "sentiment_vol": day["Count"], **changes},
            mkt_cols=self.engine.mkt_cols, sent_cols=self.engine.sent_cols, days_between=days_between)

    def test_window_is_the_same_as_in_training(self):
        """Cut the last ten days, enter the last one again, and compare with the stored rows."""
        self.dataset.dataframe = self.stored.iloc[:-10]
        market, news = self.sample(self.stored.iloc[-1], days_between=self.stored.iloc[-10:-1][RAW])
        expected = self.stored.iloc[-self.dataset.seq_len:]
        np.testing.assert_allclose(market, expected[self.engine.mkt_cols].astype(float), atol=1e-3)
        np.testing.assert_allclose(news, expected[self.engine.sent_cols].astype(float), atol=1e-3)

    def test_each_input_changes_the_window(self):
        day = self.stored.iloc[-1]
        market, news = self.sample(day)
        for name in ("open", "high", "low", "close", "volume"):
            changed, _ = self.sample(day, **{name: day[name.capitalize()] * 1.01})
            self.assertFalse(np.allclose(changed[-1], market[-1]), name)
        for name, value in (("sentiment", 0.7), ("sentiment_vol", 40)):
            _, changed = self.sample(day, **{name: value})
            self.assertFalse(np.allclose(changed[-1], news[-1]), name)

    def test_prices_keep_their_names(self):
        with mock.patch.object(inference, "news_inference_pipeline", return_value=(0.1, 3)), \
                mock.patch.object(inference, "fetch_new_days", return_value=pd.DataFrame()), \
                mock.patch.object(MarketDataset, "load") as load:
            load.return_value.end_date = date.today() - timedelta(days=1)
            self.engine.form_input(1.0, 4.0, 0.5, 2.0, 100)
            given = load.return_value.form_inference_sample.call_args.kwargs
        self.assertEqual([given[k] for k in ("open", "high", "low", "close")], [1.0, 4.0, 0.5, 2.0])

    def test_missing_days_are_an_error(self):
        with mock.patch.object(inference, "news_inference_pipeline", return_value=(0.0, 0)), \
                mock.patch.object(inference, "fetch_new_days", return_value=pd.DataFrame()):
            with self.assertRaises(RuntimeError):
                self.engine.form_input(423, 445, 422, 444, 8500000)

    def test_update_keeps_each_day_once(self):
        self.dataset.dataframe = self.stored.iloc[:-10]
        self.dataset.add_data(self.stored.iloc[-10:][RAW])
        self.dataset.add_data(self.stored.iloc[-3:][RAW])
        dates = self.dataset.dataframe["Date"]
        self.assertFalse(dates.duplicated().any())
        # The last day waits for its target, the price of the next day.
        self.assertEqual(list(dates), list(self.stored["Date"].iloc[:-1]))


if __name__ == "__main__":
    unittest.main()
