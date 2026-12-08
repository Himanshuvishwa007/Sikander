import unittest
from src.market_data.orderbook import (
    LocalOrderBook,
    BookSnapshotEvent,
    DepthUpdateEvent,
    TradeEvent,
    CandleEvent,
    normalize_binance_event,
)
from src.microstructure.features import MicrostructureEngine
from src.context.context_engine import ContextEngine, MarketRegimeState


class TestOrderBookAndMicrostructure(unittest.TestCase):
    def test_event_normalization_all_types(self):
        t = normalize_binance_event({"e": "aggTrade", "s": "ETHUSDT", "T": 1000, "a": 1, "p": "2000.5", "q": "1.25", "m": False})
        self.assertIsInstance(t, TradeEvent)
        self.assertEqual(t.side, "BUY")
        self.assertAlmostEqual(t.signed_qty, 1.25)

        t_raw = normalize_binance_event({"e": "trade", "s": "ETHUSDT", "T": 1005, "t": 9199, "p": "2000.6", "q": "0.5", "m": True})
        self.assertIsInstance(t_raw, TradeEvent)
        self.assertEqual(t_raw.side, "SELL")
        self.assertEqual(t_raw.trade_id, 9199)

        from src.connectivity.ws_client import BinanceWebSocketClient
        ws_url = BinanceWebSocketClient("ETHUSDT", ws_base_url="wss://fstream.binance.com/ws").build_stream_url()
        self.assertIn("ethusdt@trade", ws_url)
        self.assertNotIn("ethusdt@aggTrade", ws_url)

        d = normalize_binance_event({"e": "depthUpdate", "s": "ETHUSDT", "E": 1050, "U": 101, "u": 103, "pu": 100, "b": [["2000.0", "5.0"]], "a": [["2000.5", "4.0"]]})
        self.assertIsInstance(d, DepthUpdateEvent)
        self.assertEqual(d.prev_final_id, 100)

        k = normalize_binance_event({"e": "kline", "s": "ETHUSDT", "k": {"s": "ETHUSDT", "i": "1m", "t": 60000, "T": 119999, "o": "2000", "h": "2002", "l": "1999", "c": "2001", "v": "50", "x": True}})
        self.assertIsInstance(k, CandleEvent)
        self.assertTrue(k.is_closed)
        self.assertEqual(k.interval, "1m")

    def test_sequence_validation_and_gap_resync(self):
        book = LocalOrderBook("ETHUSDT", max_levels=20)
        # Buffered before snapshot
        self.assertFalse(book.process_depth_update(DepthUpdateEvent("ETHUSDT", 1000, 95, 102, 94, [(2000.0, 8.0)], [(2000.5, 4.0)])))
        self.assertFalse(book.synced)

        drained = book.apply_snapshot(BookSnapshotEvent("ETHUSDT", 990, 100, [(2000.0, 5.0)], [(2000.5, 5.0)]))
        self.assertEqual(drained, 1)
        self.assertTrue(book.synced)
        self.assertEqual(book.best_bid, (2000.0, 8.0))

        # Continuous pu == 102 succeeds
        self.assertTrue(book.process_depth_update(DepthUpdateEvent("ETHUSDT", 1100, 103, 104, 102, [(2000.0, 9.0)], [])))
        self.assertEqual(book.last_update_id, 104)

        # Sequence gap pu=106 != 104 triggers resync flag
        self.assertFalse(book.process_depth_update(DepthUpdateEvent("ETHUSDT", 1200, 107, 108, 106, [(2000.0, 1.0)], [])))
        self.assertTrue(book.needs_resync)
        self.assertFalse(book.synced)
        self.assertEqual(book.sequence_gaps, 1)

    def test_microstructure_100ms_500ms_1s_features(self):
        book = LocalOrderBook("ETHUSDT")
        book.apply_snapshot(BookSnapshotEvent(
            "ETHUSDT", 10_000, 100,
            bids=[(2000.0, 12.0), (1999.8, 10.0), (1999.5, 8.0)],
            asks=[(2000.2, 3.0), (2000.4, 4.0), (2000.6, 5.0)],
        ))
        micro_eng = MicrostructureEngine(depth_levels=10)
        micro_eng.on_book_update(book, now_ms=10_000)

        # Aggressive BUY trades across 1s, 500ms, 100ms windows
        micro_eng.on_trade(TradeEvent("ETHUSDT", 9_400, 1, 2000.2, 2.0, False), book)
        micro_eng.on_trade(TradeEvent("ETHUSDT", 9_920, 2, 2000.2, 3.0, False), book)
        book.process_depth_update(DepthUpdateEvent("ETHUSDT", 10_100, 101, 101, 100, [(2000.0, 15.0)], [(2000.2, 2.0)]))
        feats = micro_eng.on_book_update(book, now_ms=10_100)

        self.assertIsNotNone(feats)
        self.assertGreater(feats.obi_l1, 0.5)
        self.assertGreater(feats.obi_l5, 0.2)
        self.assertGreater(feats.microprice, feats.mid_price)
        self.assertGreater(feats.microprice_tilt_bps, 0.0)
        self.assertGreater(feats.ofi_100ms, 0.0)
        self.assertGreater(feats.ofi_500ms, 0.0)
        self.assertGreater(feats.trade_imbalance_500ms, 0.9)
        self.assertGreater(feats.spread_bps, 0.0)
        self.assertGreater(feats.depth_imbalance, 0.0)
        self.assertGreater(feats.bid_slope, 0.0)

    def test_context_engine_multi_resolution(self):
        ctx_eng = ContextEngine()
        base_ts = 1_700_000_000_000
        for i in range(25):
            for iv, step in (("1m", 60_000), ("5m", 300_000), ("15m", 900_000)):
                p = 2000.0 + i * 2.0
                ctx_eng.on_candle(CandleEvent("ETHUSDT", iv, base_ts + i * step, base_ts + (i + 1) * step, p - 0.5, p + 1.0, p - 1.0, p, 100.0, True))
        snap = ctx_eng.latest_context
        self.assertGreater(snap.momentum_1m_bps, 0.0)
        self.assertEqual(snap.trend_15m_bias, 1.0)
        self.assertIn(snap.regime_5m, (MarketRegimeState.TRENDING_UP, MarketRegimeState.RANGING, MarketRegimeState.HIGH_VOLATILITY, MarketRegimeState.NEUTRAL))


if __name__ == "__main__":
    unittest.main()
