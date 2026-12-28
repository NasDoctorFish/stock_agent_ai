import json
import os
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from plunge import config, detector, telegram_commands as tg
from plunge.config import TickerConfig, WatchlistConfig

NOW = datetime(2026, 10, 26, 15, 0, tzinfo=timezone.utc)


def frames(now, value):
    index = pd.DatetimeIndex([now-timedelta(minutes=5), now-timedelta(minutes=1)])
    bars = pd.DataFrame({"Close": [100, value], "High": [101, value]}, index=index)
    daily = pd.DataFrame({"Close": [110, 100, 90]}, index=pd.to_datetime(["2026-10-22","2026-10-23","2026-10-26"]))
    return bars, daily


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name)
        self.patch = patch.multiple(detector, ALERTS=self.data/"alerts.json", STATUS=self.data/"status.json")
        self.patch.start()
        self.cfgpatch = patch.object(config, "SETTINGS_PATH", self.data/"settings.json")
        self.cfgpatch.start()

    def tearDown(self):
        self.patch.stop()
        self.cfgpatch.stop()
        self.tmp.cleanup()

    def test_reference_and_staleness(self):
        b, d = frames(NOW, 94)
        for ref, expected in (("prior_close",100),("intraday_high",101),("n_day_high",110)):
            t=TickerConfig("AAPL", reference=ref)
            q,e=detector.evaluate_intraday(t,b,d,NOW)
            self.assertEqual(e["reference_price"],expected)
        self.assertEqual(detector.evaluate_intraday(t,b,d,NOW+timedelta(minutes=30)),(None,None))
        self.assertFalse(detector.market_open("^KS11",NOW))
        self.assertTrue(detector.market_open("^GSPC",NOW))

    def test_dedup_recovery_and_alert_history(self):
        t=TickerConfig("AAPL",reference="prior_close",cooldown_minutes=1)
        cfg=WatchlistConfig(tickers=[t])
        def scan(value, now):
            b,d=frames(now,value)
            return detector.scan(cfg,notify=False,now=now,fetch=lambda syms,period,interval: [(s,d if interval=="1d" else b) for s in syms])
        self.assertEqual(len(scan(94,NOW)),1)
        self.assertEqual(scan(93,NOW+timedelta(minutes=2)),[])
        self.assertEqual(scan(99,NOW+timedelta(minutes=3)),[])
        self.assertEqual(len(scan(93,NOW+timedelta(minutes=4))),1)
        self.assertEqual(len(detector.get_alerts()),2)
        self.assertEqual(detector.scan(WatchlistConfig(enabled=False),fetch=lambda *a: self.fail("disabled scan called fetch")),[])
        self.assertEqual(detector.scan(WatchlistConfig(),fetch=lambda *a: self.fail("empty scan called fetch")),[])

    def test_stale_status_and_missing_reference(self):
        t=TickerConfig("AAPL",reference="prior_close")
        cfg=WatchlistConfig(tickers=[t])
        b,d=frames(NOW,94)
        result=detector.scan(cfg,False,NOW+timedelta(minutes=30),fetch=lambda syms,p,i:[("AAPL",d if i=="1d" else b)])
        self.assertEqual(result,[])
        self.assertEqual(detector.get_status()["AAPL"]["state"],"stale_or_unavailable")
        q,e=detector.evaluate_intraday(t,b,pd.DataFrame(),NOW)
        self.assertIsNone(e)
        self.assertEqual(q["state"],"reference_unavailable")

    def test_telegram_owner_settings_and_callback(self):
        calls=[]
        api=lambda method,payload:calls.append((method,payload))
        msg={"chat":{"id":42,"type":"private"},"from":{"id":42},"text":"/plunge off","message_id":1}
        with patch.dict(os.environ,{"TELEGRAM_CHAT_ID":"42","PLUNGE_ADMIN_IDS":"","PLUNGE_ENABLED":"1"}):
            self.assertTrue(tg.handle_update({"message":msg},api))
            self.assertFalse(config.load_settings()["enabled"])
            self.assertEqual(calls[-1][0],"sendMessage")
            query={"id":"q","data":"pl:set:index:3","from":{"id":42},"message":msg}
            self.assertTrue(tg.handle_update({"callback_query":query},api))
            self.assertEqual(config.load_settings()["index_threshold"],3)
            self.assertEqual(calls[-1][0],"editMessageText")
            self.assertTrue(tg.handle_update({"callback_query":dict(query, data="pl:set:index:100")},api))
            self.assertEqual(config.load_settings()["index_threshold"],3)
            self.assertTrue(tg.handle_update({"callback_query":dict(query, data="pl:enabled",**{"from":{"id":99}})},api))
            self.assertFalse(config.load_settings()["enabled"])
            self.assertFalse(tg.handle_update({"message":dict(msg,text="/add")},api))
            groups=config.load_runtime_config().tickers
            self.assertTrue(any(t.group=="INDEX" for t in groups))
            self.assertTrue(any(t.group=="ETF" for t in groups))

if __name__=="__main__":
    unittest.main()
