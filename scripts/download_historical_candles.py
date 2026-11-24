"""
Sikander Historical Candle Downloader.
Downloads large-scale historical 5m klines from Binance USDT-M Perpetual Futures REST API.
"""

import os
import sys
import json
import time
import requests
from datetime import datetime, timezone, timedelta

def download_historical_klines(
    symbol: str = "ETHUSDT",
    interval: str = "5m",
    days: int = 180, # 6 months default
    output_path: str = "data/ethusdt_5m_6months.json"
):
    print(f"Starting historical download for {symbol} ({interval}) over past {days} days...")
    url = "https://fapi.binance.com/fapi/v1/klines"
    
    end_time = int(time.time() * 1000)
    target_start_time = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    
    all_klines = []
    current_end = end_time
    batch_num = 1
    
    while current_end > target_start_time:
        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": 1500,
            "endTime": current_end
        }
        try:
            r = requests.get(url, params=params, timeout=10)
            if r.status_code != 200:
                print(f"API Error {r.status_code}: {r.text}")
                time.sleep(1)
                continue
            data = r.json()
            if not data:
                break
                
            first_ts = data[0][0]
            last_ts = data[-1][0]
            
            # Prepend earlier data
            all_klines = data + all_klines
            
            dt_from = datetime.fromtimestamp(first_ts/1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
            dt_to = datetime.fromtimestamp(last_ts/1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
            print(f"Batch {batch_num:2d} | Fetched {len(data)} candles | {dt_from} to {dt_to} | Total: {len(all_klines)}")
            
            current_end = first_ts - 1
            batch_num += 1
            time.sleep(0.1) # Respect Binance rate limits
            
        except Exception as e:
            print(f"Network error on batch {batch_num}: {e}. Retrying...")
            time.sleep(2)
            
    # Deduplicate and sort by open_time
    by_ts = {k[0]: k for k in all_klines}
    sorted_klines = [by_ts[ts] for ts in sorted(by_ts.keys())]
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(sorted_klines, f)
        
    f_dt = datetime.fromtimestamp(sorted_klines[0][0]/1000, tz=timezone.utc).strftime("%Y-%m-%d")
    l_dt = datetime.fromtimestamp(sorted_klines[-1][0]/1000, tz=timezone.utc).strftime("%Y-%m-%d")
    print(f"\nSuccessfully saved {len(sorted_klines)} candles ({f_dt} to {l_dt}) to {output_path}!")
    return output_path

if __name__ == "__main__":
    days_to_fetch = int(sys.argv[1]) if len(sys.argv) > 1 else 180
    download_historical_klines(days=days_to_fetch)
