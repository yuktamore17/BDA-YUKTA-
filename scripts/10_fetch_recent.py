"""Download recent CPCB station readings (Feb 2025 onward) from OpenAQ's public archive.

    python scripts/10_fetch_recent.py                 # everything up to today
    python scripts/10_fetch_recent.py --end 2026-12-24

Writes data/recent_hourly.parquet. A run reads about 150,000 small files from
openaq-data-archive.s3.amazonaws.com; no account or key is needed.
"""
import argparse
import asyncio
import datetime as dt
import gzip
import io
import json
import ssl
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import aiohttp
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE = "https://openaq-data-archive.s3.amazonaws.com/records/csv.gz/"
STATIONS = Path("data/recent_stations.json")
SCHEMA = pa.schema([("location_id", pa.int64()), ("Datetime", pa.timestamp("us")), ("parameter", pa.string()),
                    ("units", pa.string()), ("value", pa.float64())])
START = dt.date(2025, 2, 19)                         # CPCB stations return to the archive


def parse(blobs):
    """15-minute rows -> means over (h-1, h], stamped h, so a row never contains later readings."""
    parts = []
    for b in blobs:
        try:
            parts.append(pd.read_csv(io.BytesIO(gzip.decompress(b)), usecols=["location_id", "datetime", "parameter", "units", "value"]))
        except (OSError, ValueError, EOFError):
            continue
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True)
    d = d[d["value"].between(0, 5e4)]
    d["Datetime"] = pd.to_datetime(d["datetime"].str[:19]).dt.ceil("h")        # local time (IST)
    return d.groupby(["location_id", "Datetime", "parameter", "units"], as_index=False)["value"].mean()


async def fetch(urls, size, workers, path):
    """Each batch holds whole stations, so batches never share an hour and can be written one by one."""
    ca = ssl.get_default_verify_paths().cafile
    ctx = ssl.create_default_context(cafile=ca)
    failed, rows, writer = [], 0, None
    pool = ProcessPoolExecutor(workers)
    loop = asyncio.get_running_loop()
    async with aiohttp.ClientSession(trust_env=True, connector=aiohttp.TCPConnector(limit=100, ssl=ctx)) as s:
        async def get(u):
            for k in range(5):
                try:
                    async with s.get(BASE + u, timeout=aiohttp.ClientTimeout(total=40)) as r:
                        if r.status == 200:
                            return await r.read()
                        if r.status in (403, 404):
                            return None
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass
                await asyncio.sleep(2 ** k / 2)
            failed.append(u)
        t = time.time()
        jobs = []

        async def save(n):                           # keep at most n batches waiting
            nonlocal writer, rows
            while len(jobs) > n:
                d = await jobs.pop(0)
                if d is not None:
                    table = pa.Table.from_pandas(d, schema=SCHEMA, preserve_index=False)
                    writer = writer or pq.ParquetWriter(path, SCHEMA)
                    writer.write_table(table)
                    rows += len(d)

        for i in range(0, len(urls), size):
            got = [b for b in await asyncio.gather(*map(get, urls[i:i + size])) if b]
            jobs.append(loop.run_in_executor(pool, parse, got))
            await save(workers)
            print(f"{min(i + size, len(urls)):,}/{len(urls):,} files checked, {time.time() - t:.0f}s", flush=True)
        await save(0)
    pool.shutdown()
    if writer:
        writer.close()
    return rows, failed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=dt.date.fromisoformat, default=START)
    ap.add_argument("--end", type=dt.date.fromisoformat, default=dt.date.today())
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    ids = list(json.loads(STATIONS.read_text()))
    days = [a.start + dt.timedelta(n) for n in range((a.end - a.start).days + 1)]
    urls = [f"locationid={i}/year={d:%Y}/month={d:%m}/location-{i}-{d:%Y%m%d}.csv.gz" for i in ids for d in days]
    rows, failed = asyncio.run(fetch(urls, 6 * len(days), a.workers, "data/recent_hourly.part"))
    if len(failed) > 0.01 * len(urls):
        raise SystemExit(f"{len(failed)} downloads failed; check the connection and run again")
    if not rows:
        raise SystemExit("No readings found for these dates")
    Path("data/recent_hourly.part").replace("data/recent_hourly.parquet")
    print(f"{rows:,} hourly values, {len(failed)} files failed")
