"""Archived NOAA GFS weather forecasts at each station, 00 UTC runs, leads 6 to 102 h.

Only the needed fields are read, by byte range, from the public archive (about 1 degree grid).
Writes data/gfs.parquet: one row per run, lead and station. Finished days are kept in data/gfs/.
"""
import asyncio
import json
from pathlib import Path

import aiohttp
import eccodes
import numpy as np
import pandas as pd

URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d:%Y%m%d}/00/atmos/gfs.t00z.pgrb2.1p00.f{lead:03d}"
FIELDS = {":TMP:2 m above ground:": "gfs_temp", ":RH:2 m above ground:": "gfs_rh", ":UGRD:10 m above ground:": "gfs_u",
          ":VGRD:10 m above ground:": "gfs_v", ":HPBL:surface:": "gfs_hpbl"}
LEADS = range(6, 103, 6)
DAYS = pd.date_range("2025-02-15", "2026-12-24")
OUT = Path("data/gfs")


def at_stations(blob, lat, lon):
    """Bilinear value of one GRIB field at the stations."""
    m = eccodes.codes_new_from_message(blob)
    ni, nj = eccodes.codes_get(m, "Ni"), eccodes.codes_get(m, "Nj")
    lat0, step = eccodes.codes_get(m, "latitudeOfFirstGridPointInDegrees"), eccodes.codes_get(m, "iDirectionIncrementInDegrees")
    g = eccodes.codes_get_values(m).reshape(nj, ni)
    eccodes.codes_release(m)
    r, c = (lat0 - lat) / step, lon / step
    i, j = r.astype(int), c.astype(int)
    a, b = r - i, c - j
    return (1 - a) * ((1 - b) * g[i, j] + b * g[i, j + 1]) + a * ((1 - b) * g[i + 1, j] + b * g[i + 1, j + 1])


async def get(s, url, headers=None):
    for k in range(6):
        try:
            async with s.get(url, headers=headers) as r:
                if r.status == 404:
                    return None
                r.raise_for_status()
                return await r.read()
        except (aiohttp.ClientError, asyncio.TimeoutError):
            await asyncio.sleep(2 ** k)
    raise RuntimeError(url)


async def one_lead(s, d, lead, lat, lon):
    url = URL.format(d=d, lead=lead)
    idx = await get(s, url + ".idx")
    if idx is None:
        return None
    lines = idx.decode().splitlines()
    start = [int(x.split(":")[1]) for x in lines]
    out = {}

    async def field(i, name):
        blob = await get(s, url, {"Range": f"bytes={start[i]}-{start[i + 1] - 1}"})
        out[name] = at_stations(blob, lat, lon)
    await asyncio.gather(*[field(i, n) for i, x in enumerate(lines) for key, n in FIELDS.items() if key in x and "fcst" in x])
    return pd.DataFrame(out).astype("float32").assign(lead=lead)


async def main():
    st = json.loads(Path("data/recent_stations.json").read_text())
    ids, lat, lon = list(st), np.array([v["lat"] for v in st.values()]), np.array([v["lon"] for v in st.values()])
    OUT.mkdir(exist_ok=True)
    todo = [d for d in DAYS if not (OUT / f"{d:%Y%m%d}.parquet").exists()]
    gate, missing, done = asyncio.Semaphore(8), [], 0

    async with aiohttp.ClientSession(trust_env=True, connector=aiohttp.TCPConnector(limit=64), timeout=aiohttp.ClientTimeout(total=60)) as s:
        async def day(d):
            nonlocal done
            async with gate:
                L = [x.assign(StationId=ids) for x in await asyncio.gather(*[one_lead(s, d, k, lat, lon) for k in LEADS]) if x is not None]
            if len(L) < len(LEADS):
                missing.append((f"{d:%Y-%m-%d}", len(LEADS) - len(L)))
            if L:
                pd.concat(L).assign(run=d).to_parquet(OUT / f"{d:%Y%m%d}.parquet", index=False)
            done += 1
            if done % 40 == 0:
                print(done, "of", len(todo), flush=True)
        await asyncio.gather(*[day(d) for d in todo])
    pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob("*.parquet"))]).to_parquet("data/gfs.parquet", index=False)
    print("done, missing leads:", missing)


if __name__ == "__main__":
    asyncio.run(main())
