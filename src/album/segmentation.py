from __future__ import annotations

import numpy as np
import pandas as pd


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def segment_album(album: pd.DataFrame, time_minutes: float = 180.0, distance_km: float = 30.0) -> np.ndarray:
    n = len(album)
    if n == 0:
        return np.empty(0, dtype=int)
    ts = pd.to_datetime(album.get("timestamp"), errors="coerce", utc=True)
    ts_ns = ts.astype("int64").to_numpy() if hasattr(ts, "dt") else np.zeros(n, dtype=np.int64)
    gap_time = np.zeros(n, dtype=float)
    if n > 1:
        gap_time[1:] = np.diff(ts_ns) / 60_000_000_000.0
    lat = pd.to_numeric(album.get("lat", 0), errors="coerce").fillna(0).to_numpy(dtype=float)
    lng = pd.to_numeric(album.get("lng", 0), errors="coerce").fillna(0).to_numpy(dtype=float)
    gap_distance = np.zeros(n)
    if n > 1:
        gap_distance[1:] = haversine_km(lat[:-1], lng[:-1], lat[1:], lng[1:])
    metadata_gap = pd.to_numeric(album.get("Gap_from_prev", 0), errors="coerce").fillna(0).to_numpy(dtype=float)
    boundary = np.zeros(n, dtype=bool)
    boundary[1:] = ((gap_time[1:] > time_minutes) | (gap_distance[1:] > distance_km) | (metadata_gap[1:] > time_minutes))
    return np.cumsum(boundary).astype(int)
