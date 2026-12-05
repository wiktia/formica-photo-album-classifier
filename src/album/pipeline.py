from __future__ import annotations

import numpy as np
import pandas as pd

from .segmentation import segment_album
from .noise import classify_noise
from .story_type import classify_story_types
from .key_photos import select_key_photos


class AlbumPipeline:
    def process(self, album: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(album, pd.DataFrame):
            raise TypeError("album must be a pandas DataFrame")
        segment_ids = segment_album(album)
        noise_mask = classify_noise(album, segment_ids)
        types = classify_story_types(album, segment_ids)
        keys = select_key_photos(album, segment_ids, noise_mask)

        out = pd.DataFrame(index=album.index)
        story_ids = np.empty(len(album), dtype=object)
        for i, sid in enumerate(segment_ids):
            story_ids[i] = "Noise" if noise_mask[i] else f"story_{int(sid):05d}"
        story_types = np.array(["-" if noise_mask[i] else types[i] for i in range(len(album))], dtype=object)
        out["story_id"] = story_ids
        out["story_type"] = story_types
        out["key_photo"] = np.array(["Y" if keys[i] == "Y" and not noise_mask[i] else "-" for i in range(len(album))], dtype=object)
        out.index.name = None
        return out
