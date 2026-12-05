import os
import sys

_SUBMISSION_DIR = os.path.dirname(__file__)
_SRC_DIR = os.path.abspath(os.path.join(_SUBMISSION_DIR, "..", "src"))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import pandas as pd
from album.pipeline import AlbumPipeline


class SolutionPipeline:
    def __init__(self):
        self.pipeline = AlbumPipeline()

    def process_album(self, album: pd.DataFrame) -> pd.DataFrame:
        result = self.pipeline.process(album)
        return album[["event_id"]].join(result)
