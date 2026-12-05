'''Listing unique story types from data. Created for single use.'''
import pandas as pd
from pathlib import Path

values = []

for path in sorted(Path("train").glob("*.txt")):
    album_df = pd.read_csv(path, sep="\t")
    values += list(album_df["story_type"].unique())

for i, value in enumerate(sorted(set(values)), 1):
    print(i, value)