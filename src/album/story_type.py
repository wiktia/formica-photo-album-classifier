from pathlib import Path
from runpy import run_path


STORY_TYPES = [
'Camping', 'Traditional Festival Celebration', 'Skiing', 'Beach Outing', 'Swimming', '-', 'Dining Out', 'Gym Workout', 'Birthday Party', 'Yoga / Meditation', 'Concert / Live Show', 'Amusement Park', 'Mountain Hiking', 'Wedding Ceremony', 'Ball Sports', 'Outdoor Running', 'Graduation Ceremony', 'Leisure Cycling', 'Dance Activity', 'Exhibition / Museum Visit'
]

CATEGORY_KEYWORDS = run_path(str(Path(__file__).with_name("words.txt")))["CATEGORY_KEYWORDS"]


def classify_story_types(album, segment_ids) -> list[str]:
    if len(album) == 0:
        return []
    text = (album.get("Caption", "") if "Caption" in album else "")
    if hasattr(text, "fillna"):
        text = text.fillna("").astype(str).str.lower()
    else:
        text = [""] * len(album)
    result = []
    for value in text:
        match = "Other"
        for category, terms in CATEGORY_KEYWORDS.items():
            if any(term in value for term in terms):
                match = category
                break
        result.append(match)
    return result
