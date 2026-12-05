STORY_TYPES = [
    "Travel", "Food", "Family", "Friends", "Nature", "City", "Sport",
    "Culture", "Shopping", "Pets", "Work", "Education", "Celebration",
    "Wedding", "Daily life", "Nightlife", "Transport", "Wellness", "Other",
]


def classify_story_types(album, segment_ids) -> list[str]:
    if len(album) == 0:
        return []
    text = (album.get("Caption", "") if "Caption" in album else "")
    if hasattr(text, "fillna"):
        text = text.fillna("").astype(str).str.lower()
    else:
        text = [""] * len(album)
    keywords = {
        "Food": ("food", "restaurant", "dinner", "lunch", "breakfast", "cafe"),
        "Family": ("family", "parents", "kids", "children"),
        "Friends": ("friends", "friend", "party"),
        "Nature": ("nature", "mountain", "beach", "forest", "hike", "lake"),
        "Travel": ("travel", "trip", "hotel", "airport", "tour"),
        "Sport": ("sport", "running", "football", "match", "gym"),
        "Celebration": ("birthday", "celebration", "cake"),
        "Wedding": ("wedding", "bride", "groom"),
        "Work": ("work", "office", "meeting"),
        "Education": ("school", "study", "class", "graduation"),
        "Shopping": ("shopping", "mall", "store"),
        "Pets": ("pet", "dog", "cat"),
        "Nightlife": ("club", "night", "bar"),
        "Transport": ("train", "bus", "car", "flight"),
        "Wellness": ("spa", "health", "gym", "yoga"),
        "Culture": ("museum", "gallery", "concert", "theater"),
    }
    result = []
    for value in text:
        match = "Other"
        for category, terms in keywords.items():
            if any(term in value for term in terms):
                match = category
                break
        result.append(match)
    return result
