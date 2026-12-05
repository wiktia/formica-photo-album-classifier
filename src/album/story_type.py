STORY_TYPES = [
'Camping', 'Traditional Festival Celebration', 'Skiing', 'Beach Outing', 'Swimming', '-', 'Dining Out', 'Gym Workout', 'Birthday Party', 'Yoga / Meditation', 'Concert / Live Show', 'Amusement Park', 'Mountain Hiking', 'Wedding Ceremony', 'Ball Sports', 'Outdoor Running', 'Graduation Ceremony', 'Leisure Cycling', 'Dance Activity', 'Exhibition / Museum Visit'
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
        "Activity": ("activity", "exercise", "workout", "walking", "cycling", "playing", "running", "hiking"),
        "Architecture": ("architecture", "building", "house", "tower", "bridge", "church", "historic", "exterior"),
        "Art": ("art", "painting", "drawing", "sculpture", "gallery", "exhibition", "craft"),
        "Birthday": ("birthday", "bday", "cake", "candles", "birthday party", "birthday cake"),
        "Daily Life": ("daily life", "routine", "home", "kitchen", "breakfast", "lunch", "dinner"),
        "Document": ("document", "paper", "certificate", "form", "passport", "ticket", "sign"),
        "Festival": ("festival", "fair", "parade", "carnival", "market", "celebration"),
        "Food": ("food", "meal", "restaurant", "dish", "cuisine", "coffee", "dining"),
        "Gathering": ("gathering", "friends", "family", "group", "meeting", "party", "social"),
        "Graduation": ("graduation", "graduate", "diploma", "ceremony", "school"),
        "Other": ("other", "miscellaneous", "unknown"),
        "Performance": ("performance", "concert", "stage", "theater", "theatre", "music", "dance", "show"),
        "Plant": ("plant", "flower", "garden", "tree", "botanical", "floral"),
        "Portrait": ("portrait", "selfie", "person", "people", "headshot", "human"),
        "Scenery": ("scenery", "landscape", "mountain", "beach", "lake", "sunset", "forest", "view"),
        "Sports": ("sports", "sport", "football", "soccer", "basketball", "match", "stadium", "gym"),
        "Vehicle": ("vehicle", "car", "bus", "train", "bicycle", "motorcycle", "bike", "flight", "airport"),
        "Wedding": ("wedding", "bride", "groom", "marriage", "engagement"),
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
