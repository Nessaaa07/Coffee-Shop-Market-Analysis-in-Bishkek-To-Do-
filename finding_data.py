"""
Kyrgyzstan Coffee Shop Data Scraper
Sources: 2GIS Catalog API + Google Places API
Goal: Maximum data collection for model training
"""

import requests
import csv
import json
import time
# import os
from datetime import datetime

# ─── CONFIG ───────────────────────────────────────────────────────────────────

TWOGIS_API_KEY = "6bd943a7-1439-451c-85f0-6c9850b0def7"
GOOGLE_API_KEY = "AIzaSyCKxPGyaoLdFmob5IpzEc4yiC8Fti5SlVk"   # <-- replace with your key

OUTPUT_CSV  = "kg_coffee_all.csv"
OUTPUT_JSON = "kg_coffee_all.json"

# Cities in Kyrgyzstan with (lon, lat) centres and search radius in metres
KG_CITIES = [
    {"name": "Bishkek",   "location": "74.5698,42.8746", "radius": 12000},
    {"name": "Osh",       "location": "72.7936,40.5283", "radius": 8000},
    {"name": "Jalal-Abad","location": "72.9917,40.9333", "radius": 6000},
    {"name": "Karakol",   "location": "78.3936,42.4896", "radius": 5000},
]

# Search terms covering coffee shops in Russian, Kyrgyz, and English
SEARCH_QUERIES = [
    "кофейня", "кофе", "coffee", "coffee shop",
    "капучино", "эспрессо",
]

# ─── 2GIS SCRAPER ─────────────────────────────────────────────────────────────

TWOGIS_BASE = "https://catalog.api.2gis.com/3.0/items"

# All fields supported by the 2GIS items endpoint
TWOGIS_FIELDS = ",".join([
    "items.name",
    "items.name_ex",
    "items.address",
    "items.address_name",
    "items.full_address_name",
    "items.point",
    "items.reviews",
    "items.rubrics",
    "items.org",
    "items.contact_groups",
    "items.schedule",
    "items.description",
    "items.photos",
    "items.is_verified",
    "items.stat",
    "items.external_content",
    "items.links",
    "items.floors",
    "items.level",
])


def fetch_2gis_page(query, location, radius, page, locale="ru_KG"):
    params = {
        "q": query,
        "locale": locale,
        "location": location,
        "radius": radius,
        "page_size": 50,
        "page": page,
        "key": TWOGIS_API_KEY,
        "fields": TWOGIS_FIELDS,
        "sort": "rating",
    }
    try:
        r = requests.get(TWOGIS_BASE, params=params, timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"    [2GIS] Error page {page}: {e}")
        return {}


def parse_2gis_item(item, city, query):
    reviews  = item.get("reviews", {})
    point    = item.get("point", {})
    schedule = item.get("schedule", {})
    rubrics  = item.get("rubrics", [])
    contacts = item.get("contact_groups", [])

    # Flatten contact info
    phones, websites, emails, social = [], [], [], []
    for group in contacts:
        for c in group.get("contacts", []):
            t = c.get("type", "")
            v = c.get("value", "")
            if t == "phone":        phones.append(v)
            elif t == "website":    websites.append(v)
            elif t == "email":      emails.append(v)
            elif t in ("vkontakte","instagram","facebook","twitter","telegram"):
                social.append(f"{t}:{v}")

    # Working hours summary
    hours_summary = {}
    for day, info in schedule.items():
        if isinstance(info, dict):
            working = info.get("working_hours", [])
            if working:
                hours_summary[day] = working[0].get("from","?") + "-" + working[0].get("to","?")
            else:
                hours_summary[day] = "closed"

    # Photos count
    photos = item.get("photos", {})
    photo_count = photos.get("count", 0) if isinstance(photos, dict) else 0

    return {
        # Identity
        "source":           "2gis",
        "city":             city,
        "search_query":     query,
        "place_id_2gis":    item.get("id"),
        "name":             item.get("name"),
        "name_ru":          item.get("name_ex", {}).get("primary"),
        "name_ex":          item.get("name_ex", {}).get("extension"),
        "org_name":         item.get("org", {}).get("name"),

        # Location
        "address":          item.get("address_name") or item.get("full_address_name"),
        "full_address":     item.get("full_address_name"),
        "lat":              point.get("lat"),
        "lon":              point.get("lon"),

        # Ratings & Reviews
        "rating":                           reviews.get("general_rating"),
        "reviews_count":                    reviews.get("general_review_count"),
        "reviews_with_stars":               reviews.get("general_review_count_with_stars"),
        "rating_food":                      reviews.get("attributes", {}).get("food"),
        "rating_service":                   reviews.get("attributes", {}).get("service"),
        "rating_interior":                  reviews.get("attributes", {}).get("interior"),
        "rating_cleanliness":               reviews.get("attributes", {}).get("cleanliness"),

        # Categories
        "rubrics":          "|".join([r.get("name","") for r in rubrics]),
        "rubric_ids":       "|".join([str(r.get("id","")) for r in rubrics]),

        # Contact
        "phones":           "|".join(phones),
        "websites":         "|".join(websites),
        "emails":           "|".join(emails),
        "social_media":     "|".join(social),

        # Schedule
        "hours_monday":     hours_summary.get("Mon"),
        "hours_tuesday":    hours_summary.get("Tue"),
        "hours_wednesday":  hours_summary.get("Wed"),
        "hours_thursday":   hours_summary.get("Thu"),
        "hours_friday":     hours_summary.get("Fri"),
        "hours_saturday":   hours_summary.get("Sat"),
        "hours_sunday":     hours_summary.get("Sun"),

        # Meta
        "description":      item.get("description"),
        "is_verified":      item.get("is_verified"),
        "photo_count":      photo_count,
        "collected_at":     datetime.utcnow().isoformat(),
    }


def scrape_2gis():
    print("\n=== 2GIS SCRAPER ===")
    results = {}  # keyed by 2gis id to deduplicate

    for city in KG_CITIES:
        for query in SEARCH_QUERIES:
            print(f"  [{city['name']}] query='{query}'")
            page = 1
            while True:
                data  = fetch_2gis_page(query, city["location"], city["radius"], page)
                items = data.get("result", {}).get("items", [])
                total = data.get("result", {}).get("total", 0)

                if not items:
                    break

                for item in items:
                    pid = item.get("id")
                    if pid and pid not in results:
                        results[pid] = parse_2gis_item(item, city["name"], query)

                print(f"    page {page} → {len(items)} items (total reported: {total}, unique so far: {len(results)})")

                # Stop if we've fetched all available results
                if len(items) < 50 or page * 50 >= total:
                    break
                page += 1
                time.sleep(0.3)  # be polite

    return list(results.values())


# ─── GOOGLE PLACES SCRAPER ────────────────────────────────────────────────────

GOOGLE_NEARBY_URL  = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
GOOGLE_DETAILS_URL = "https://maps.googleapis.com/maps/api/place/details/json"

GOOGLE_DETAIL_FIELDS = ",".join([
    "place_id", "name", "formatted_address", "geometry",
    "rating", "user_ratings_total", "price_level",
    "opening_hours", "website", "formatted_phone_number",
    "international_phone_number", "types", "reviews",
    "editorial_summary", "business_status",
    "wheelchair_accessible_entrance", "serves_beer",
    "serves_breakfast", "serves_brunch", "serves_lunch",
    "serves_dinner", "serves_wine", "takeout", "delivery",
    "dine_in", "reservable", "curbside_pickup",
])

GOOGLE_KEYWORDS = ["coffee","кофейня", "кофе", "coffee shop", ]


def fetch_google_nearby(lat, lon, radius, keyword, page_token=None):
    params = {
        "location": f"{lat},{lon}",
        "radius": radius,
        "type": "cafe",
        "keyword": keyword,
        "key": GOOGLE_API_KEY,
    }
    if page_token:
        params = {"pagetoken": page_token, "key": GOOGLE_API_KEY}
    try:
        r = requests.get(GOOGLE_NEARBY_URL, params=params, timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"    [Google Nearby] Error: {e}")
        return {}


def fetch_google_details(place_id):
    params = {
        "place_id": place_id,
        "fields": GOOGLE_DETAIL_FIELDS,
        "language": "ru",
        "key": GOOGLE_API_KEY,
    }
    try:
        r = requests.get(GOOGLE_DETAILS_URL, params=params, timeout=15)
        r.raise_for_status()
        return r.json().get("result", {})
    except Exception as e:
        print(f"    [Google Details] Error {place_id}: {e}")
        return {}


def parse_google_item(detail, city, keyword):
    geo   = detail.get("geometry", {}).get("location", {})
    hours = detail.get("opening_hours", {})
    reviews = detail.get("reviews", [])

    # Flatten reviews into one text blob for NLP training
    review_texts = " ||| ".join([
        f"{rv.get('author_name','?')} ({rv.get('rating','?')}★): {rv.get('text','')}"
        for rv in reviews
    ])

    # Opening hours as plain text
    weekday_text = " | ".join(hours.get("weekday_text", []))

    types = detail.get("types", [])

    return {
        "source":           "google",
        "city":             city,
        "search_query":     keyword,
        "place_id_google":  detail.get("place_id"),
        "name":             detail.get("name"),
        "address":          detail.get("formatted_address"),
        "lat":              geo.get("lat"),
        "lon":              geo.get("lng"),

        # Ratings
        "rating":           detail.get("rating"),
        "reviews_count":    detail.get("user_ratings_total"),
        "price_level":      detail.get("price_level"),   # 0-4

        # Hours
        "open_now":         hours.get("open_now"),
        "hours_text":       weekday_text,

        # Contact
        "phone":            detail.get("formatted_phone_number"),
        "phone_intl":       detail.get("international_phone_number"),
        "website":          detail.get("website"),

        # Place features (great for training)
        "business_status":  detail.get("business_status"),
        "types":            "|".join(types),
        "description":      detail.get("editorial_summary", {}).get("overview"),
        "wheelchair":       detail.get("wheelchair_accessible_entrance"),
        "serves_breakfast": detail.get("serves_breakfast"),
        "serves_brunch":    detail.get("serves_brunch"),
        "serves_lunch":     detail.get("serves_lunch"),
        "serves_dinner":    detail.get("serves_dinner"),
        "serves_beer":      detail.get("serves_beer"),
        "serves_wine":      detail.get("serves_wine"),
        "takeout":          detail.get("takeout"),
        "delivery":         detail.get("delivery"),
        "dine_in":          detail.get("dine_in"),
        "reservable":       detail.get("reservable"),
        "curbside_pickup":  detail.get("curbside_pickup"),

        # Review texts (NLP gold)
        "review_texts":     review_texts,

        "collected_at":     datetime.utcnow().isoformat(),
    }


def scrape_google():
    print("\n=== GOOGLE PLACES SCRAPER ===")
    results = {}  # keyed by place_id

    for city in KG_CITIES:
        lon, lat = city["location"].split(",")
        for keyword in GOOGLE_KEYWORDS:
            print(f"  [{city['name']}] keyword='{keyword}'")
            page_token = None
            page = 1
            while True:
                data = fetch_google_nearby(lat, lon, city["radius"], keyword, page_token)
                places = data.get("results", [])

                for p in places:
                    pid = p.get("place_id")
                    if pid and pid not in results:
                        time.sleep(0.1)
                        detail = fetch_google_details(pid)
                        if detail:
                            results[pid] = parse_google_item(detail, city["name"], keyword)

                print(f"    page {page} → {len(places)} places (unique so far: {len(results)})")

                page_token = data.get("next_page_token")
                if not page_token:
                    break
                page += 1
                time.sleep(2.5)  # Google requires a short wait before using next_page_token

    return list(results.values())


# ─── MERGE & SAVE ─────────────────────────────────────────────────────────────

# All fields across both sources
ALL_FIELDS = [
    "source", "city", "search_query",
    "place_id_2gis", "place_id_google",
    "name", "name_ru", "name_ex", "org_name",
    "address", "full_address", "lat", "lon",
    "rating", "reviews_count", "reviews_with_stars",
    "rating_food", "rating_service", "rating_interior", "rating_cleanliness",
    "price_level",
    "rubrics", "rubric_ids", "types",
    "phones", "phone", "phone_intl", "websites", "website", "emails", "social_media",
    "hours_monday", "hours_tuesday", "hours_wednesday", "hours_thursday",
    "hours_friday", "hours_saturday", "hours_sunday",
    "open_now", "hours_text",
    "description",
    "is_verified", "business_status",
    "wheelchair", "serves_breakfast", "serves_brunch", "serves_lunch",
    "serves_dinner", "serves_beer", "serves_wine",
    "takeout", "delivery", "dine_in", "reservable", "curbside_pickup",
    "photo_count",
    "review_texts",
    "collected_at",
]


def save_results(all_rows):
    # CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ALL_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\n✓ CSV saved → {OUTPUT_CSV}  ({len(all_rows)} rows)")

    # JSON (preserves types and is easier for loading into training pipelines)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=2)
    print(f"✓ JSON saved → {OUTPUT_JSON}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    all_rows = []

    # 2GIS — always works with your existing key
    rows_2gis = scrape_2gis()
    all_rows.extend(rows_2gis)
    print(f"\n2GIS total unique places: {len(rows_2gis)}")

    # Google Places — only runs if you've set a real key
    if GOOGLE_API_KEY != "YOUR_GOOGLE_API_KEY":
        rows_google = scrape_google()
        all_rows.extend(rows_google)
        print(f"Google total unique places: {len(rows_google)}")
    else:
        print("\n[!] Skipping Google Places — set GOOGLE_API_KEY to enable it.")

    save_results(all_rows)
    print(f"\nDone! Total records collected: {len(all_rows)}")