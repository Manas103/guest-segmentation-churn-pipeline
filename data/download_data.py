"""
Downloads the real UCI/public Hotel Booking Demand dataset (Antonio, Almeida
& Nunes, 2019 -- "Hotel booking demand datasets", Data in Brief 22).
119,390 bookings across two hotels (a resort hotel and a city hotel),
2015-2017. This is the same dataset widely used in the "Hotel Booking
Demand" Kaggle competition/notebooks.

Fetched from the TidyTuesday project's public mirror rather than Kaggle's
API, since it doesn't require authentication:
https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11

Run:  python data/download_data.py
"""
import os
import urllib.request

URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv"
OUT_PATH = os.path.join(os.path.dirname(__file__), "hotel_bookings.csv")


def main():
    print(f"Downloading {URL} ...")
    urllib.request.urlretrieve(URL, OUT_PATH)
    size_mb = os.path.getsize(OUT_PATH) / 1e6
    print(f"Saved {size_mb:.1f} MB to {OUT_PATH}")

    with open(OUT_PATH, encoding="utf-8") as f:
        n_lines = sum(1 for _ in f)
    print(f"{n_lines - 1:,} data rows (excluding header)")


if __name__ == "__main__":
    main()
