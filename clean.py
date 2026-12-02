#!/usr/bin/env python3

import csv
from shapely.geometry import Point
import geopandas as gp

# Any column not listed will not be included in the output csv
columns = [
	"neighbourhood_group",
	"room_type",
	"price",
	"minimum_nights",
	"number_of_reviews",
]

# Coordinates aren't written to the output, since neighbourhood group
# now gives the location, but they're still used to clean: to check each
# listing is in Seattle, and to tell listings apart when finding
# duplicates. Without them, two different listings that happen to share
# a neighbourhood group, room type, price and minimum nights would look
# like one listing differing by one column, and both would be removed
compared = ["latitude", "longitude", *columns]

# Define boundary of seattle
seattle = gp.read_file("data/seattle.geojson")
seattle = seattle.to_crs("EPSG:4326")
seattle_boundary = seattle.geometry.union_all()

seen_rows = []

# Find rows differing by 0 or 1 column
def find_unique_rows(rows):
	conflicts = set()

	for i, a in enumerate(rows):
		for b in rows[i + 1:]:
			diff = [c for c in compared if a[c] != b[c]]

			if len(diff) <= 1:
				conflicts.add(tuple(a[c] for c in compared))
				conflicts.add(tuple(b[c] for c in compared))
				print(f"Conflict at Coordinates: {a['latitude']}, {a['longitude']}")
				print(f"	Differing columns: {[(c, a[c], b[c]) for c in diff]}")
				print()

	return [r for r in rows if tuple(r[c] for c in compared) not in conflicts]

# Clean the data, write to data/listings_clean.csv
with open("data/listings.csv", "r", newline="", encoding="utf-8") as infile:
	reader = csv.DictReader(infile)
	seen = set()

	with open("data/listings_clean.csv", "w", newline="", encoding="utf-8") as outfile:
		writer = csv.DictWriter(outfile, fieldnames=columns)
		writer.writeheader()
		filtered_rows = [
			row for row in reader

			# Keep any rows that have NO empty values
			if all(row[col] and row[col].strip() for col in compared)

			# Keep any coordinates greater than 0.001 precision - This precision "Same Street"
			and len(row["latitude"].split(".")[-1]) >= 3
			and len(row["longitude"].split(".")[-1]) >= 3

			# Remove any coordinates not in Seattle
			# (Nothing removed using this filter, leaving it in for now though)
			and seattle_boundary.covers(
				Point(float(row["longitude"]), float(row["latitude"]))
			)
		]

		# Sort and keep all unique rows
		unique_rows = find_unique_rows(filtered_rows)

		# Write to the file
		writer.writerows(
			{col: row[col] for col in columns}
			for row in unique_rows
		)
