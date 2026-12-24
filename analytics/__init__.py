"""Views and daily statistics for the videos on the channel (raw numbers only).

db.py keeps them, pull.py fetches them once a day with the read-only YouTube
permission, record.py stores at upload time what the job files lose later.
yta.py (watch time, where viewers come from), retention.py (where they leave) and
reach.py (how often videos were shown) go on from there with the analytics
permission; missing.py says in plain words which of it is not there, and why.
"""
