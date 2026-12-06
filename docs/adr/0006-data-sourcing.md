# Footage sourcing: consented and Creative Commons for training, public videos for evaluation only

Models are trained only on footage that is self-recorded, contributed with written consent, licensed CC BY, or used with the uploader's explicit permission. Other public videos, such as amateur club matches on YouTube, may be used locally to evaluate Court Lock and Rally detection on courts the models have never seen, but they are never trained on and never redistributed: the public dataset lists only video IDs, timestamps and our labels. Pro broadcast footage is not used for training. Weights trained on footage cannot be untrained, and they ship inside a free App Store app, so a later copyright claim would force a full retrain or a takedown.

## Considered Options

- Train on any public squash video: the most court variety, but it carries the most legal risk, and pro broadcasts are the wrong domain (show courts and TV cameras).
- No scraped footage at all (the earlier rule): safe, but it leaves too few distinct courts to measure generalisation.
