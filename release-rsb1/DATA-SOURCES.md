# Data sources

The archive contains the frozen derived numerical splits, together with preparation and attribution records. Digits uses 3,055 training images, 768 public validation images and 1,797 official writer-disjoint test images. Spambase uses 2,732 training messages, 715 public messages and 757 hidden messages after duplicate handling. The training loader resamples real rows; public and hidden scores evaluate each split row once.

- Original [UCI digits archive](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip), SHA-256 `0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0`.
- Original [UCI Spambase archive](https://archive.ics.uci.edu/static/public/94/spambase.zip), SHA-256 `813ac1df8effac70463c09c9c4b11e8803eefcab54771af66150852bcdcd1636`.

To regenerate the real splits, save the downloads as optdigits.zip and spambase.zip in one directory, then run `python registered_code/prepare_data.py ARCHIVE_DIRECTORY OUTPUT_DIRECTORY`. [Dataset attribution and license](registered_code/data/ATTRIBUTION.md)
