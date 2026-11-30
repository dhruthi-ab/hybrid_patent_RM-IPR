# Metadata data directory

Put downloaded authoritative exports here or in another location outside Git.

Recommended layout:

```text
data/
  metadata_raw/
    <unchanged-authoritative-export>.csv
  verified/
    patents_verified.csv
    patents_verified.validation.csv
    patents_verified.manifest.json
```

Never replace the raw file with the normalized file.

The normalized dataset is an analytical derivative. The raw source remains the evidence/provenance anchor.
