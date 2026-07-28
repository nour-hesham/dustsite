# Batch 1 — Run this now

## 1. Setup (2 minutes)

Put this folder somewhere, then from **inside** `DustSite-AI/`:

```bash
pip install -r requirements.txt
```

On Google Colab, put the folder on Drive and run:

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/DustSite-AI
!pip install -q -r requirements.txt
```

## 2. Download the data (10–30 minutes — start it NOW)

```bash
python scripts/01_download_data.py
```

On Colab: `!python scripts/01_download_data.py`

It is safe to re-run — everything caches to `data/raw/`.

## 3. Send me the output

Copy the whole **SANITY CHECKS** block back to me. I need to see:

- the dust / PM table (proves the CAMS global domain worked)
- the rainfall table (this is a finding, not a bug)
- the **annual GHI ranking** — this is the baseline your whole project will challenge

Then I send Batch 2 (HSU + Kimber physics).

## If something breaks

- `HTTP 400` → a variable name is wrong. Send me the full message.
- `dust is near zero everywhere` → the domain fell back to Europe. Tell me.
- `ModuleNotFoundError: src` → you are not running from the project root.
