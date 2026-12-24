<img src="assets/icon.svg" width="64" height="64" alt="">

# Learning

My working notes: things I am reading, learning, and building.

**Read it at [dkritarth.com/learning](https://dkritarth.com/learning/).** The pages work on a phone and need no JavaScript.

## Topics

| Topic | What is in it |
|---|---|
| [Portfolio theory and robustness](notes/portfolio-theory/README.md) | Notes on six papers, from Markowitz to robust optimization, and a tour of five open-source libraries |

## Add something

Each folder in `notes/` is a topic. To start one, make a folder with a `manifest.json` and any number of Markdown files:

```json
{ "title": "My topic", "description": "One or two sentences for the home page." }
```

Every Markdown file needs a `# Title` on its own line. Math goes between dollar signs. Then rebuild the site, check it, and push. This needs Node.js and Python 3.8 or later.

```sh
npm --prefix scripts ci
npm --prefix scripts run build
python3 scripts/check_site.py
```

## What is where

| Path | Contents |
|---|---|
| `notes/` | The notes, one folder per topic. Edit these. |
| `docs/` | The website, generated from `notes/`. Do not edit by hand. |
| `scripts/` | The fetch, build, and check scripts. |
| `papers/`, `code/` | PDFs and clones of other people's work. They are not in this repository. `python3 scripts/fetch.py` downloads them (about 400 MB). |
