# Long-Wait Pets

Long-Wait Pets predicts which pets are likely to wait more than 100 days for a home, and lets people sponsor one while it waits. It also gives rescuers a tool that checks a listing before they post it. It was built for the PetFinder.my AI Fur Good hackathon on Kaggle.

**Live site:** https://long-wait-pets.pages.dev

**Payments are simulated.** No card is asked for and no money moves.

## What's in this repo

| Path | What it is |
|---|---|
| `web/` | The website: plain HTML, CSS and JavaScript, with no build step |
| `web/data/model.json` | The small model that runs in the visitor's browser |
| `web/data/metrics.json` | The test results shown on the site |
| `notebook/` | The Kaggle notebook that trains and tests the models, plus the same code as a `.py` file |
| `charts/` | Charts made by the notebook |

The pet listings (`web/data/pets.json`) and photos (`web/photos/`) aren't in this repo, because they come from the contest's data.

## Run it locally

1. Run the notebook on Kaggle with the contest data attached and `EXPORT_PETS = True` in the first code cell. It writes `site_export.zip`.
2. Unzip it, then copy `data/pets.json` into `web/data/` and the `photos` folder into `web/`.
3. From the project folder, start a local server:

   ```
   python3 -m http.server 8787 --directory web
   ```

4. Open http://localhost:8787.

Without step 2, the page opens but can't show any pets, tips or results.

## Credit and licence

Pet listings and photos on the live site are from PetFinder.my's starter datasets (PetFinder.my Adoption Prediction), used with credit for this demo.

The code is under the MIT License (see `LICENSE`). The licence doesn't cover PetFinder.my's data or photos.
