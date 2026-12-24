# Long-Wait Pets: build plan for PetFinder.my AI Fur Good

**Deadline:** Feb 28, 2027, 11:59 PM UTC (11:59 PM London). **Target submit date:** Feb 25, so there are 3 spare days.
**Blind Desk (BNB) comes first:** it's due Jan 15. Before then, this entry needs at most one 30-minute session.

## What we're building

1. **Kaggle notebook** (`notebook/long_wait_pets.ipynb`). It trains a model on the contest's adoption data that predicts which pets will wait 100+ days. It tests the model honestly and exports the website's data.
2. **Website** (`web/`). Plain HTML, CSS and JavaScript with no build step and no server:
   - **Sponsor page:** the 60 pets the model ranks most likely to wait longest, with the reasons in plain words, a goal bar, and a sponsor checkout (simulated).
   - **Rescuer tool:** a small model runs in the visitor's browser. It scores a listing before it's posted and shows which changes cut the risk most (more photos, a longer description, vaccination and so on).
   - **How it works:** the test results, calibration chart, fairness checks and running cost, read from `metrics.json`.
   - **My sponsorships:** saved in the browser only.
3. **Write-up** (`WRITEUP.md`), **video script** (`VIDEO-SCRIPT.md`) and **Claude Code prompt** (`CLAUDE-CODE-PROMPT.md`).

## How it scores against the judging

| Criterion | Weight | What earns it |
|---|---|---|
| Data science and modelling | 30% | Cross-validation grouped by rescuer (no rescuer appears in both train and test). Two baselines. Calibration chart. Separate scores for dogs, cats and age groups. Out-of-fold scores shown on the page. A measured comparison showing how much a careless split would overstate the score. |
| Fundraising potential | 30% | Donors sponsor a named pet, one-off or monthly. The money goes where it matters most (the pets least likely to be adopted soon). Rescuers pay nothing. The rescuer tool also helps adoptions directly. |
| Function and ease of use | 20% | One page, works on a phone, two taps to sponsor, a live rescuer tool. |
| Running cost | 10% | $0 hosting. Scores are worked out once in the notebook, and the browser model runs on the visitor's device. Also aims at the $5k award for the cheapest app to run. |
| Write-up and video | 10% | A short, clear video that opens on a pet, not on a slide. |

## Why the testing is strong (the 30%)

- **Target:** `AdoptionSpeed == 4` (not adopted after 100 days). The notebook also reports the full 0-4 scale (quadratic weighted kappa) for comparison with earlier PetFinder work.
- **Grouped split:** many rescuers post dozens of near-identical listings. If the same rescuer sits in both the training and the test data, the model learns the rescuer rather than the pet. `StratifiedGroupKFold` on `RescuerID` stops that. The notebook also runs the careless split and prints the gap, which shows judges we thought about it.
- **Everything fit inside each fold:** text features, scaling and models are all fit on the training part only.
- **Metrics that match the use:** the page features the top-ranked pets, so the main business metric is *precision in the top 10%* (how many of the featured pets really waited 100+ days) against the base rate. ROC-AUC, average precision and Brier score sit beside it.
- **Baselines:** a prior-rate baseline and the small browser model, so the main model's gain is visible.
- **Calibration:** when the model says 60%, about 60% should really wait. The chart is on the page.
- **Fairness slices:** AUC for dogs and cats and for four age groups.
- **Honest display:** the risk shown on each card is the out-of-fold prediction, from a model that never saw that pet's outcome.
- **Privacy:** phone numbers, emails and links are removed from descriptions before export, and rescuer IDs never leave the notebook.

## Hosting (near zero)

- **Cloudflare Pages, free plan:** static files with no bandwidth charge, deployed with one `wrangler` command. You already use pages.dev.
- No database, no server code and no paid AI calls. The whole site is about 40 KB of code plus about 2-3 MB of small photos, which load only as you scroll.
- Optional later step, not needed to submit: shared sponsor totals with a Pages Function and KV storage, which also have free allowances.

## Timeline

| Dates | What | Who | Time |
|---|---|---|---|
| Now to Jan 15 | Blind Desk first. If you have 30 minutes: join the contest, upload the notebook, press Run All, and send me the summary lines it prints. | You | 30 min, optional |
| Jan 16-19 | Run the notebook on the real data. I check the numbers and tune it if anything looks off. | You run it, I fix it | 1 hour |
| Jan 20-26 | Set up the site with Claude Code, put the real data in, and deploy to pages.dev. Check it on your phone. | You plus Claude Code | 1-2 hours |
| Jan 27-Feb 6 | Fill in the real numbers in the write-up. Take screenshots and make the cover image. | You, I can help | 1-2 hours |
| Feb 7-14 | Record the screen, add the AI voice, and upload to YouTube. | You | 2-3 hours |
| Feb 15-21 | Full dry run: does the notebook run from a fresh copy, is the live link up, is everything under the word limit? Make the notebook public. | You | 1 hour |
| Feb 22-25 | Submit the Kaggle Writeup with all links. | You | 30 min |

## What to check once the notebook runs on Kaggle

The notebook was tested on made-up data with the same columns, because the real data needs a Kaggle sign-in. On the real data, check these lines in the output:

1. **"Missing expected columns: none".** If anything is listed, send me the lines it printed.
2. **The share of long-wait pets** should be roughly a quarter or more. If it's near 0% or 100%, the wrong table was picked.
3. **"Pets with at least one photo file"** should be in the thousands. If it's 0, the photos use a different naming scheme: send me one photo's file path.
4. **The grouped AUC.** Somewhere around 0.7-0.8 is normal for this kind of data. Above 0.9 likely means something is leaking: tell me before using it.
5. **The naive vs grouped gap** should be positive. That gap is a selling point in the write-up.
6. **Look at the 60 exported photos** in `photos/` before deploying. Some listing photos have phone numbers or people in them. Remove any like that and delete that pet from `data/pets.json` (Claude Code can do it).
7. **The data's licence.** Before you publish photos on a public site, check the Data tab and the rules for what you may do with the images.
