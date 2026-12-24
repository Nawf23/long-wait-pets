# Long-Wait Pets: sponsor the pets most likely to wait for a home

**Live demo:** https://long-wait-pets.pages.dev · **Video:** https://youtu.be/INxQcmTsvKQ · **Notebook:** https://www.kaggle.com/code/victornawf/long-wait-pets-predict-and-sponsor-long-stay-pets · **Code:** https://github.com/Nawf23/long-wait-pets

## The problem

In the contest data, about half of pets find a home within a month, but 28% wait more than 100 days. Every extra week means more food, care and space for their rescuers. Donations don't naturally reach the neediest: across eight studies, donors often chose beautiful recipients over needier ones, especially when deciding on instinct ([Cryder, Botti and Simonyan, 2017](https://doi.org/10.1509/jmr.14.0658)). When they stopped to think, they leaned toward need. That's why every pet here comes with its wait risk and the reasons behind it.

## The idea

Predict, on the day a pet is listed, how likely it is to wait 100+ days. Then put those pets in front of donors and let people **sponsor a specific pet** while it waits. A sponsorship pays for that pet's vaccines, food and boosted placement on the adoption site, and the donor follows the pet until it's adopted.

The same model helps before a listing goes live. A **rescuer tool** scores a draft listing in the browser and shows which changes cut the predicted wait most, such as more photos, a longer description or a name.

## What the app does

1. **Sponsor page:** 58 of the 60 pets the model ranks most likely to wait longest (two were removed in a manual check). Each card shows a photo, age, location, a wait-risk badge, the top reasons in plain words ("Older age · Few photos · Listing description") and a progress bar toward a goal (RM 90 for cats, RM 120 for dogs, about three months of care).
2. **Sponsor checkout:** a one-off or monthly amount, with an optional name shown to the rescuer. The donor gets a receipt and the pet's bar moves. Payments are simulated in this demo, and every payment goes through one `PaymentProvider.charge()` hook (below).
3. **Rescuer tool:** a form with the fields a rescuer already fills in. The risk updates as you type, with the top four changes ranked by how many points they cut. It doesn't rank vaccinating, deworming or neutering: they are always worth doing for the pet's health, but this data shows patterns, not what causes a shorter wait.
4. **How it works:** the test results, the calibration chart, the fairness checks and the running cost, all read live from the notebook's `metrics.json`, so the page and the write-up can't drift apart.

## Data science and testing

**Data.** The contest's Adoption Prediction table: 14,993 past listings from 5,595 rescuers, with `AdoptionSpeed` from 0 (same day) to 4 (not adopted after 100 days). The target is `AdoptionSpeed == 4`. We also report the full 0-4 scale.

**Features, known on listing day only.** Species, age, breed (and whether it's mixed), gender, colours, size, fur, vaccination, deworming, neutering, health, quantity, fee, state, photo and video counts, description length, whether the pet has a name, the rescuer's number of listings, sentiment scores where provided, and 16 text components from the description (TF-IDF plus truncated SVD).

**Models.** The main model is LightGBM, with fixed settings (no tuning against the test folds). The browser model is a logistic regression on 16 form fields, exported as plain numbers to `model.json` and re-implemented in about 15 lines of JavaScript. The notebook asserts that Python and the exported numbers give the same answer.

**Validation, built to not fool ourselves.**
- **5-fold cross-validation grouped by rescuer** (`StratifiedGroupKFold` on `RescuerID`, stratified on adoption speed). Many rescuers post dozens of similar listings. If one rescuer sits in both train and test, the model learns the rescuer rather than the pet. A careless split scores 0.822 AUC, against 0.761 with grouping. We report the grouped number.
- **Everything fit inside each fold:** text vectoriser, SVD, scaling and models.
- **Baselines:** a prior-rate baseline (AUC 0.5) and the browser model.
- **Calibration:** out-of-fold reliability chart, on the live page.
- **Fairness slices:** AUC for dogs and cats and for four age groups.
- **The shown risk is out-of-fold:** no pet on the page is scored by a model that saw its own outcome.

**Results (mean ± standard deviation over 5 grouped folds):**

| Model | ROC-AUC | Precision in top 10% | Brier |
|---|---|---|---|
| Prior baseline | 0.500 | 31.0% | 0.2027 |
| Browser model (logistic regression) | 0.699 ± 0.020 | 53.9% | 0.1829 |
| Main model (LightGBM) | 0.761 ± 0.007 | 67.2% | 0.1672 |

The number that matters for fundraising is precision in the top 10%: of the pets we would feature, 67% really waited 100+ days, against 28% overall, a **2.4× lift** over picking at random. On the 0-4 scale, quadratic weighted kappa is 0.382 ± 0.017. By group: AUC is 0.755 for dogs and 0.769 for cats, and between 0.710 and 0.757 across four age groups, so no group is left behind. The main drivers are the description text, how many pets the rescuer lists, age, breed, and vaccination and neutering status.

**Limits.** The data is historical, so in production PetFinder.my would score new listings as they're posted. Photos are used only for display, not as model input, which keeps the app cheap. Photo quality is the obvious next feature.

## Who pays, and fundraising potential

- **Donors pay.** They make one-off or monthly sponsorships of a named pet. Rescuers and adopters pay nothing.
- **Why the page should work:** people give slightly more to one identified individual than to anonymous ones, though the average effect is small ([Lee and Feeley, 2016](https://doi.org/10.1080/15534510.2016.1216891), 41 studies). Giving also rose as campaigns neared their goals ([Cryder, Loewenstein and Seltman, 2013](https://www.cmu.edu/dietrich/sds/docs/loewenstein/GoalGradient.pdf)), though [newer work](https://escholarship.org/content/qt77t0t495/qt77t0t495.pdf) disputes that. So each pet has a name, a photo and a small goal, and we'd A/B test the goal bar at launch.
- **What happens on adoption (planned for production):** the sponsor is told, and any unspent balance moves to the next long-wait pet from the same rescuer.
- **PetFinder.my's role:** it would host the page and pay rescuers out monthly. The model and the page need no staff time once they're running.

**Expected funds (an estimate, not a result):** 1.6% of visitors to nonprofit websites donated in 2025 ([M+R Benchmarks 2026](https://www.nonprofitpro.com/article/mr-benchmarks-2026-what-online-giving-growth-means-for-your-donor-file/), 180 nonprofits). At that rate and our default RM 25 gift, 1,000 visitors raise **RM 400** against **$0** of hosting, enough to fund four cats' goals. At a quarter of that rate, it's RM 100, which still funds one. Malaysian rates may differ, so a pilot should measure this first.

## Running cost per 1,000 users

- **Hosting:** static files on the Cloudflare Pages free plan, with no bandwidth charge. That's **$0.00 per 1,000 users**.
- **Page weight:** about 0.5 MB per visit, and photos load only as you scroll.
- **Model cost:** the main model runs once in the notebook (a few minutes on Kaggle's free CPU). The browser model runs on the visitor's own device, so there are no servers and no paid AI calls.
- **Real payments later:** each payment would carry the chosen gateway's own fee, taken from the donation, not from hosting. That's the only cost that grows with users, and it grows only when money comes in.

## Simulated payment hooks

All money goes through one function, `PaymentProvider.charge({ amount, petId, recurring })`, which returns `{ ok, ref }`. The demo uses a `SimulatedProvider` that waits a moment and returns a reference, and no card is asked for. To go live, swap in a provider that calls a small server function (for example a Cloudflare Pages Function) to create a checkout session with the shelter's gateway and confirm it. The rest of the app doesn't change. Sponsorships in the demo are kept in the visitor's browser.

## Responsible design

- Phone numbers, emails and links are removed from descriptions before export, and rescuer IDs never leave the notebook.
- The page never says a pet is "unadoptable". It shows a wait risk and the fixable reasons.
- The rescuer tool runs entirely in the browser, and nothing typed is sent anywhere.

## Safeguards against bots and abuse

- **Little to steal:** there are no accounts. The only personal detail stored is an optional first name, kept in the visitor's own browser.
- **Payments:** in production, the payment endpoint would sit behind a bot check (Cloudflare Turnstile) and per-visitor rate limits, with the gateway's own fraud checks on top.
- **No server to flood:** the rescuer tool runs in the visitor's browser, so using it heavily puts no load on a server.
- **No user content:** visitors can't post or edit listings, so there's no route for spam or fake pets.

## AI tools used

The code, notebook and this write-up were drafted with Claude (Anthropic) and Claude Code, and the demo video was edited with Claude, with a voiceover from Google AI Studio. I reviewed, ran and tested every part. The contest allows AI coding tools.

Pet listings and photos are from PetFinder.my's starter datasets.
