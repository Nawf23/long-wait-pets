# Demo video script: Long-Wait Pets (2:45, under the 3:00 limit)

**Format:** a screen recording of the live site plus an AI voiceover (or silent, with your own CapCut subtitles). No face and no own voice.
**On-screen text:** none except the few key numbers marked **[NUMBER ON SCREEN]**, since you add subtitles yourself.
**Why the first 15 seconds matter:** judges watch every video first and keep the top 100, so open on a pet, not on a title slide.
**Voice pace:** about 145 words a minute. The voiceover below is about 390 words.
**Recording tips:** use QuickTime (File > New Screen Recording) at 1440×900 or 1920×1080 with the browser zoomed to 110%. Hide bookmarks. Clear "My sponsorships" before you record. For the phone shot, use Safari's responsive mode or record your iPhone screen.

| Time | Shot (what's on screen) | Voiceover |
|---|---|---|
| 0:00-0:12 | Close-up of one long-wait pet card: photo, the "Very high wait risk" badge, the reasons line. Slow zoom. | "This cat has been waiting for a home. Our model says there's a high chance it will still be waiting in a hundred days. Most donors would never see it." |
| 0:12-0:28 | Scroll the hero and the grid of pets. | "On PetFinder.my most pets are adopted within a month, but 28% wait more than a hundred days, and they cost rescuers the most. Long-Wait Pets predicts who those pets are on the day they're listed, so donors can support them while they wait." |
| 0:28-0:55 | Click Cats, pick a state, sort by "Furthest from goal". Open a pet. Hover over the reasons box. | "Every pet on this page was picked by the model. Each card says, in plain words, what's slowing adoption, like age, few photos or a short description. Each pet has a goal that covers about three months of vaccines, food and extra promotion." |
| 0:55-1:15 | Pick RM 25, tick monthly, type a first name, press Sponsor. The receipt appears. Close it and show the bar and totals moving. | "Sponsoring takes two taps: an amount, one-off or monthly, until the pet is adopted. In this demo the payment is simulated, but it all goes through one payment hook that a real gateway can replace." |
| 1:15-1:45 | Scroll to "For rescuers". Type a short description, set photos to 1, and watch the risk. Then raise photos to 6 and lengthen the description: the gauge moves and the tips reorder. | "The same model helps rescuers before they post. This small version runs entirely in your browser, so nothing is sent anywhere and it costs nothing to run. Add photos, write more about the pet's personality, and the predicted wait drops. The best fixes are ranked." |
| 1:45-2:20 | Scroll to "How the model was built and tested". Pause on the metric cards, then the calibration chart and the dogs and cats table. **[NUMBER ON SCREEN: AUC and the top-10% precision vs base rate]** | "We tested it honestly. Many rescuers post dozens of similar listings, so every test fold holds out whole rescuers the model has never seen. A careless split would have overstated the score, and we report the honest number. Of the pets we'd feature, 67% really waited over a hundred days, against 28% overall. The probabilities are calibrated, and we check dogs, cats and every age group separately." |
| 2:20-2:35 | The "What it costs to run" panel, then the site on a phone screen. **[NUMBER ON SCREEN: $0 per 1,000 visitors]** | "Running cost: zero. It's static files on a free host, the scores are computed once in a Kaggle notebook, and the browser does the rest." |
| 2:35-2:45 | Back to the first pet's card, with the bar now part-filled. | "Long-Wait Pets. Help the pets who wait the longest." |

## Shot list to capture (so you can record once and cut)

1. Grid, slow scroll (15 s)
2. Close-up on one card (10 s)
3. Filters and sort (10 s)
4. Pet dialog, then the sponsor flow and receipt (25 s)
5. Rescuer tool, two passes (30 s)
6. "How it works": cards, chart and table (30 s)
7. Cost panel (5 s)
8. Phone view (10 s)

## AI voice

Any natural English text-to-speech voice is fine (CapCut's built-in voices work). Paste one table row at a time so the pauses line up with the cuts. Fill 67% and 28% from `metrics.json` first.

## Upload

Upload to YouTube. Check the contest rules for whether the video must be public or can be unlisted. Use the title "Long-Wait Pets | PetFinder.my AI Fur Good". Put the live link, notebook link and GitHub link in the description.
