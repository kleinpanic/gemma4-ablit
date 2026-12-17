# Changelog

## 1.1.0

- New 26B-A4B in both formats. The first NVFP4 could answer harmful prompts with gibberish
  when thinking was on. The edit now covers layers 6 to 24, and attention and the shared MLP
  stay in BF16. The broken NVFP4 has been removed from Hugging Face.
- Thinking mode is now part of every release test, on Google's original, BF16 and NVFP4. A
  model that breaks there cannot be published.
- Fixed: edit strength was ignored for the 26B's experts.
- A narrower layer range reuses finished calibration.

## 1.0.1

- Adds `check`: tests published NVFP4 models with thinking on and with images.
- Adds `pages`: refreshes every published model page without touching weights.
- Known issue: the 26B-A4B NVFP4 can return gibberish on some harmful prompts when thinking
  is on. Thinking off is not affected.
- README opens with the models and their scores. New screenshots.

## 1.0.0

- First release: `full`, `evaluate`, `requantize`, `refine`, `publish` and `monitor` for
  E2B, E4B, 12B, 26B-A4B and 31B.
