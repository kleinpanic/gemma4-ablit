# Changelog

## 1.0.1

- Adds `check`: tests published NVFP4 models with thinking on and with images.
- Adds `pages`: refreshes every published model page without touching weights.
- Known issue: the 26B-A4B NVFP4 can return gibberish on some harmful prompts when thinking
  is on. Thinking off is not affected.
- README opens with the models and their scores. New screenshots.

## 1.0.0

- First release: `full`, `evaluate`, `requantize`, `refine`, `publish` and `monitor` for
  E2B, E4B, 12B, 26B-A4B and 31B.
