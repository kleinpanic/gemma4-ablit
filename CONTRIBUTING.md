# Contributing

Bug reports and fixes are welcome.

1. Run `./setup.sh`, then `./.venv/bin/python -m pytest -q`. The tests need no GPU,
   account or token, and never rent anything.
2. Use `./gemma4 --dry-run` to try menu changes. It cannot rent.
3. If you change how weights are edited or rounded, include before and after scores
   from `evaluate`. Tune on prompts outside the release tests.
4. Never add a dependency update that touches weights without those scores. Versions
   are pinned so results can be reproduced.

Please leave tokens, run folders and model files out of issues and commits.
