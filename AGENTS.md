# Working on this repository

Use main as the reference for data splits, preprocessing and public commands.
Keep experiment-only settings in YAML. Use data/splits for internal evaluation.
Keep train, validation, and test isolated. Treat external datasets as evaluation inputs.

Run python -m pytest -q from the root. CPU CI runs the same test command.
Use small synthetic test fixtures. Keep data, credentials, and checkpoints out of Git.
Follow the repo conventions in the project's skill.md. Use a feature branch and PR.
Only commit or push when requested.
