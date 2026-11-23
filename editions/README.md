# Editions

This public project builds the **Free edition** (`editions/free/`): no tunnel, no keys. Each church connects its
own free Cloudflare address with the step-by-step guide in [free/CLOUDFLARE_SETUP.md](free/CLOUDFLARE_SETUP.md).

`edition.json` holds only the edition's name and first-start defaults. A church that builds its own edition adds a
folder `editions/<name>/` with an `edition.json`; tunnel tokens, keys and Bible files are never put in git.
