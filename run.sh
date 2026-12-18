#/bin/sh
echo "Subject: PYTHON RUN"
uv run --env-file .env main.py config.toml test.toml
echo "DONE"
