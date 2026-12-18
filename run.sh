#/bin/sh
echo "Subject: PYTHON RUN"
uv run --env-file .env main.py ./configs/config.toml ./cofigs/test.toml
echo "DONE"
