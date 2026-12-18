#/bin/sh
echo "Subject: PYTHON RUN"
uv tool run ---env-file .env -from traceml-ai traceml main.py config.toml test.toml
echo "DONE"
