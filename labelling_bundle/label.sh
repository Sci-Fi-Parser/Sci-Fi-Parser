#!/usr/bin/env sh
# Start the labelling tool: ./label.sh  (or ./label.sh eval for the eval queue)
cd "$(dirname "$0")"
QUEUE=train_data/text_labels/queue_${1:-train}.json
uv run --no-project --with-requirements requirements.txt python -m sci_fi_parser.labelling.server --queue "$QUEUE"
