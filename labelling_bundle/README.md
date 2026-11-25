# Chart text labelling (portable copy)

A self-contained copy of the `label-text` tool (`src/sci_fi_parser/labelling/`), with every
image and prefilled box it needs (~22 MB), so labelling can happen on any computer that
clones this repo. No PaddleOCR, GPU or project install is needed: the prefill was computed
on the main machine, and this folder runs on its own with only OpenCV and NumPy.

The code under `sci_fi_parser/labelling/` is a copy of the source as of 2026-11-25; if the
tool or the queues change, rebuild this folder.

## Run

    git clone -b text-detector git@github.com:Sci-Fi-Parser/Sci-Fi-Parser.git
    cd Sci-Fi-Parser/labelling_bundle

Needs [uv](https://docs.astral.sh/uv/) (it installs Python, OpenCV and NumPy on first run):

    ./label.sh          # training queue, 320 charts
    ./label.sh eval     # eval queue (8 of its fund charts have no prefill and will error)

Open http://127.0.0.1:8765. It resumes at the first chart that isn't done, skipped or unsure.

Without uv: `pip install -r requirements.txt` then
`python -m sci_fi_parser.labelling.server --queue train_data/text_labels/queue_train.json`.

Windows: run the `python -m ...` command above (label.sh is a POSIX shell script).

## Where labels go

`labelling_bundle/train_data/text_labels/charts/<source>/<name>.json`, one file per chart,
written on save. They are tracked by git (this folder's `.gitignore` re-includes `train_data/`).

## Syncing labels between machines

After a session:

    git pull
    git add labelling_bundle/train_data/text_labels/charts
    git commit -m "Labels: <n> charts" && git push

Pull before starting a session on another machine. Don't label on two machines at once:
the same chart saved on both conflicts, and the last save wins.

On the main machine, copy the labels to where the exporter (`build-det-dataset`) reads them:

    rsync -a labelling_bundle/train_data/text_labels/charts/ train_data/text_labels/charts/
