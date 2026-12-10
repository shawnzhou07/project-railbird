"""`python -m railbird ...`, the same command line as the `railbird` script.

The installed console script is one `pip install -e .` away from not
existing -- an editable install leaves a .pth and a finder module in
site-packages, and anything that disturbs them (a venv inside an
iCloud-synced folder is the one that bit us) leaves the script on PATH
importing a package Python can no longer see. Run from the repo, this needs
no install at all: the working directory is on sys.path, so the checkout is
the package.
"""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
