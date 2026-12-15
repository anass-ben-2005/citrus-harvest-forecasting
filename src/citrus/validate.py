"""Entry point: ``python -m citrus.validate``."""

import sys

from .validation import main

if __name__ == "__main__":
    sys.exit(main())
