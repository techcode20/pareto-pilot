"""Production server entry point for ParetoPilot API.

Run with: pareto-serve  (or python -m pp.server)
"""

import logging
import sys

from pp.api import main

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

if __name__ == "__main__":
    main()
