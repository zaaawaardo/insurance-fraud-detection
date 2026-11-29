"""Entry point for the integration dashboard.

Usage:
    python run_app.py
    python run_app.py --port 8001
"""

from integration.server import main


if __name__ == "__main__":
    main()
