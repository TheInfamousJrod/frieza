"""Allow running Frieza via `python -m frieza`."""
from frieza.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
