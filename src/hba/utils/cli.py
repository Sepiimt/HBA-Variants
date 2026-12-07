# --- Imports ---
import argparse
from pathlib import Path

# --- Funcs ---
def make_parser(description: str) -> argparse.ArgumentParser:
    # --- Documentation ---
    """Argument parser shared by every experiment script."""
    # --- Creating Parser ---
    parser = argparse.ArgumentParser(
        description = description,
        formatter_class = argparse.ArgumentDefaultsHelpFormatter,
    )
    # --- Adding Argument ---
    parser.add_argument(
        "config",
        type = Path,
        help = "Path to the TOML configuration file",
    )
    # --- Adding Arguments ---
    parser.add_argument(
        "--variant",
        required = True,
        help = "Key of an [optimizer.variants.<key>] table in the config, "
               "or 'all' to run every configured variant one after another",
    )
    # --- Return ---
    return parser
