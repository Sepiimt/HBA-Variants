# --- Imports ---
import argparse
from pathlib import Path

# --- Funcs ---
def make_parser(description: str, *, variant_default: str | None = None) -> argparse.ArgumentParser:  # NEW(2): variant_default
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
        required = variant_default is None,  # NEW(2): scripts that pass a default make the flag optional
        default = variant_default,
        help = "Key of an [optimizer.variants.<key>] table in the config, "
               "or 'all' to run every configured variant one after another",
    )
    # --- Return ---
    return parser
