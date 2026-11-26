"""Launcher script to start the Streamlit frontend application."""

from pathlib import Path
import subprocess
import sys


def main() -> None:
    workspace_root = Path(__file__).resolve().parent.parent
    app_file = workspace_root / "app.py"

    print("=" * 70)
    print("Launching RetinaAI Clinical Screening Dashboard...")
    print(f"Application target: {app_file}")
    print("=" * 70)

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_file),
        "--theme.base",
        "dark",
    ]

    try:
        subprocess.run(cmd, check=True, cwd=str(workspace_root))
    except KeyboardInterrupt:
        print("\nRetinaAI Dashboard stopped.")
    except Exception as e:
        print(f"Failed to launch Streamlit dashboard: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
