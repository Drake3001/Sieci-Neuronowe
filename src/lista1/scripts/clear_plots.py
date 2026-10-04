import subprocess
import sys
from pathlib import Path


def main() -> None:
    ps_script = Path(__file__).resolve().parent / "clear_plots.ps1"
    cmd = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(ps_script),
        *sys.argv[1:],
    ]
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
