"""PyInstaller entry point: a module-level script that calls `ask`'s main().

PyInstaller freezes a script, not a console-script entry point, so this file
is the one-line script that `[project.scripts] ask` would otherwise generate.
"""

import sys

from ask_py.cli import main

if __name__ == "__main__":
    sys.exit(main())
