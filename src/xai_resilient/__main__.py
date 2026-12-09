"""Module entry point: `python -m xai_resilient <command>`."""
from __future__ import annotations

import sys

from . import __version__
from . import doctor as _doctor

USAGE = """xai-resilient-client {version}

commands:
  doctor [--json] [--offline] [--no-auth-probe] [--ledger PATH]
      Run nine cheapest-first self-checks and exit 0/1/2.
  version
      Print the installed version.

examples:
  python -m xai_resilient doctor --offline --json
  python -m xai_resilient doctor --no-auth-probe
""".format(version=__version__)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        print(USAGE)
        return 0
    cmd = args[0]
    if cmd == "doctor":
        return _doctor.main(args[1:])
    if cmd == "version":
        print(__version__)
        return 0
    print(f"unknown command: {cmd}\n", file=sys.stderr)
    print(USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
