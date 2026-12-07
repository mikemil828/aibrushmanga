"""python -m manga [command ...]  -- show active style settings, or run any manga CLI tool."""
import importlib
import json
import os
import runpy
import sys

from . import settings as S
from .pens import PENS

COMMANDS = (
    'animate', 'build', 'checks', 'gallery', 'humanize', 'manner', 'marks',
    'pose', 'printtest', 'quick', 'replay', 'review', 'strokes', 'variants',
)


def show_settings():
    print('settings files, in the order they were laid on:')
    for p in S.files():
        print('  ' + p)
    if not os.path.isfile(S.LOCAL_FILE):
        print(f'  (no {S.LOCAL_FILE} yet: copy the lines you want to change from settings.default.toml into it)')
    print(f'\nlook: {S.look()}   ("manga" or "cel"; set [look] style in settings.local.toml)')
    print('\npens in effect (width and taper in mm):')
    for name, p in PENS.items():
        print(f'  {name:10s} {p.min_mm:.3f}-{p.max_mm:.3f}  taper {p.taper_in_mm:.2f}/{p.taper_out_mm:.2f}')
    print('\nfunction defaults set by the settings:')
    for name in sorted(S._registry):
        sec = {k: v for k, v in S.section(name).items() if not isinstance(v, dict)}
        if sec:
            print(f'  [{name}] ' + json.dumps(sec))


def _usage():
    print('usage: manga [settings | <command> [args...]]\n')
    print('With no command (or `settings`), prints the active style settings.')
    print('Commands:')
    print('  ' + ', '.join(COMMANDS))
    print('\nPass --help after any command for its options (e.g. `manga build --help`).')


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args == ['settings']:
        show_settings()
        return
    cmd = args[0]
    if cmd in ('-h', '--help'):
        _usage()
        return
    if cmd not in COMMANDS:
        print(f'unknown command: {cmd!r}\n', file=sys.stderr)
        _usage()
        raise SystemExit(2)
    old_argv = sys.argv
    sys.argv = [f'manga {cmd}', *args[1:]]
    try:
        mod = importlib.import_module(f'manga.{cmd}')
        entry = getattr(mod, 'main', None)
        if callable(entry):
            entry()
        else:
            runpy.run_module(f'manga.{cmd}', run_name='__main__', alter_sys=False)
    finally:
        sys.argv = old_argv


if __name__ == '__main__':
    main()
