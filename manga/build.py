"""Build a drawing and its print version in one go, so the two never drift apart:

    python -m manga.build examples/forest_path/panel.py --print 2

Runs the drawing script with a fresh journal (the script must take the journal path as its first argument, as
every example does), and only when it succeeds swaps the new journal in for the old one (page.jsonl and its
page.jsonl.d folder, next to the script). Then, with --print SCALE or --dpi DPI, replays that journal into the
print file. A print is therefore always made from the drawing you just built, never from an older journal, and a
journal is never rewritten under a replay that is still reading it (both happened by hand: a stale print, and a
print that failed halfway).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time


def build(script, journal='page.jsonl', scale=None, dpi=None, fit=None, out='panel_print.png', python=None):
    """Run `script` with a new journal, swap it in, then (scale or dpi) replay it to `out`. Paths for `journal`
    and `out` are relative to the script's folder. Returns the print path, or None when no print was asked."""
    script = os.path.abspath(script)
    here = os.path.dirname(script)
    final = os.path.join(here, journal)
    tmp = final + '.new'
    shutil.rmtree(tmp + '.d', ignore_errors=True)
    t0 = time.time()
    r = subprocess.run([python or sys.executable, script, tmp], cwd=here)
    if r.returncode != 0:
        shutil.rmtree(tmp + '.d', ignore_errors=True)
        if os.path.exists(tmp):
            os.remove(tmp)
        raise SystemExit(f'{os.path.basename(script)} failed (exit {r.returncode}); the old journal is kept')
    old = final + '.old'
    shutil.rmtree(old + '.d', ignore_errors=True)
    if os.path.exists(final + '.d'):
        os.replace(final + '.d', old + '.d')
    os.replace(tmp + '.d', final + '.d')
    os.replace(tmp, final)
    shutil.rmtree(old + '.d', ignore_errors=True)
    print(f'drawing built, journal {journal} swapped in ({time.time() - t0:.0f}s)')
    if scale is None and dpi is None:
        return None
    cmd = [python or sys.executable, '-m', 'manga.replay', final, '--out', os.path.join(here, out)]
    if dpi:
        cmd += ['--dpi', str(dpi)] + (['--fit', fit] if fit else [])
    else:
        cmd += ['--scale', str(scale)]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get('PYTHONPATH', ''))
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise SystemExit('the print replay failed')
    return os.path.join(here, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('script')
    ap.add_argument('--journal', default='page.jsonl', help='journal name next to the script (default page.jsonl)')
    ap.add_argument('--print', dest='scale', type=float, default=None, help='replay at this scale for print')
    ap.add_argument('--dpi', type=float, default=None, help='replay for this printer resolution instead')
    ap.add_argument('--fit', default=None, help='with --dpi: paper to fit (letter, a4, b4, legal)')
    ap.add_argument('--out', default='panel_print.png', help='print file name next to the script')
    a = ap.parse_args()
    build(a.script, a.journal, a.scale, a.dpi, a.fit, a.out)


if __name__ == '__main__':
    main()
