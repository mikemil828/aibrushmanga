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
import hashlib
import os
import shutil
import subprocess
import sys
import time


_IMG = ('.png', '.jpg', '.jpeg', '.gif', '.mp4')
_SKIP = ('.jsonl', '.d', '.new', '.old', '.pyc', '.key')


def inputs_hash(script, outputs=()):
    """A hash of everything a build reads: the engine's own sources, the script's folder (scripts, data,
    references, settings), and the manga settings files. Outputs (journals, print file, panel images the script
    writes, review/ folders) are left out so a finished build does not change its own key."""
    root = os.path.dirname(os.path.abspath(__file__))
    here = os.path.dirname(os.path.abspath(script))
    h = hashlib.sha256()
    skip_names = set(outputs) | {'panel.png', 'panel_print.png'}
    paths = []
    for dp, dn, fn in os.walk(root):
        dn[:] = sorted(d for d in dn if d not in ('__pycache__', 'tests', 'examples', 'references'))
        paths += [os.path.join(dp, f) for f in sorted(fn) if f.endswith(('.py', '.toml'))]
    script_abs = os.path.abspath(script)
    for dp, dn, fn in os.walk(here):
        dn[:] = sorted(d for d in dn if d not in ('review', '__pycache__') and not d.endswith('.d'))
        for f in sorted(fn):
            if os.path.join(dp, f) == script_abs:
                paths.append(script_abs)          # the script itself always counts, whatever it is called
                continue
            if f in skip_names or f.endswith(_SKIP) or (f.startswith('panel') and f.endswith(_IMG)):
                continue
            paths.append(os.path.join(dp, f))
    for p in paths:
        h.update(os.path.relpath(p, root).encode())
        with open(p, 'rb') as f:
            h.update(hashlib.sha256(f.read()).digest())
    return h.hexdigest()


def build(script, journal='page.jsonl', scale=None, dpi=None, fit=None, out='panel_print.png', python=None,
          cached=False, bw=False):
    """Run `script` with a new journal, swap it in, then (scale or dpi) replay it to `out`. Paths for `journal`
    and `out` are relative to the script's folder. Returns the print path, or None when no print was asked."""
    script = os.path.abspath(script)
    here = os.path.dirname(script)
    final = os.path.join(here, journal)
    stamp = final + '.key'
    key = inputs_hash(script, (journal, out)) if cached else None
    want_print = scale is not None or dpi is not None
    pstamp = final + '.print.key'
    pkey = hashlib.sha256(repr((key, scale, dpi, fit, bw, out)).encode()).hexdigest() if cached else None

    def _read(p):
        try:
            with open(p) as f:
                return f.read()
        except OSError:
            return None

    if cached and _read(stamp) == key and os.path.isdir(final + '.d') \
            and (not want_print or (_read(pstamp) == pkey and os.path.exists(os.path.join(here, out)))):
        print('nothing changed since the last build (engine, script, data, print settings): drawing and print reused')
        return os.path.join(here, out) if want_print else None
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
    if cached:
        with open(stamp, 'w') as f:
            f.write(key)
        if os.path.exists(pstamp):
            os.remove(pstamp)                  # the old print belongs to the old drawing
    print(f'drawing built, journal {journal} swapped in ({time.time() - t0:.0f}s)')
    if scale is None and dpi is None:
        return None
    cmd = [python or sys.executable, '-m', 'manga.replay', final, '--out', os.path.join(here, out)]
    if dpi:
        cmd += ['--dpi', str(dpi)] + (['--fit', fit] if fit else [])
    else:
        cmd += ['--scale', str(scale)]
    if bw:
        cmd.append('--bw')
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get('PYTHONPATH', ''))
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise SystemExit('the print replay failed')
    if cached:
        with open(pstamp, 'w') as f:
            f.write(pkey)
    return os.path.join(here, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('script')
    ap.add_argument('--journal', default='page.jsonl', help='journal name next to the script (default page.jsonl)')
    ap.add_argument('--print', dest='scale', type=float, default=None, help='replay at this scale for print')
    ap.add_argument('--dpi', type=float, default=None, help='replay for this printer resolution instead')
    ap.add_argument('--fit', default=None, help='with --dpi: paper to fit (letter, a4, b4, legal)')
    ap.add_argument('--bw', action='store_true', help='pure 1-bit black and white print output')
    ap.add_argument('--out', default='panel_print.png', help='print file name next to the script')
    ap.add_argument('--cached', action='store_true',
                    help='skip the build when the engine, the script folder and its data are unchanged since the last cached build')
    a = ap.parse_args()
    build(a.script, a.journal, a.scale, a.dpi, a.fit, a.out, cached=a.cached, bw=a.bw)


if __name__ == '__main__':
    main()
