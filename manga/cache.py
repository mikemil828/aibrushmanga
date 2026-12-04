"""A disk cache for the slow, pure analysis a drawing script repeats on every run.

Reading a reference (ruled edges, line masks, level maps) can take most of a run while the drawing itself takes
seconds. When only one area is being tried (manga.quick) or one stroke changed, recomputing it is wasted time.

    from manga import cache

    @cache.disk                      # engine functions: the key is the module's source and the arguments
    def ruled_lines(gray, ...): ...

    memo = cache.Script(__file__, 'street.py')   # a script's own analysis: also keyed on those files' text and
    @memo                                         # the environment switches they read (os.environ.get('NAME'); FRAG and OUT, which only pick
                                                  # the output, are ignored)
    def level_map(): ...

Results go to `.manga-cache/` in the working directory (one pickle per key; delete the folder to clear it).
MANGA_CACHE=0 turns caching off. A cached function must be pure: same inputs, same result, no side effects; return
whatever it would have set as a global instead.
"""
import functools
import hashlib
import inspect
import os
import pickle
import re

import numpy as np

DIR = '.manga-cache'


def _feed(h, v):
    """Hash any argument: numpy arrays by bytes, containers element by element, the rest by repr."""
    if isinstance(v, np.ndarray):
        h.update(str((v.dtype, v.shape)).encode())
        h.update(np.ascontiguousarray(v).tobytes())
    elif isinstance(v, (list, tuple)):
        h.update(b'(' if isinstance(v, tuple) else b'[')
        for x in v:
            _feed(h, x)
        h.update(b')')
    elif isinstance(v, dict):
        h.update(b'{')
        for k in sorted(v, key=repr):
            _feed(h, k); _feed(h, v[k])
        h.update(b'}')
    else:
        h.update(repr(v).encode())


def enabled():
    return os.environ.get('MANGA_CACHE', '1') != '0'


def _wrap(fn, extra=lambda: b''):
    try:
        src = inspect.getsource(inspect.getmodule(fn))     # the whole module: helpers it calls count too
    except (OSError, TypeError):
        src = fn.__qualname__

    @functools.wraps(fn)
    def run(*a, **kw):
        if not enabled():
            return fn(*a, **kw)
        h = hashlib.sha1()
        h.update(fn.__module__.encode() + b'.' + fn.__qualname__.encode())
        h.update(src.encode())
        h.update(extra())
        _feed(h, a)
        _feed(h, kw)
        path = os.path.join(DIR, f'{fn.__name__}-{h.hexdigest()[:20]}.pkl')
        if os.path.exists(path):
            try:
                with open(path, 'rb') as f:
                    return pickle.load(f)
            except Exception:
                pass                     # a half-written or stale file: compute again
        out = fn(*a, **kw)
        os.makedirs(DIR, exist_ok=True)
        tmp = path + f'.{os.getpid()}.tmp'
        with open(tmp, 'wb') as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
        return out

    run.uncached = fn
    return run


def disk(fn):
    """Cache a pure function on disk, keyed on its source and its arguments."""
    return _wrap(fn)


class Script:
    """A cache decorator for a drawing script's own analysis functions, which read the script's globals rather
    than taking arguments. The key adds the text of the given files (the script and the modules it reads hand
    data from) and the values of every environment switch those files read, so editing either recomputes."""

    def __init__(self, *files, ignore=('FRAG', 'OUT')):
        self.ignore = {n.encode() for n in ignore}
        here = os.path.dirname(os.path.abspath(files[0])) if files else '.'
        self.files = [f if os.path.isabs(f) else os.path.join(here, f) if f != files[0] else os.path.abspath(f)
                      for f in files]

    def _extra(self):
        h = hashlib.sha1()
        names = set()
        for f in self.files:
            with open(f, 'rb') as fh:
                t = fh.read()
            h.update(t)
            names |= set(re.findall(rb"environ\.get\(\s*['\"]([A-Z0-9_]+)['\"]", t))
            names |= set(re.findall(rb"environ\[\s*['\"]([A-Z0-9_]+)['\"]\s*\]", t))
        for n in sorted(names - self.ignore):
            h.update(n + b'=' + os.environ.get(n.decode(), '\0').encode() + b';')
        return h.digest()

    def __call__(self, fn):
        return _wrap(fn, self._extra)
