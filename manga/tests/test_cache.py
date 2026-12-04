import numpy as np

from manga import cache
from manga.frame import Frame, window


def test_disk_cache_reuses_and_keys_on_arguments(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    @cache.disk
    def f(a, k=1):
        calls.append(1)
        return a.sum() * k

    x = np.arange(10.0)
    assert f(x) == 45 and f(x) == 45 and len(calls) == 1          # second call read from disk
    assert f(x, k=2) == 90 and len(calls) == 2                    # other arguments, other key
    assert f(x + 1) == 55 and len(calls) == 3
    monkeypatch.setenv('MANGA_CACHE', '0')
    f(x); assert len(calls) == 4                                  # off


def test_script_cache_keys_on_files_and_their_switches(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = tmp_path / 'panel.py'
    src.write_text("import os\nA = os.environ.get('ROUNDX', '1')\n")
    memo = cache.Script(str(src))
    calls = []

    @memo
    def g():
        calls.append(1)
        return 7

    g(); g(); assert len(calls) == 1
    monkeypatch.setenv('ROUNDX', '2'); g(); assert len(calls) == 2      # a switch the file reads
    monkeypatch.setenv('OTHERX', '2'); g(); assert len(calls) == 2      # one it doesn't read
    src.write_text(src.read_text() + "# edit\n"); g(); assert len(calls) == 3


def test_frame_window_scales_only_the_area_with_the_same_values():
    a = np.random.default_rng(1).random((108, 192)).astype(np.float32)
    fr = Frame((291, 171), (192, 108), (8, 8), 275 / 192)
    full = fr.up(a)
    with window((50, 40, 90, 70), margin=0):
        w = fr.up(a)
    assert np.abs(full[40:70, 50:90] - w[40:70, 50:90]).max() < 1e-4
    assert w[:40].max() == 0 and w[:, 90:].max() == 0
