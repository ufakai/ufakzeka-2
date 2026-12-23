import json
import os

import numpy as np

from ufakzeka2.train.cpt_data import ShardLoader, lr_mult


def make(tmp, sizes, uses=None, repeats=None):
    shards, base = [], 0
    for i, n in enumerate(sizes):
        arr = (np.arange(n) + base).astype(np.uint16)
        base += n
        p = os.path.join(tmp, f"s{i}.bin")
        arr.tofile(p)
        shards.append({"path": f"s{i}.bin", "tokens": n, "use": (uses or sizes)[i], "repeat": (repeats or [1] * len(sizes))[i],
                       "domain": "x"})
    json.dump({"vocab_size": 65536, "shards": shards}, open(os.path.join(tmp, "index.json"), "w"))
    return tmp


def test_windows_cover_each_token_once(tmp_path):
    root = make(str(tmp_path), [1001, 501])
    ld = ShardLoader(root, seq=100, gbs=5)
    assert ld.n_windows == 10 + 5
    seen = np.concatenate([ld.window(g)[:-1] for g in range(ld.n_windows)])
    assert len(set(seen.tolist())) == len(seen)
    w = ld.window(3)
    assert len(w) == 101 and w[0] == 300 and w[-1] == 400  # stride seq, one token overlap for the target


def test_use_and_repeat(tmp_path):
    root = make(str(tmp_path), [1001, 501], uses=[501, 501], repeats=[1, 3])
    ld = ShardLoader(root, seq=100, gbs=5)
    assert ld.n_windows == 5 + 3 * 5
    firsts = sorted(int(ld.window(g)[0]) for g in range(ld.n_windows))
    assert firsts.count(1001) == 3 and max(f for f in firsts if f < 1001) == 400


def test_deterministic_and_exact_resume(tmp_path):
    root = make(str(tmp_path), [5001, 3001])
    a = ShardLoader(root, seq=64, gbs=8, seed=7)
    run = [a.next_batch() for _ in range(30)]  # crosses an epoch (124 windows, 15 batches per epoch)
    b = ShardLoader(root, seq=64, gbs=8, seed=7)
    for _ in range(11):
        b.next_batch()
    st = json.loads(json.dumps(b.state.to_dict()))
    c = ShardLoader(root, seq=64, gbs=8, seed=7, state=st)
    for k in range(11, 30):
        assert np.array_equal(c.next_batch(), run[k])
    assert c.state.epoch == 1
    # a different seed gives a different order, the same windows
    d = ShardLoader(root, seq=64, gbs=8, seed=8)
    assert not np.array_equal(d.next_batch(), run[0])


def test_epoch_is_a_permutation(tmp_path):
    root = make(str(tmp_path), [6401])
    ld = ShardLoader(root, seq=64, gbs=10)
    rows = np.concatenate([ld.next_batch() for _ in range(10)])
    assert sorted(rows[:, 0].tolist()) == list(range(0, 6400, 64))
    assert ld.state.epoch == 0 and ld.state.cursor == 100


def test_ranks_split_the_global_batch(tmp_path):
    root = make(str(tmp_path), [6401])
    whole = ShardLoader(root, seq=64, gbs=8).next_batch()
    r0 = ShardLoader(root, seq=64, gbs=8, rank=0, world=2).next_batch()
    r1 = ShardLoader(root, seq=64, gbs=8, rank=1, world=2).next_batch()
    assert np.array_equal(np.concatenate([r0, r1]), whole)


def test_lr_wsd_is_flat_until_the_decay_step_then_cools_to_the_floor():
    total, start = 33378, 28610  # 35B and 30B tokens at 2**20 tokens per step
    assert lr_mult(0, 1000, total, 0.0, start) == 1 / 1000
    assert lr_mult(999, 1000, total, 0.0, start) == 1.0
    assert {lr_mult(s, 1000, total, 0.0, start) for s in (1000, 15000, start - 1)} == {1.0}
    cool = [lr_mult(s, 1000, total, 0.0, start) for s in range(start, total)]
    assert cool[0] < 1.0 and all(a > b for a, b in zip(cool, cool[1:])) and cool[-1] == 0.0
    assert abs(lr_mult(start + (total - start) // 4 - 1, 1000, total, 0.0, start) - 0.5) < 1e-3
    assert lr_mult(total - 1, 1000, total, 0.1, start) == 0.1


def test_lr_cosine_unchanged():
    assert lr_mult(1000, 1000, 2000, 0.1) == 1.0
    assert abs(lr_mult(1999, 1000, 2000, 0.1) - 0.1) < 1e-5


def test_pack_tail_windows_per_domain(tmp_path):
    import json
    import numpy as np
    from ufakzeka2.train import cpt_eval as E
    from ufakzeka2.train.cpt_data import ShardLoader
    shards = []
    for i, d in enumerate(("tr", "en", "math", "code")):
        np.arange(i * 1000, i * 1000 + 400, dtype=np.uint16).tofile(tmp_path / f"{d}.bin")
        shards.append({"path": f"{d}.bin", "tokens": 400, "use": 400, "repeat": 1, "domain": d})
    json.dump({"vocab_size": 65536, "eot": 0, "shards": shards}, open(tmp_path / "index.json", "w"))
    ld = ShardLoader(str(tmp_path), 16, 8, seed=0)
    w = E.pack_tail_windows(ld, 5)
    assert {d: len(v) for d, v in w.items()} == {"tr": 5, "en": 5, "math": 5, "code": 5}
    assert all(len(s) == 16 and s[0] // 1000 == i for i, d in enumerate(("tr", "en", "math", "code")) for s in w[d])
    first = set(map(int, ld._permutation()[:8]))
    tail = set(map(int, ld._permutation()[-20:]))
    assert not first & tail
