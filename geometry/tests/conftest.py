import pytest


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False,
                     help="run tests marked slow")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running test (needs --runslow)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="need --runslow to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def tiny_scene(tmp_path_factory):
    """Factory: ``tiny_scene(shape, trajectory, material="textured") -> Clip``.

    160x120, f = 150, 12 frames, generated once per session per argument set.
    """
    from wrap3d.data.synthetic import load_synthetic
    from wrap3d.synthetic.config import tiny_config
    from wrap3d.synthetic.generate import generate_scene

    root = tmp_path_factory.mktemp("tiny_scenes")
    paths = {}

    def make(shape, trajectory, material="textured"):
        key = (shape, trajectory, material)
        if key not in paths:
            paths[key] = generate_scene(tiny_config(shape, trajectory, material), root)
        return load_synthetic(paths[key])

    return make


LONG_TURN_FRAMES = 36


@pytest.fixture(scope="session")
def long_turn_clip(tmp_path_factory):
    """``tiny_scene("asymmetric", "turn_away_return")`` with LONG_TURN_FRAMES frames.

    The 12-frame tiny clip turns 30-40 degrees per frame near the peak; LK loses every
    track by frame 3 there for any PnP tracker, so Exp 10's comparisons would be 0 vs 0.
    Same scene, sampled 3x more finely (~4 degrees per frame near the middle). Shared by
    ``test_exp10_img3d.py`` and ``test_exp10_nudge.py``.
    """
    import dataclasses

    from wrap3d.data.synthetic import load_synthetic
    from wrap3d.synthetic.config import tiny_config
    from wrap3d.synthetic.generate import generate_scene
    cfg = tiny_config("asymmetric", "turn_away_return")
    cfg = dataclasses.replace(cfg, n_frames=LONG_TURN_FRAMES, name=f"{cfg.name}_n{LONG_TURN_FRAMES}")
    return load_synthetic(generate_scene(cfg, tmp_path_factory.mktemp("long_turn")))
