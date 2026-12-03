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
