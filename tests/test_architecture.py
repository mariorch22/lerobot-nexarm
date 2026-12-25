"""Package boundaries of the workspace: who may import whom."""

import ast
from pathlib import Path

import pytest

PACKAGES = Path(__file__).resolve().parents[1] / "packages"

# Allowed first-party imports per package. nexarm-train ships nexarm_server to remote hosts as files
# (vast, Modal), so the Modal container code may import it; nothing else in train does.
ALLOWED = {
    "nexarm-contract": {"nexarm_contract"},
    "lerobot-robot-nexarm": {"lerobot_robot_nexarm", "nexarm_contract"},
    "nexarm-client": {"nexarm_client", "nexarm_contract", "lerobot_robot_nexarm", "nexarm_sim"},
    "nexarm-server": {"nexarm_server", "nexarm_contract"},
    "nexarm-train": {"nexarm_train", "nexarm_contract", "nexarm_server"},
    "nexarm-sim": {"nexarm_sim", "nexarm_contract", "lerobot_robot_nexarm"},
    "nexarm-vision": {"nexarm_vision", "nexarm_contract", "nexarm_sim"},
    "nexarm-rl": {
        "nexarm_rl",
        "nexarm_contract",
        "lerobot_robot_nexarm",
        "nexarm_sim",
        "nexarm_vision",
        "nexarm_client",
        "nexarm_server",
    },
}
FIRST_PARTY = set().union(*ALLOWED.values())


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names & FIRST_PARTY


@pytest.mark.parametrize("package", sorted(ALLOWED))
def test_package_imports_only_its_dependencies(package):
    violations = {
        str(path.relative_to(PACKAGES)): sorted(_imports(path) - ALLOWED[package])
        for path in (PACKAGES / package / "src").rglob("*.py")
    }
    assert {path: bad for path, bad in violations.items() if bad} == {}


def test_server_imports_in_train_stay_in_the_modal_container_code():
    users = sorted(
        str(path.relative_to(PACKAGES))
        for path in (PACKAGES / "nexarm-train" / "src").rglob("*.py")
        if "nexarm_server" in _imports(path)
    )
    assert users == [str(Path("nexarm-train/src/nexarm_train/backends/modal_serve.py"))]


def test_driver_and_contract_agree_on_joint_names():
    from lerobot_robot_nexarm import bus
    from nexarm_contract import JOINT_KEYS, JOINT_NAMES

    assert tuple(bus.JOINT_NAMES) == JOINT_NAMES
    assert JOINT_KEYS == tuple(f"{name}.pos" for name in JOINT_NAMES)
