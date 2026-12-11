"""castor_training.setup_overrides without Isaac Sim: python -m pytest tests"""
import importlib.util
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "setup_overrides", os.path.join(HERE, "..", "source", "castor_training", "castor_training", "setup_overrides.py"))
so = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(so)
TASK = "Castor-S500-PX4-Hover-v0"
SETUP = """schema: 1
name: s500-test
team: {drones: 3, ids: [1, 2, 3], payload_fc_id: 9}
rig: {config: payload_rig_marl_s500.yaml}
runner: {goal_position_tolerance: 0.25, setpoint_leash: 2, drone_speed_soft: 1.5, lift_height: 1.0}
"""


def setups(tmp_path, text=SETUP, name="s500-test"):
    (tmp_path / name).mkdir()
    (tmp_path / name / "setup.yaml").write_text(text)
    (tmp_path / "ACTIVE").write_text(name + "\n")
    return str(tmp_path)


def test_runner_keys_become_env_overrides(tmp_path):
    s = so.load(setups(tmp_path))
    assert s["name"] == "s500-test" and len(s["_sha256"]) == 64
    assert so.overrides(s, TASK) == ["env.drone_speed_soft_limit=1.5", "env.goal_achieved_range=0.25", "env.setpoint_leash=2.0"]


def test_what_the_task_cannot_train_is_refused(tmp_path):
    for old, new, why in (("drones: 3", "drones: 4", "has 4 drones"),
                          ("payload_rig_marl_s500.yaml", "payload_rig_v0_2.yaml", "needs the rig generator"),
                          ("lift_height: 1.0", "lift_hight: 1.0", "training does not know: lift_hight")):
        d = tmp_path / new.split(":")[0].replace(".", "")
        d.mkdir()
        with pytest.raises(so.SetupError, match=why):
            so.overrides(so.load(setups(d, SETUP.replace(old, new))), TASK)
    with pytest.raises(so.SetupError, match="no setup mapping"):
        so.overrides(so.load(setups(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path)), "Other-v0")


def test_the_setups_folder_is_found_above_the_checkout(tmp_path, monkeypatch):
    monkeypatch.delenv("CASTOR_SETUPS", raising=False)
    deep = tmp_path / "components" / "simulation" / "castor-training" / "source"
    deep.mkdir(parents=True)
    setups(tmp_path / "setups" if (tmp_path / "setups").mkdir() is None else tmp_path)
    assert so.setups_dir(str(deep)) == str(tmp_path / "setups")
    monkeypatch.setenv("CASTOR_SETUPS", "/elsewhere")
    assert so.setups_dir(str(deep)) == "/elsewhere"
