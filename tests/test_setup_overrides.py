"""castor_training.setup_overrides without Isaac Sim: python -m pytest tests"""
import importlib.util
import os

import pytest
import yaml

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
# castor-main's castor_assets, when this checkout is castor-main's components/simulation/castor-training
ASSETS = os.path.normpath(os.path.join(HERE, "..", "..", "assets"))
needs_assets = pytest.mark.skipif(not os.path.isfile(os.path.join(ASSETS, "castor_assets", "training_rig.py")),
                                  reason="not inside a castor-main checkout with castor_assets.training_rig")


def setups(tmp_path, text=SETUP, name="s500-test"):
    (tmp_path / name).mkdir()
    (tmp_path / name / "setup.yaml").write_text(text)
    (tmp_path / "ACTIVE").write_text(name + "\n")
    return str(tmp_path)


def test_runner_keys_become_env_overrides(tmp_path):
    s = so.load(setups(tmp_path))
    assert s["name"] == "s500-test" and len(s["_sha256"]) == 64
    # the legacy rig is the task's default: nothing to build
    assert so.overrides(s, TASK) == ["env.drone_speed_soft_limit=1.5", "env.goal_achieved_range=0.25", "env.setpoint_leash=2.0"]


def test_what_the_task_cannot_train_is_refused(tmp_path):
    for old, new, why in (("drones: 3", "drones: 4", "has 4 drones; its rig payload_rig_marl_s500.yaml"),
                          ("lift_height: 1.0", "lift_hight: 1.0", "training does not know: lift_hight")):
        d = tmp_path / new.split(":")[0].replace(".", "")
        d.mkdir()
        with pytest.raises(so.SetupError, match=why):
            so.overrides(so.load(setups(d, SETUP.replace(old, new))), TASK)
    with pytest.raises(so.SetupError, match="no setup mapping"):
        so.overrides(so.load(setups(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path)), "Other-v0")


@needs_assets
def test_a_new_rig_is_built_once_and_its_team_size_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(so, "assets_dir", lambda setup: ASSETS)
    rigs = tmp_path / "rigs"
    s = so.load(setups(tmp_path / "a" if (tmp_path / "a").mkdir() is None else tmp_path,
                       SETUP.replace("payload_rig_marl_s500.yaml", "payload_rig_v0_2.yaml")))
    out = so.overrides(s, TASK, str(rigs))
    rig = out[-1].split("=", 1)[1]
    assert out[-1].startswith("env.rig=") and os.path.basename(rig).startswith("s500-test-")
    assert sorted(os.listdir(rig)) == ["meshes", "rig.urdf", "rig.yaml", "spawn.yaml"]   # castor-cad's meshes too
    assert len(os.listdir(os.path.join(rig, "meshes"))) == open(os.path.join(rig, "rig.urdf")).read().count("<mesh ")
    summary = yaml.safe_load(open(os.path.join(rig, "rig.yaml")))
    assert summary["num_drones"] == 3 and summary["payload"]["mass"] == 2.038   # from castor-cad's physics file
    assert so.overrides(s, TASK, str(rigs))[-1] == out[-1]                     # the same rig: the same folder
    assert os.listdir(rigs) == [os.path.basename(rig)]                         # nothing left over

    # four drones: a rig file of the test's own
    four = tmp_path / "four.yaml"
    four.write_text(open(os.path.join(ASSETS, "config", "payload_rig_marl_s500.yaml")).read().replace(
        "num_drones: 3", "num_drones: 4"))
    text = SETUP.replace("payload_rig_marl_s500.yaml", str(four))
    s4 = so.load(setups(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path,
                        text.replace("drones: 3, ids: [1, 2, 3]", "drones: 4, ids: [1, 2, 3, 4]")))
    rig4 = so.overrides(s4, TASK, str(rigs))[-1].split("=", 1)[1]
    assert yaml.safe_load(open(os.path.join(rig4, "rig.yaml")))["num_drones"] == 4
    with pytest.raises(so.SetupError, match="has 3 drones, its rig .* 4"):
        so.overrides(so.load(setups(tmp_path / "c" if (tmp_path / "c").mkdir() is None else tmp_path, text)), TASK,
                     str(rigs))
    with pytest.raises(so.SetupError, match="no_such_rig.yaml"):
        so.overrides(so.load(setups(tmp_path / "d" if (tmp_path / "d").mkdir() is None else tmp_path,
                                    SETUP.replace("payload_rig_marl_s500.yaml", "no_such_rig.yaml"))), TASK, str(rigs))


def test_the_setups_folder_is_found_above_the_checkout(tmp_path, monkeypatch):
    monkeypatch.delenv("CASTOR_SETUPS", raising=False)
    deep = tmp_path / "components" / "simulation" / "castor-training" / "source"
    deep.mkdir(parents=True)
    setups(tmp_path / "setups" if (tmp_path / "setups").mkdir() is None else tmp_path)
    assert so.setups_dir(str(deep)) == str(tmp_path / "setups")
    monkeypatch.setenv("CASTOR_SETUPS", "/elsewhere")
    assert so.setups_dir(str(deep)) == "/elsewhere"
