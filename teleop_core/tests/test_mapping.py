import numpy as np
import pytest

from teleop_core import kinematics as K
from teleop_core.config import MappingConfig, WorkspaceConfig
from teleop_core.mapping import ArmMapper
from teleop_core.workspace import Workspace


def test_neutral_maps_to_centre():
    m = ArmMapper(MappingConfig())
    t = m(MappingConfig().neutral, 0.3)
    assert np.allclose(t.xyz, MappingConfig().centre)
    assert t.pitch == pytest.approx(0.3)


def test_axes_follow_the_person():
    cfg = MappingConfig()
    m = ArmMapper(cfg)
    n = np.array(cfg.neutral)
    c = m(n, 0).xyz
    assert m(n + [0.1, 0, 0], 0).xyz[0] > c[0]      # hand forward -> gripper forward
    assert m(n + [0, 0.1, 0], 0).xyz[1] > c[1]      # hand to the person's left -> robot left
    assert m(n + [0, 0, 0.1], 0).xyz[2] > c[2]      # hand up -> gripper up


def test_pitch_clamped():
    m = ArmMapper(MappingConfig(pitch_min=0.0, pitch_max=1.5))
    assert m([0.35, 0, -0.15], -0.4).pitch == 0.0
    assert m([0.35, 0, -0.15], 2.0).pitch == 1.5


def test_set_neutral_recentres():
    m = ArmMapper(MappingConfig())
    m.set_neutral([0.5, 0.1, 0.0])
    assert np.allclose(m([0.5, 0.1, 0.0], 0).xyz, MappingConfig().centre)


def test_mapper_rejects_bad_reach():
    with pytest.raises(ValueError):
        ArmMapper(MappingConfig())([0.1, float("nan"), 0], 0)


def test_workspace_clip_box_and_floor():
    w = Workspace(WorkspaceConfig())
    p = w.clip_box([1.0, -1.0, -0.5])
    assert p[2] == pytest.approx(WorkspaceConfig().z[0])     # never below the table clearance
    assert np.hypot(p[0] - K.BASE_X, p[1]) <= WorkspaceConfig().r_max + 1e-9
    near_base = w.clip_box([0.012, 0.0, 0.1])
    assert np.hypot(near_base[0] - K.BASE_X, near_base[1]) == pytest.approx(WorkspaceConfig().r_min)


def test_reachable_target_always_solvable():
    w = Workspace(WorkspaceConfig())
    rng = np.random.default_rng(3)
    for _ in range(200):
        p = rng.uniform([-0.2, -0.5, -0.2], [0.6, 0.5, 0.6])
        pitch = rng.uniform(0, np.pi / 2)
        tgt, sol, _ = w.reachable_target(p, pitch)
        assert sol.ok
        assert np.allclose(K.fk(sol.q)[0], tgt, atol=1e-6)
        assert tgt[2] >= WorkspaceConfig().z[0] - 1e-9


def test_reachable_target_inside_untouched():
    w = Workspace(WorkspaceConfig())
    tgt, sol, clipped = w.reachable_target([0.20, 0.0, 0.10], 0.8)
    assert sol.ok and not clipped
    assert np.allclose(tgt, [0.20, 0.0, 0.10])


def test_inverse_roundtrips():
    from teleop_core.config import MappingConfig
    from teleop_core.mapping import ArmMapper
    m = ArmMapper(MappingConfig(gain_neg=[0.3, 0.3, 0.2]))
    for xyz in ([0.17, 0.06, 0.028], [0.06, -0.17, 0.2]):
        assert abs(m(m.inverse(xyz), 0.0).xyz - xyz).max() < 1e-9
