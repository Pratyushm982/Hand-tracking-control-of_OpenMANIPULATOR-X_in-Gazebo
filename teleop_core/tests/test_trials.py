from teleop_core.trials import Step, Trials


def run(tr, t, dur, **kw):
    s = dict(home=True, free=True, following=True, in_bowl=False) | kw
    recs, resets = [], 0
    for _ in range(round(dur / 0.02)):
        t += 0.02
        reset, rec = tr.step(t, **s)
        resets += reset
        if rec:
            recs.append(rec)
    return t, recs, resets


def test_whole_set_runs_after_one_press():
    tr = Trials(count=2, practice=1)
    t, recs, n = run(tr, 0, 5)
    assert tr.step_ == Step.WAIT and not recs and not n
    tr.press(t)
    out = []
    for _ in range(3):
        t, _, n = run(tr, t, 1.5)
        assert n == 1 and tr.step_ == Step.RUN
        t, r, _ = run(tr, t, 10)
        t, r, _ = run(tr, t, 1.1, in_bowl=True)
        out += r
        assert abs(r[0]["seconds"] - 10.5) < 0.6       # the confirming second is not counted
        t, _, _ = run(tr, t, 2.85, in_bowl=True)
    t, _, _ = run(tr, t, 1)
    assert [r["counted"] for r in out] == [False, True, True] and tr.step_ == Step.DONE and tr.good == 2


def test_clock_waits_for_cubes_and_hand_and_asks_again():
    tr = Trials()
    tr.press(0)
    t, _, n = run(tr, 0, 9, home=False)
    assert n == 3 and tr.step_ == Step.SETTLE
    t, _, _ = run(tr, t, 2, following=False)
    assert tr.step_ == Step.SETTLE


def test_giving_up_and_time_limit_are_recorded_as_misses():
    tr = Trials(count=2, practice=0, timeout_s=20)
    tr.press(0)
    t, _, _ = run(tr, 0, 5)
    assert tr.press(t)["success"] is False
    t, _, _ = run(tr, t, 5)
    t, recs, _ = run(tr, t, 21)
    assert recs[0]["why"] == "time limit" and len(tr.results) == 2
    t, _, _ = run(tr, t, 5)
    assert tr.step_ == Step.DONE and tr.good == 0


def test_touching_the_bowl_briefly_is_not_success():
    tr = Trials(practice=0)
    tr.press(0)
    t, _, _ = run(tr, 0, 3)
    t, recs, _ = run(tr, t, 0.5, in_bowl=True)
    t, more, _ = run(tr, t, 2)
    assert not recs and not more and tr.step_ == Step.RUN


def test_r_in_the_pause_goes_to_the_next_try_and_r_at_the_start_is_ignored():
    tr = Trials(count=3, practice=0)
    tr.press(0)
    t, _, _ = run(tr, 0, 3)
    t, recs, _ = run(tr, t, 1.2, in_bowl=True)
    assert recs and tr.step_ == Step.REST
    tr.press(t)
    t, _, _ = run(tr, t, 1.5)
    assert tr.index == 1 and tr.step_ == Step.RUN
    assert tr.press(t) is None and tr.step_ == Step.RUN
