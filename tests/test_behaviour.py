import numpy as np

from dronetrack.behaviour import BehaviourMonitor, BehaviourConfig, WorldZone, ImageZone

DEPOT = WorldZone('fuel depot', [(0, 0), (40, 0), (40, 30), (0, 30)], near_m=60)
RESTRICTED = WorldZone('restricted zone', [(200, 0), (260, 0), (260, 60), (200, 60)], near_m=50)


def obj(tid, x, y, z=30.0, sigma=1.0, level='DRONE'):
    return dict(id=tid, pos=np.array([x, y, z]), pos_sigma_m=sigma, altitude_m=z, range_observable=True,
                level=level)


def run(mon, seq, dt=0.5):
    ev = []
    for k, objs in enumerate(seq):
        ev += mon.update(k * dt, objs)
    return ev


def test_loiter_then_approach_and_enter():
    rng = np.random.default_rng(0)
    seq = []
    # 3 min circling 30 m from the depot centre
    for k in range(360):
        a = k * 0.5 / 20.0
        seq.append([obj(1, 20 + 30 * np.cos(a) + rng.normal(0, 0.3), 15 + 30 * np.sin(a))])
    # then fly east to the restricted zone at 8 m/s
    x = 50.0
    while x < 230:
        x += 4.0
        seq.append([obj(1, x, 30 + rng.normal(0, 0.3))])
    ev = run(BehaviourMonitor([DEPOT, RESTRICTED]), seq)
    types = [(e['type'], e['zone']) for e in ev]
    lo = [e for e in ev if e['type'] == 'loitering' and e['zone'] == 'fuel depot']
    assert lo and 59 <= lo[0]['data']['dwell_s'] <= 62
    ap = [e for e in ev if e['type'] == 'approaching' and e['zone'] == 'restricted zone']
    en = [e for e in ev if e['type'] == 'entered' and e['zone'] == 'restricted zone']
    assert len(ap) == 1 and len(en) == 1 and ap[0]['t'] < en[0]['t']
    assert 6 <= ap[0]['data']['closing_mps'] <= 13     # 8 m/s plus the jump from the circle
    assert 'closing at' in ap[0]['reason'] and ap[0]['track_id'] == 1
    assert ('entered', 'fuel depot') not in types       # the circle stays just outside the depot
    assert 'within 60 m' in lo[0]['reason'] and 'now within 60 m of it' in lo[0]['reason']
    assert all(e['level'] == 'DRONE' for e in ev)


def test_gap_longer_than_id_memory_is_linked():
    mon = BehaviourMonitor([DEPOT], BehaviourConfig(loiter_s=60))
    seq = [[obj(1, 20, 15)] for _ in range(80)]          # 40 s inside the depot
    seq += [[] for _ in range(60)]                        # 30 s unseen: tracker would forget it
    seq += [[obj(7, 25, 18)] for _ in range(60)]          # new id, same place, 30 s more
    ev = run(mon, seq)
    re = [e for e in ev if e['type'] == 'reacquired']
    assert len(re) == 1 and re[0]['track_id'] == 7 and re[0]['data']['previous_id'] == 1
    assert 29 <= re[0]['data']['gap_s'] <= 31
    lo = [e for e in ev if e['type'] == 'loitering' and e['zone'] == 'fuel depot']
    assert len(lo) == 1 and lo[0]['track_id'] == 7      # 40 s + 20 s after the gap
    assert [e['type'] for e in ev].count('entered') == 1  # not "entered" again after re-acquisition
    assert mon.status()[7]['continues'] == 1


def test_far_new_track_is_not_linked():
    mon = BehaviourMonitor([DEPOT])
    seq = [[obj(1, 20, 15)] for _ in range(10)] + [[] for _ in range(4)] + [[obj(2, 900, 900)]]
    ev = run(mon, seq)
    assert not [e for e in ev if e['type'] == 'reacquired']


def test_uncertain_boundary_does_not_flicker():
    rng = np.random.default_rng(1)
    # hovering right on the depot's east edge (x = 40) with 2 m position noise and sigma 2 m
    seq = [[obj(1, 40 + rng.normal(0, 2.0), 15, sigma=2.0)] for _ in range(600)]
    ev = run(BehaviourMonitor([DEPOT]), seq)
    n = sum(e['type'] in ('entered', 'left') for e in ev)
    assert n <= 2


def test_large_sigma_never_claims_entry():
    seq = [[obj(1, 38, 15, sigma=30.0)] for _ in range(100)]   # 2 m inside but ±30 m
    ev = run(BehaviourMonitor([DEPOT]), seq)
    assert not [e for e in ev if e['type'] == 'entered']


def test_single_camera_track_uses_image_zone_only():
    zone = ImageZone('gate', camera=0, polygon=[(100, 100), (200, 100), (200, 200), (100, 200)])
    o = dict(id=3, pos=None, range_observable=False, level='DRONE_single',
             per_camera={0: dict(pixel=[150.0, 150.0])})
    mon = BehaviourMonitor([zone, DEPOT])
    ev = mon.update(0.0, [o]) + mon.update(1.0, [o]) + mon.update(2.0, [o])
    assert [(e['type'], e['zone']) for e in ev] == [('entered', 'gate')]
    assert 'direction only' in ev[0]['reason']


def test_track_lost_event_and_level_filter():
    mon = BehaviourMonitor([DEPOT], BehaviourConfig(min_level=('DRONE',)))
    ev = []
    for t in (0.0, 1.0, 2.0):
        ev += mon.update(t, [obj(1, 20, 15), obj(2, 20, 15, level='flying_object')])
    ev += mon.update(2.5, [])
    assert {e['track_id'] for e in ev} == {1}
    assert ev[-1]['type'] == 'track_lost' and 'inside fuel depot' in ev[-1]['reason']


def test_dwell_after_reacquisition_does_not_include_the_gap():
    mon = BehaviourMonitor([DEPOT], BehaviourConfig(loiter_s=60))
    ev = []
    for k in range(8): ev += mon.update(1000.0 + k * 0.5, [obj(1, 20, 15)])        # 3.5 s
    for k in range(40): ev += mon.update(1004.0 + k * 0.5, [])                       # 20 s gap
    for k in range(4): ev += mon.update(1024.0 + k * 0.5, [obj(2, 21, 15)])         # 1.5 s
    assert [e['type'] for e in ev].count('reacquired') == 1
    assert not [e for e in ev if e['type'] == 'loitering']
    assert mon.status()[2]['dwell_s']['fuel depot'] < 6.0


def test_level_drop_below_min_level_is_not_track_lost():
    mon = BehaviourMonitor([DEPOT], BehaviourConfig(min_level=('DRONE',)))
    ev = mon.update(0.0, [obj(1, 20, 15)]) + mon.update(0.5, [obj(1, 20, 15, level='flying_object')])
    assert not [e for e in ev if e['type'] == 'track_lost']


def test_dwell_resets_after_a_long_absence():
    mon = BehaviourMonitor([DEPOT], BehaviourConfig(loiter_s=60))
    ev = []
    t = 0.0
    for visit in range(3):                       # three 30 s visits, 90 s apart: never 60 s in one visit
        for k in range(60): ev += mon.update(t, [obj(1, 20, 15)]); t += 0.5
        for k in range(180): ev += mon.update(t, [obj(1, 500, 500)]); t += 0.5
    assert not [e for e in ev if e['type'] == 'loitering' and e['zone'] == 'fuel depot']


def test_image_zone_loitering_reports_direction_only():
    zone = ImageZone('gate', 0, [(100, 100), (200, 100), (200, 200), (100, 200)])
    mon = BehaviourMonitor([zone], BehaviourConfig(loiter_s=3))
    o = dict(id=3, pos=None, range_observable=False, level='DRONE_single',
             per_camera={0: dict(pixel=[150.0, 150.0])})
    ev = run(mon, [[o] for _ in range(15)])
    lo = [e for e in ev if e['type'] == 'loitering']
    assert len(lo) == 1 and lo[0]['zone'] == 'gate'
    assert 'direction only' in lo[0]['reason'] and lo[0]['data']['distance_m'] is None


def test_arrival_does_not_count_time_spent_outside_the_zone():
    mon = BehaviourMonitor([DEPOT])
    mon.update(0.0, [obj(1, 500, 500)])
    ev = mon.update(120.0, [obj(1, 20, 15)])
    assert mon.status()[1]['dwell_s']['fuel depot'] == 0.0
    assert not [e for e in ev if e['type'] == 'loitering' and e['zone'] == 'fuel depot']


def test_filtered_period_does_not_count_as_dwell_or_entry_confirmation():
    mon = BehaviourMonitor([DEPOT], BehaviourConfig(min_level=('DRONE',)))
    mon.update(0.0, [obj(1, 20, 15)])
    mon.update(1.0, [obj(1, 20, 15, level='flying_object')])
    ev = mon.update(120.0, [obj(1, 20, 15)])
    assert mon.status()[1]['dwell_s']['fuel depot'] == 0.0
    assert not [e for e in ev if e['type'] in ('entered', 'loitering')]


def test_missing_range_interrupts_world_zone_confirmation_and_dwell():
    mon = BehaviourMonitor([DEPOT], BehaviourConfig(loiter_s=3))
    mon.update(0.0, [obj(1, 20, 15)])
    unknown = dict(obj(1, 20, 15), range_observable=False)
    mon.update(1.0, [unknown])
    assert not [e for e in mon.update(2.0, [obj(1, 20, 15)]) if e['type'] == 'entered']
    mon.update(3.0, [unknown])
    ev = mon.update(10.0, [obj(1, 20, 15)])
    assert mon.status()[1]['dwell_s']['fuel depot'] == 0.0
    assert not [e for e in ev if e['type'] in ('entered', 'loitering') and e['zone'] == 'fuel depot']


def test_reacquisition_expires_even_without_updates_during_the_gap():
    mon = BehaviourMonitor([DEPOT], BehaviourConfig(reacquire_s=10))
    mon.update(0.0, [obj(1, 20, 15)])
    mon.update(1.0, [])
    ev = mon.update(30.0, [obj(7, 20, 15)])
    assert not [e for e in ev if e['type'] == 'reacquired']
    assert mon.status()[7]['continues'] is None
