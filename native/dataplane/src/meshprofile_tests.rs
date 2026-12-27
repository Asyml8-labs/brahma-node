// SPDX-License-Identifier: AGPL-3.0-only
//! The mesh profile: what a node picks alone, with LAN peers and with far peers, and that it
//! retunes on joins and departures without flapping (from tests/test_meshprofile.py).

use super::*;

fn member(cap: f64, room: i64, board: i64) -> Value {
    json!({"capacity": cap, "board": board, "max_experts": room, "host": "127.0.0.1", "port": 1})
}

fn lan() -> Value {
    member(1.0, 1024, 1)
}

fn with(mut m: Value, kv: Value) -> Value {
    for (k, v) in kv.as_object().unwrap() {
        m[k] = v.clone();
    }
    m
}

fn far_peer(rtt: Value) -> Value {
    with(
        member(1.0, 1024, 99),
        json!({"key": "k".repeat(64), "zone": "far", "rtt_ms": rtt}),
    )
}

fn view(members: &[(i64, Value)]) -> View {
    View {
        me: 1,
        members: members.iter().cloned().collect(),
        zone_rtt_ms: 5.0,
        wire_policy: "auto".into(),
        other: BTreeSet::new(),
    }
}

fn all_auto() -> BTreeSet<String> {
    auto_of(&json!({"expert_replicas": 0, "replica_zones": "auto"}))
}

// -- the decision ---------------------------------------------------------------------------------

#[test]
fn alone_keeps_everything_local() {
    let p = decide(&view(&[(1, lan())]), &[]);
    assert_eq!(p, Profile::default());
    assert_eq!((p.kind, p.replicas, p.spread), (Kind::Alone, 1, false));
}

#[test]
fn lan_peers_make_a_lan_mesh() {
    let p = decide(
        &view(&[
            (1, lan()),
            (2, member(2.0, 1024, 1)),
            (3, member(1.0, 200, 1)),
            (4, lan()),
        ]),
        &[],
    );
    assert_eq!(p.kind, Kind::Lan);
    assert_eq!(p.peers, vec![2, 3, 4]);
    assert_eq!((p.replicas, p.spread), (1, false)); // one zone: no extra copies
}

#[test]
fn hibernating_peer_does_not_count() {
    let v = view(&[
        (1, lan()),
        (2, with(lan(), json!({"status": "HIBERNATING"}))),
    ]);
    assert_eq!(decide(&v, &[]).kind, Kind::Alone);
}

#[test]
fn far_federated_peer_adds_no_copies() {
    let p = decide(
        &view(&[(1, lan()), (2, lan()), (3, far_peer(json!(80.0)))]),
        &[],
    );
    assert_eq!((p.kind, p.far.clone()), (Kind::Far, vec![3]));
    // it can hold no copy (policy.rs Policy::replica_room): a second copy would only sit on 1 and 2
    assert_eq!((p.zones, p.replicas, p.spread), (1, 1, false));
}

#[test]
fn far_lan_zone_gets_a_copy_per_zone() {
    let members = [
        (1, lan()),
        (2, lan()),
        (3, with(lan(), json!({"zone": "far1"}))),
        (4, far_peer(json!(80.0))),
    ];
    let p = decide(&view(&members), &[]);
    assert_eq!((p.kind, p.far.clone()), (Kind::Far, vec![3, 4]));
    assert_eq!((p.zones, p.replicas, p.spread), (2, 2, true));
    // a lossy-between-boards wire keeps replicas on the anchor's board: no spread, no extra copies
    let mut v = view(&members);
    v.wire_policy = "hybrid".into();
    let q = decide(&v, &[]);
    assert_eq!((q.kind, q.replicas, q.spread), (Kind::Far, 1, false));
}

#[test]
fn two_boards_and_a_far_federated_peer_add_no_copies() {
    // no --zone: LAN zones fall back to boards, which are near; only the federated peer is far
    let p = decide(
        &view(&[
            (1, member(1.0, 1024, 1)),
            (2, member(1.0, 1024, 2)),
            (3, far_peer(json!(80.0))),
        ]),
        &[],
    );
    assert_eq!((p.kind, p.far.clone(), p.zones), (Kind::Far, vec![3], 2));
    assert_eq!((p.replicas, p.spread), (1, false));
}

#[test]
fn unmeasured_federated_peer_is_far_and_declared_lan_zone_is_far() {
    assert_eq!(
        decide(&view(&[(1, lan()), (2, far_peer(Value::Null))]), &[]).far,
        vec![2]
    );
    let z = |s: &str| with(lan(), json!({ "zone": s }));
    assert_eq!(decide(&view(&[(1, z("a")), (2, z("b"))]), &[]).far, vec![2]);
    assert!(decide(&view(&[(1, z("a")), (2, z("a"))]), &[])
        .far
        .is_empty());
}

#[test]
fn far_hysteresis_band() {
    let v = view(&[(1, lan()), (2, far_peer(json!(4.5)))]);
    assert!(decide(&v, &[]).far.is_empty()); // near
    assert_eq!(decide(&v, &[2]).far, vec![2]); // stays far in the band
    let v = view(&[(1, lan()), (2, far_peer(json!(3.9)))]);
    assert!(decide(&v, &[2]).far.is_empty()); // under 0.8 x: near again
}

#[test]
fn members_of_another_model_count_for_nothing() {
    let mut members = vec![
        (1, lan()),
        (2, lan()),
        (3, with(lan(), json!({"zone": "far1"}))),
        (4, far_peer(json!(80.0))),
    ];
    let mut v = view(&members);
    v.other = [2, 3, 4].into();
    assert_eq!(decide(&v, &[]), Profile::default());
    members.push((5, lan()));
    let mut v = view(&members);
    v.other = [2, 3, 4].into();
    let q = decide(&v, &[]);
    assert_eq!(
        (q.kind, q.peers, q.far, q.zones),
        (Kind::Lan, vec![5], vec![], 1)
    ); // only 5 runs this model
}

#[test]
fn the_view_reads_the_node_json() {
    let v = View::from_json(
        &json!({"me": 1, "members": {"1": lan(), "2": lan()}, "zone_rtt_ms": 5.0,
                "wire_policy": "fp32", "other": [2]}),
    );
    assert_eq!((v.me, v.members.len()), (1, 2));
    assert_eq!(v.other, [2].into());
    assert_eq!(v.wire_policy, "fp32");
    assert_eq!(decide(&v, &[]).kind, Kind::Alone);
}

#[test]
fn auto_is_read_from_the_settings() {
    assert_eq!(all_auto().len(), 2);
    let user = auto_of(&json!({"expert_replicas": 3, "replica_zones": "same"}));
    assert!(user.is_empty());
}

// -- the hold -------------------------------------------------------------------------------------

/// A node's member table and clock, as the node loop feeds the profile.
struct Mesh {
    members: BTreeMap<i64, Value>,
    t: f64,
}

impl Mesh {
    fn new() -> Mesh {
        Mesh {
            members: [(1, lan())].into(),
            t: 1000.0,
        }
    }

    fn view(&self) -> View {
        let ms: Vec<(i64, Value)> = self.members.clone().into_iter().collect();
        view(&ms)
    }

    fn start(&self, auto: BTreeSet<String>) -> MeshProfile {
        MeshProfile::new(auto, &self.view(), self.t)
    }

    fn update(&self, p: &mut MeshProfile) -> Option<Applied> {
        p.update(&self.view(), self.t)
    }
}

#[test]
fn join_applies_after_the_hold_and_leave_goes_back() {
    let mut m = Mesh::new();
    let mut prof = m.start(all_auto());
    assert_eq!(prof.current.kind, Kind::Alone);
    assert_eq!(
        Value::Object(prof.settings()),
        json!({"expert_replicas": 1, "replica_zones": "same"})
    );
    m.members.insert(2, lan());
    assert!(m.update(&mut prof).is_none());
    assert_eq!(prof.current.kind, Kind::Alone);
    assert_eq!(prof.pending.as_ref().unwrap().kind, Kind::Lan);
    m.t += HOLD_S - 1.0;
    assert!(m.update(&mut prof).is_none());
    m.t += 2.0;
    let a = m.update(&mut prof).unwrap();
    assert_eq!(
        (a.old.kind, a.new.kind, a.top_up),
        (Kind::Alone, Kind::Lan, false)
    );
    m.members.remove(&2); // the peer leaves
    assert!(m.update(&mut prof).is_none());
    m.t += 2.0 * HOLD_S + 1.0; // one change in the window: twice the hold
    assert_eq!(m.update(&mut prof).unwrap().new.kind, Kind::Alone);
    assert_eq!(prof.applied, 2);
}

#[test]
fn a_blip_shorter_than_the_hold_changes_nothing() {
    let mut m = Mesh::new();
    let mut prof = m.start(all_auto());
    m.members.insert(2, lan());
    m.update(&mut prof);
    m.t += HOLD_S / 2.0;
    m.members.remove(&2);
    assert!(m.update(&mut prof).is_none() && prof.pending.is_none());
    m.t += HOLD_S;
    assert!(m.update(&mut prof).is_none());
    assert_eq!(prof.applied, 0);
}

#[test]
fn flapping_peer_backs_off() {
    let mut m = Mesh::new();
    let mut prof = m.start(all_auto());
    for i in 0..60 {
        // a peer that joins and leaves every 12 s for 12 minutes
        if i % 2 == 1 {
            m.members.remove(&2);
        } else {
            m.members.insert(2, lan());
        }
        for _ in 0..6 {
            m.t += 2.0;
            m.update(&mut prof);
        }
    }
    assert!(prof.applied <= 3, "{}", prof.applied); // 10 s, then 20 s, then 40 s holds
}

#[test]
fn lan_joins_do_not_raise_the_hold() {
    let mut m = Mesh::new();
    let mut prof = m.start(all_auto());
    m.members.insert(2, lan());
    m.update(&mut prof);
    m.t += HOLD_S + 1.0;
    assert!(m.update(&mut prof).is_some() && prof.applied == 1); // alone -> lan
    for nid in [3, 4, 5] {
        // more LAN machines: the peer list grows, no change applied
        m.members.insert(nid, lan());
        m.t += 5.0;
        assert!(m.update(&mut prof).is_none());
    }
    assert_eq!(prof.applied, 1);
    assert_eq!(prof.last.peers, vec![2, 3, 4, 5]);
    assert_eq!(prof.hold_s(m.t), 2.0 * HOLD_S); // one change so far, not four
    m.members.insert(6, with(lan(), json!({"zone": "far1"}))); // then a far zone arrives
    m.update(&mut prof);
    m.t += 2.0 * HOLD_S + 1.0;
    assert_eq!(m.update(&mut prof).unwrap().new.kind, Kind::Far);
}

#[test]
fn user_settings_are_left_alone() {
    let mut m = Mesh::new();
    let mut prof = m.start(BTreeSet::new());
    m.members.insert(2, lan());
    m.members.insert(3, far_peer(json!(80.0)));
    m.t += 1.0;
    m.update(&mut prof);
    m.t += HOLD_S + 1.0;
    let a = m.update(&mut prof).unwrap();
    assert_eq!(a.new.kind, Kind::Far);
    assert!(prof.settings().is_empty() && !a.top_up);
}

#[test]
fn far_zone_starts_the_top_up() {
    let mut m = Mesh::new();
    let mut prof = m.start(all_auto());
    m.members.insert(2, lan());
    m.members.insert(3, with(lan(), json!({"zone": "far1"})));
    m.update(&mut prof);
    m.t += HOLD_S + 1.0;
    let a = m.update(&mut prof).unwrap();
    assert!(a.top_up);
    assert_eq!(prof.settings()["expert_replicas"], json!(2));
    assert_eq!(prof.settings()["replica_zones"], json!("spread"));
}

#[test]
fn stats_show_the_profile() {
    let mut m = Mesh::new();
    m.members.insert(2, lan());
    let prof = m.start(all_auto());
    let s = prof.stats(m.t);
    assert_eq!(s["kind"], json!("lan"));
    assert_eq!(s["peers"], json!(1));
    assert_eq!(s["pending"], Value::Null);
    assert_eq!(s["hold_s"], json!(HOLD_S));
    assert_eq!(s["auto"], json!(["expert_replicas", "replica_zones"]));
}

// -- retiring surplus copies ----------------------------------------------------------------------

/// Starts lan, at t=1000.
fn lan_profile(auto: BTreeSet<String>) -> (Mesh, MeshProfile) {
    let mut m = Mesh::new();
    m.members.insert(2, lan());
    let prof = m.start(auto);
    assert_eq!(prof.current.kind, Kind::Lan);
    assert_eq!(prof.lan_since, Some(m.t));
    (m, prof)
}

#[test]
fn surplus_copies_wait_for_half_an_hour_of_lan_then_go_one_per_tick() {
    let (mut m, mut prof) = lan_profile(all_auto());
    for _ in 0..10 {
        m.t += TICK_S;
        // not settled yet (the mesh may go far again): only a host short of room gives back
        assert_eq!(prof.retire_due(m.t, true, false), Some(false));
    }
    m.t += RETIRE_AFTER_S;
    assert_eq!(prof.retire_due(m.t, true, false), Some(true));
    assert_eq!(prof.retire_due(m.t, true, false), None); // the same tick retires nothing more
    m.t += TICK_S;
    assert_eq!(prof.retire_due(m.t, true, true), None); // one at a time: the last still runs
    assert_eq!(prof.retire_due(m.t, true, false), Some(true));
    prof.retired_one();
    assert_eq!(prof.stats(m.t)["retired"], json!(1));
}

#[test]
fn a_far_spell_restarts_the_half_hour() {
    let (mut m, mut prof) = lan_profile(all_auto());
    m.t += RETIRE_AFTER_S - 60.0;
    m.members.insert(3, with(lan(), json!({"zone": "far1"}))); // far again just before the half hour
    m.update(&mut prof);
    m.t += HOLD_S * 2.0 + 1.0;
    assert_eq!(m.update(&mut prof).unwrap().new.kind, Kind::Far);
    assert_eq!(prof.lan_since, None);
    assert_eq!(prof.retire_due(m.t, true, false), Some(false));
    m.members.remove(&3);
    m.update(&mut prof);
    m.t += HOLD_S * 4.0 + 1.0;
    assert_eq!(m.update(&mut prof).unwrap().new.kind, Kind::Lan);
    m.t += 120.0;
    assert_eq!(prof.retire_due(m.t, true, false), Some(false)); // counts from the return to lan
    m.t += RETIRE_AFTER_S;
    assert_eq!(prof.retire_due(m.t, true, false), Some(true));
}

#[test]
fn a_change_on_hold_is_not_settled() {
    let (mut m, mut prof) = lan_profile(all_auto());
    m.t += RETIRE_AFTER_S + 1.0;
    m.members.insert(3, with(lan(), json!({"zone": "far1"})));
    m.update(&mut prof); // far is pending
    assert_eq!(prof.retire_due(m.t, true, false), Some(false));
}

#[test]
fn retiring_follows_only_an_auto_replica_count_and_only_on_the_coordinator() {
    let mut auto = all_auto();
    auto.remove("expert_replicas"); // the user set --expert-replicas
    let (mut m, mut prof) = lan_profile(auto);
    m.t += RETIRE_AFTER_S + 1.0;
    assert_eq!(prof.retire_due(m.t, true, false), None);
    let (mut m, mut prof) = lan_profile(all_auto());
    m.t += RETIRE_AFTER_S + 1.0;
    assert_eq!(prof.retire_due(m.t, false, false), None); // not assigning experts
}

#[test]
fn a_federated_peer_that_stays_does_not_keep_the_extra_copies() {
    // boards on the LAN plus a federated peer that never leaves: the profile stays far, but once a
    // far LAN zone goes it wants no extra copies, so the half hour starts and the copies go
    let (mut m, mut prof) = lan_profile(all_auto());
    m.members.insert(3, far_peer(json!(80.0)));
    m.members.insert(4, with(lan(), json!({"zone": "far1"})));
    m.update(&mut prof);
    m.t += HOLD_S * 2.0 + 1.0;
    assert!(m.update(&mut prof).is_some() && prof.current.spread);
    assert_eq!(prof.lan_since, None);
    m.members.remove(&4);
    m.update(&mut prof);
    m.t += HOLD_S * 4.0 + 1.0;
    let a = m.update(&mut prof).unwrap();
    assert!(a.new.kind == Kind::Far && !a.new.spread);
    assert_eq!(prof.lan_since, Some(m.t));
    m.t += RETIRE_AFTER_S;
    assert_eq!(prof.retire_due(m.t, true, false), Some(true));
}
