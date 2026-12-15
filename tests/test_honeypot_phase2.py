import pytest

from honeypot.controller import HoneypotController
from honeypot.lifecycle import InvalidTransition, check_transition
from honeypot.policies import decide_action, load_profiles, select_decoy_profile

P = load_profiles()
HIGH, MED, LOW = 0.8, 0.5, 0.1


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


def test_valid_and_invalid_transitions():
    for a, b in [(None, "PREPARED"), ("PREPARED", "ACTIVE"), ("ACTIVE", "ROTATED"), ("ROTATED", "ACTIVE"), ("ACTIVE", "DEACTIVATED")]:
        check_transition(a, b)
    for a, b in [(None, "ACTIVE"), ("PREPARED", "ROTATED"), ("ACTIVE", "PREPARED"), ("DEACTIVATED", "ACTIVE"), ("ACTIVE", "ACTIVE")]:
        with pytest.raises(InvalidTransition):
            check_transition(a, b)


def test_profiles_have_required_metadata():
    assert {"SSH_DECOY", "HTTP_DECOY", "FTP_DECOY", "GENERIC_DECOY"} <= set(P)
    for p in P.values():
        assert p["service"] and p["banner"] and p["port"] and p["risk_suitability"] and p["activation_policy"] and p["simulated"]


def test_profile_loading_validates(tmp_path):
    f = tmp_path / "p.json"; f.write_text('{"X": {"service": "S"}}')
    with pytest.raises(ValueError):
        load_profiles(f)


def test_profile_selection_rules():
    assert select_decoy_profile("BRUTE_FORCE", P)[0] == "SSH_DECOY"
    assert select_decoy_profile("WEB_ATTACK", P)[0] == "HTTP_DECOY"
    assert select_decoy_profile("DOS", P, "MEDIUM")[0] == "FTP_DECOY"
    assert select_decoy_profile("NEW_THING", P)[0] == "GENERIC_DECOY"
    assert select_decoy_profile("BRUTE_FORCE", P, exclude=["SSH_DECOY"])[0] == "TELNET_DECOY"
    assert select_decoy_profile("WEB_ATTACK", P, exclude=["HTTP_DECOY", "HTTPS_DECOY"]) == (None, None)
    off = {k: dict(v) for k, v in P.items()}; off["SSH_DECOY"]["enabled"] = False
    assert select_decoy_profile("BRUTE_FORCE", off)[0] == "TELNET_DECOY"
    assert select_decoy_profile("DOS", P, "MEDIUM")[0] != "GENERIC_DECOY"       # GENERIC suits HIGH only


def test_policy_matrix():
    d = lambda lvl, rep=False, st="NONE", rot=0, cur=None: decide_action(lvl, "BRUTE_FORCE", rep, P, st, rot, 3, cur)
    assert d("LOW")["action"] == "MONITOR"
    assert d("MEDIUM")["action"] == "PREPARE"
    assert d("HIGH")["action"] == "ACTIVATE"
    assert d("HIGH", True, "ACTIVE", 0, "SSH_DECOY")["action"] == "ROTATE"
    assert d("HIGH", True, "ACTIVE", 0, "SSH_DECOY")["profile_name"] == "TELNET_DECOY"
    assert d("HIGH", True, "PREPARED")["action"] == "ACTIVATE"                   # cannot rotate before activation
    assert d("HIGH", True, "NONE")["action"] == "ACTIVATE"
    assert d("HIGH", True, "ACTIVE", 3, "SSH_DECOY")["action"] == "ACTIVATE"       # rotation cap
    assert d("MEDIUM", True, "ACTIVE")["action"] == "PREPARE"
    assert decide_action("HIGH", "WEB_ATTACK", True, P, "ACTIVE", 0, 3, "HTTP_DECOY")["profile_name"] == "HTTPS_DECOY"


def test_monitor_prepare_activate_rotate_lifecycle():
    c = HoneypotController(seed=1)
    r = c.handle_security_event("A", "s", "BRUTE_FORCE", LOW)
    assert r["action"] == "MONITOR" and not c.honeypots and not c.telemetry
    r = c.handle_security_event("A", "s", "BRUTE_FORCE", MED)
    assert r["action"] == "PREPARE" and r["honeypot"]["state"] == "PREPARED" and not c.telemetry
    r = c.handle_security_event("A", "s", "BRUTE_FORCE", HIGH)
    assert r["action"] == "ACTIVATE" and r["honeypot"]["state"] == "ACTIVE" and r["interaction"]
    r = c.handle_security_event("A", "s", "BRUTE_FORCE", HIGH)
    assert r["action"] == "ACTIVATE"                                              # only 1 prior interaction
    r = c.handle_security_event("A", "s", "BRUTE_FORCE", HIGH)
    assert r["action"] == "ROTATE" and r["honeypot"]["profile"] == "TELNET_DECOY" and r["honeypot"]["rotation_count"] == 1
    assert [(t["from_state"], t["to_state"]) for t in c.transitions] == [
        (None, "PREPARED"), ("PREPARED", "ACTIVE"), ("ACTIVE", "ROTATED"), ("ROTATED", "ACTIVE")]
    rot = c.rotation_history()[0]
    assert rot["from"]["profile"] == "SSH_DECOY" and rot["to"]["profile"] == "TELNET_DECOY" and rot["to"]["port"] != rot["from"]["port"]
    assert c.lifecycle_summary()["by_state"] == {"ACTIVE": 1} and len(c.honeypots) == 1


def test_rotation_cap_and_port_only_rotation():
    c = HoneypotController(seed=2, max_rotations=2)
    for _ in range(12):
        c.handle_security_event("A", "s", "WEB_ATTACK", HIGH)
    hp = next(iter(c.honeypots.values()))
    assert hp.rotation_count == 2 and hp.state == "ACTIVE"
    c2 = HoneypotController(seed=2, profiles={k: v for k, v in P.items() if k == "SSH_DECOY"})
    for _ in range(5):
        c2.handle_security_event("A", "s", "BRUTE_FORCE", HIGH)
    h2 = next(iter(c2.honeypots.values()))
    assert h2.profile_name == "SSH_DECOY" and h2.rotation_count >= 1                  # re-keyed in place


def test_telemetry_fields_and_simulation_labelling():
    c = HoneypotController(seed=3)
    r = c.handle_security_event("A", "203.0.113.5", "DOS", HIGH, event_id="evt-1", flow_features={"x": 1},
                                data_origin="DATASET_REPLAY", context={"confidence": 0.9})
    t = r["interaction"]
    for k in ("event_id", "honeypot_id", "client_id", "timestamp", "source_indicator", "targeted_service", "attack_category",
              "severity", "session_stats", "observation_type", "flow_origin", "security_event_id"):
        assert k in t
    s = t["session_stats"]
    assert s["duration_seconds"] > 0 and s["bytes_exchanged"] > 0 and "connections_opened" in s
    assert t["observation_type"] == "SIMULATED_INTERACTION" and t["flow_origin"] == "DATASET_REPLAY" and t["security_event_id"] == "evt-1"
    assert c.telemetry_for_event("evt-1") == [t] and c.has_evidence("A", "203.0.113.5") and not c.has_evidence("A", "other")


def test_per_source_tracking_and_repeated_sources():
    c = HoneypotController(seed=1)
    for _ in range(3):
        c.handle_security_event("A", "s1", "PROBE", HIGH)
    c.handle_security_event("A", "s2", "PROBE", HIGH)
    rs = {x["source_indicator"] for x in c.repeated_sources()}
    assert rs == {"s1"}


def test_deactivate_idle_expiry_and_no_reuse():
    clk = Clock()
    c = HoneypotController(seed=1, clock=clk, idle_ttl_seconds=100)
    c.handle_security_event("A", "s", "BRUTE_FORCE", HIGH)
    hp = next(iter(c.honeypots.values()))
    clk.t = 50; assert c.expire_idle() == []
    clk.t = 500; assert c.expire_idle() == [hp.honeypot_id] and hp.state == "DEACTIVATED"
    c.handle_security_event("A", "s", "BRUTE_FORCE", HIGH)                              # new honeypot, old one not reused
    assert len(c.honeypots) == 2 and sum(h.state == "ACTIVE" for h in c.honeypots.values()) == 1
    with pytest.raises(InvalidTransition):
        c.deactivate(hp.honeypot_id)


def test_every_honeypot_history_is_a_valid_path():
    c = HoneypotController(seed=5)
    for i in range(30):
        c.handle_security_event("A", f"s{i % 3}", ["DOS", "PROBE", "WEB_ATTACK", "BRUTE_FORCE"][i % 4], [MED, HIGH][i % 2])
    last = {}
    for t in c.transitions:
        check_transition(last.get(t["honeypot_id"]), t["to_state"])
        assert t["from_state"] == last.get(t["honeypot_id"])
        last[t["honeypot_id"]] = t["to_state"]


def test_real_honeypot_mode_is_refused():
    with pytest.raises(ValueError):
        HoneypotController(mode="real")
