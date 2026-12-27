# SPDX-License-Identifier: AGPL-3.0-only
"""brahma/usage.py: feature-use counts for the Mybrahma heartbeat."""
import threading

import pytest

from brahma import usage
from brahma.mybrahma.store import CERT, DIR


@pytest.fixture
def tmp_path(tmp_path):
    """A home whose node is activated."""
    (tmp_path / DIR).mkdir()
    (tmp_path / DIR / CERT).write_text("x")
    return tmp_path


def test_requests_map_to_features_and_polling_does_not_count():
    assert usage.for_request("POST", "/api/models/switch") == "model_switch"
    assert usage.for_request("POST", "/api/chat") is None         # the front counts it (usage.rs)
    assert usage.for_request("GET", "/chat?x=1") == "chat_page"
    assert usage.for_request("GET", "/network/") == "network"
    assert usage.for_request("GET", "/api/state") is None
    assert usage.for_request("GET", "/api/chat") is None          # only a POST is a chat message
    assert usage.for_request("GET", "/chatter") is None


def counts(h):
    return usage.take(h)[0]


def drain(h):
    """Every count left, as successive acknowledged heartbeats would send them."""
    total = {}
    while True:
        use, batch = usage.take(h)
        if not batch:
            return total
        for k, n in use.items():
            total[k] = total.get(k, 0) + n
        usage.done(h, batch)


def test_take_counts_valid_names_and_done_drops_only_that_batch(tmp_path):
    h = str(tmp_path)
    assert usage.take(h) == ({}, None)
    for f in ("chat", "chat", "search", "../etc", "", None, "UPPER"):
        usage.bump(f, h)
    use, batch = usage.take(h)
    assert use == {"chat": 2, "search": 1} and batch
    usage.bump("explore", h)                                         # used while the heartbeat was out
    assert usage.take(h) == (use, batch)                             # not done yet: the same batch, same id
    usage.done(h, "someone-else")                                    # another batch's answer changes nothing
    assert usage.take(h) == (use, batch)
    usage.done(h, batch)
    assert counts(h) == {"explore": 1}
    assert drain(h) == {"explore": 1} and not (tmp_path / usage.LOG).exists()


def test_a_lost_reply_or_crash_resends_the_same_batch_id(tmp_path):
    """The mothership stored the batch but the node never heard (or crashed before done): the resend carries
    the same id, which the mothership does not add again, and nothing is lost."""
    h = str(tmp_path)
    usage.bump("chat", h)
    first = usage.take(h)                                            # sent; the reply is lost
    usage.bump("chat", h)
    assert usage.take(h) == first                                    # sent again as the same batch
    usage.done(h, first[1])
    assert drain(h) == {"chat": 1}


def test_a_big_backlog_goes_out_in_bounded_batches(tmp_path):
    h = str(tmp_path)
    (tmp_path / usage.LOG).write_bytes(b"search\n" * 30_000 + b"\xff\xfe\nchat\n")    # damage is skipped
    use, _ = usage.take(h)
    assert sum(use.values()) <= usage.MAX_BATCH // len(b"search\n") + 1
    assert drain(h) == {"search": 30_000, "chat": 1}


def test_a_full_log_stops_counting_until_it_drains(tmp_path, monkeypatch):
    h = str(tmp_path)
    monkeypatch.setattr(usage, "MAX_LOG", 20)
    for _ in range(10):
        usage.bump("chat", h)
    assert (tmp_path / usage.LOG).stat().st_size <= 20 + len("chat\n")
    drain(h)
    usage.bump("search", h)
    assert drain(h) == {"search": 1}


def test_an_append_waits_for_take_and_lands_after(tmp_path):
    h = str(tmp_path)
    usage.bump("chat", h)
    with usage._log_lock(h):                                         # take() reading, as another process would
        t = threading.Thread(target=usage.bump, args=("search", h))
        t.start()
        t.join(0.2)
        assert t.is_alive() and counts(h) == {"chat": 1}             # the append waits; reentrant for this thread
    t.join(5)
    assert drain(h) == {"chat": 1, "search": 1}


def test_off_waits_for_a_heartbeat_in_flight(tmp_path):
    h = str(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    usage.bump("chat", h)
    with usage.heartbeat_lock(h):                                    # a heartbeat holding its counts
        off = threading.Thread(target=usage.set_enabled, args=(False, h))
        off.start()
        off.join(0.2)
        assert off.is_alive() and usage.enabled(h) and counts(h) == {"chat": 1}
    off.join(5)
    assert not usage.enabled(h) and usage.take(h) == ({}, None)


def test_off_stops_counting_and_deletes_unsent_counts(tmp_path):
    h = str(tmp_path)
    (tmp_path / "config.json").write_text('{"mesh_key": "k"}')
    usage.bump("chat", h)
    usage.set_enabled(False, h)
    usage.bump("chat", h)
    assert usage.take(h) == ({}, None) and not usage.enabled(h)
    assert '"mesh_key": "k"' in (tmp_path / "config.json").read_text()   # the rest of config.json is kept
    usage.set_enabled(True, h)
    usage.bump("chat", h)
    assert counts(h) == {"chat": 1}


def test_only_an_activated_node_counts(tmp_path):
    h = str(tmp_path)
    (tmp_path / DIR / CERT).unlink()
    usage.bump("chat", h)
    assert usage.take(h) == ({}, None) and not (tmp_path / usage.LOG).exists()


def test_an_unreadable_config_counts_nothing_and_is_never_overwritten(tmp_path):
    h, bad = str(tmp_path), '{"mesh_key": "k", "usage_stats": false'
    (tmp_path / "config.json").write_text(bad)
    usage.bump("chat", h)
    assert not usage.enabled(h) and usage.take(h) == ({}, None)
    for on in (True, False):
        with pytest.raises(ValueError):
            usage.set_enabled(on, h)
    assert (tmp_path / "config.json").read_text() == bad


@pytest.mark.parametrize("leave", ["off", "unpair"])
def test_a_bump_waiting_on_the_lock_counts_nothing_after_off_or_unpair(tmp_path, leave):
    """The bump passes its first checks, then waits; off or unpairing completes; the bump must not append."""
    h = str(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    usage.bump("chat", h)
    with usage._log_lock(h):                                         # held as another process's read would
        t = threading.Thread(target=usage.bump, args=("search", h))
        t.start()
        t.join(0.2)
        assert t.is_alive()                                          # past its first checks, waiting
        if leave == "off":
            usage.set_enabled(False, h)
        else:                                                        # what Agent._left does
            (tmp_path / DIR / CERT).unlink()
            usage.discard(h)
    t.join(5)
    assert not t.is_alive() and not (tmp_path / usage.LOG).exists()
