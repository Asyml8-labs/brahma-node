# SPDX-License-Identifier: AGPL-3.0-only
import argparse
import importlib
import json
import os
import shutil

import pytest
from osmodes import has_mode


def _cli(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "home"))
    import brahma.cli as cli
    return importlib.reload(cli)


def _model(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "arch.json").write_text("{}")
    return str(d)


def test_init_writes_private_config_and_node_args(tmp_path, monkeypatch):
    cli = _cli(tmp_path, monkeypatch)
    ns = argparse.Namespace(model=_model(tmp_path), lan=False, key=None, port=47101, dashboard_port=8077,
                            cache_pct=25, model_graph="facts")
    cli.cmd_init(ns)
    cfg = json.load(open(cli.CONFIG))
    assert has_mode(cli.CONFIG, 0o600)          # holds the mesh key
    assert cfg["coordinator"] and cfg["host"] == "127.0.0.1" and cfg["node_id"] >= 1000
    assert cfg["data_dir"].endswith(os.path.join("data", "m"))          # per-model data dir
    argv = cli.node_argv(cfg)
    assert "--no-emulate" in argv and argv[argv.index("--tier") + 1] == "auto" and "--coordinator" in argv
    assert float(argv[argv.index("--model-graph-quiet") + 1]) > 0, "the first chat comes before the model's graph"
    env = cli.node_env(cfg)
    assert env["BRAHMA_CLUSTER_KEY"] == cfg["mesh_key"] and env["BRAHMA_MCAST_PORT"] == "47100"
    again = dict(cfg)
    cli.cmd_init(ns)                                                    # re-init keeps identity and key
    cfg2 = json.load(open(cli.CONFIG))
    assert cfg2["node_id"] == again["node_id"] and cfg2["mesh_key"] == again["mesh_key"]


def test_new_nodes_default_to_the_lan_and_get_the_mesh_beacon_port(tmp_path, monkeypatch):
    """A new install listens on the LAN with the automatic mesh on; the node is told the mesh's beacon
    port and its key home on the command line, whatever brahma.config read at import."""
    cli = _cli(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "lan_ip", lambda: "192.168.1.20")
    ns = argparse.Namespace(model=_model(tmp_path), lan=None, key=None, port=47101, dashboard_port=8077,
                            cache_pct=25, model_graph="off")
    cli.cmd_init(ns)
    cfg = json.load(open(cli.CONFIG))
    assert cfg["lan"] and cfg["host"] == "192.168.1.20" and cfg["lan_auto"] == "on"
    argv = cli.node_argv(cfg)
    assert argv[argv.index("--mcast-port") + 1] == "47100"
    assert argv[argv.index("--identity-home") + 1] == cli.HOME and argv.count("--identity-home") == 1
    assert argv[argv.index("--lan-auto") + 1] == "on"
    cfg["lan_auto"] = "off"
    assert cli.node_argv(cfg)[cli.node_argv(cfg).index("--lan-auto") + 1] == "off"
    assert "--lan-hidden" not in argv
    cfg["lan_hidden"] = True                                            # the Settings switch, kept by a re-init
    json.dump(cfg, open(cli.CONFIG, "w"))
    cli.cmd_init(ns)
    cfg = json.load(open(cli.CONFIG))
    assert cfg["lan_hidden"] is True and cli.node_argv(cfg)[cli.node_argv(cfg).index("--lan-hidden") + 1] == "on"
    ns.lan = False                                                      # --local-only
    cli.cmd_init(ns)
    local = json.load(open(cli.CONFIG))
    assert local["host"] == "127.0.0.1"
    assert cli.node_argv(local)[cli.node_argv(local).index("--lan-auto") + 1] == "off", "no LAN mesh off the LAN"
    ns.lan = None                                                       # a later re-init keeps it
    cli.cmd_init(ns)
    assert json.load(open(cli.CONFIG))["host"] == "127.0.0.1"


def test_join_makes_a_member_and_service_files_render(tmp_path, monkeypatch):
    cli = _cli(tmp_path, monkeypatch)
    ns = argparse.Namespace(model=_model(tmp_path), lan=True, key="Jq3vX9pL2mZk8RtW4nYc7HbE", port=47101, dashboard_port=8077,
                            cache_pct=25, model_graph="off")
    cli.cmd_init(ns)
    cfg = json.load(open(cli.CONFIG))
    assert not cfg["coordinator"] and cfg["mesh_key"] == "Jq3vX9pL2mZk8RtW4nYc7HbE" and cfg["bind_host"] == "0.0.0.0"
    assert "--coordinator" not in cli.node_argv(cfg) and "--member-ui" in cli.node_argv(cfg)
    plist = cli._plist(cfg)
    assert "<string>brahma.cli</string>" in plist and "Background" not in plist   # not throttled to E-cores
    assert "Restart=on-failure" in cli._unit()


def test_join_keeps_the_configured_ports_and_cache(tmp_path, monkeypatch):
    cli = _cli(tmp_path, monkeypatch)
    key = "Jq3vX9pL2mZk8RtW4nYc7HbE"
    cli.cmd_init(argparse.Namespace(model=_model(tmp_path), lan=False, key=None, port=5000, dashboard_port=5001,
                                    cache_pct=50, model_graph="off"))
    before = json.load(open(cli.CONFIG))
    cli.main(["join", key])
    cfg = json.load(open(cli.CONFIG))
    assert cfg["mesh_key"] == key
    assert (cfg["port"], cfg["dashboard_port"], cfg["cache_mb"]) == (5000, 5001, before["cache_mb"])


def test_brahma_logs_finds_the_linux_service_log(tmp_path, monkeypatch):
    """The Linux unit writes the same node.log the macOS service does, and brahma logs tails it."""
    cli = _cli(tmp_path, monkeypatch)
    log = os.path.join(cli.HOME, "logs", "node.log")
    unit = cli._unit()
    assert f"StandardOutput=append:{log}" in unit and f"StandardError=append:{log}" in unit
    assert "PYTHONUNBUFFERED=1" in unit                     # lines reach the file as they are written
    assert cli.logs_argv("linux") is None                   # nothing installed, nothing logged yet
    os.makedirs(os.path.dirname(log))
    open(log, "w").close()
    assert cli.logs_argv("linux") == ["tail", "-n", "80", "-f", log]
    assert cli.logs_argv("darwin") == ["tail", "-n", "80", "-f", log]


def test_join_public_never_opens_the_lan_port_on_every_interface(tmp_path, monkeypatch):
    """`brahma join KEY --public`: the plaintext LAN port binds the LAN address, not 0.0.0.0, and a
    machine whose own address is public (a VPS) is refused instead of opening it to the internet."""
    cli = _cli(tmp_path, monkeypatch)
    model = _model(tmp_path)
    ns = lambda: argparse.Namespace(model=model, lan=True, key="Jq3vX9pL2mZk8RtW4nYc7HbE", port=47101, dashboard_port=8077,
                                    cache_pct=25, model_graph="off", public=True, seed=None, relay_via=None)
    monkeypatch.setattr(cli, "lan_ip", lambda: "192.168.1.20")
    cli.cmd_init(ns())
    cfg = json.load(open(cli.CONFIG))
    assert cfg["public"] and cfg["bind_host"] == "192.168.1.20"
    argv = cli.node_argv(cfg)
    assert argv[argv.index("--bind-host") + 1] == "192.168.1.20" and "0.0.0.0" == argv[argv.index("--federation-bind") + 1]
    monkeypatch.setattr(cli, "lan_ip", lambda: "203.0.114.7")
    with pytest.raises(SystemExit, match="public internet address"):
        cli.cmd_init(ns())


def test_reinit_with_one_flag_keeps_the_rest(tmp_path, monkeypatch):
    import argparse as ap
    cli = _cli(tmp_path, monkeypatch)
    ns = ap.Namespace(model=_model(tmp_path), lan=False, key=None, port=47111, dashboard_port=8087,
                      cache_pct=10, model_graph="facts")
    cli.cmd_init(ns)
    before = cli.load_config()
    cli.cmd_init(ap.Namespace(model=None, lan=None, key=None, port=None, dashboard_port=None,
                              cache_pct=None, model_graph=None, mothership=["probe.example:47110"]))
    after = cli.load_config()
    assert after["motherships"] == ["probe.example:47110"]
    for k in ("model_dir", "port", "dashboard_port", "cache_mb", "model_graph", "node_id", "mesh_key"):
        assert after[k] == before[k], k


def test_reinit_keeps_telemetry_off(tmp_path, monkeypatch):
    import argparse as ap
    from brahma import usage
    cli = _cli(tmp_path, monkeypatch)
    cli.cmd_init(ap.Namespace(model=_model(tmp_path), lan=False, key=None, port=47111, dashboard_port=8087,
                              cache_pct=10, model_graph="facts"))
    cli.cmd_telemetry(ap.Namespace(action="off"))
    cli.cmd_init(ap.Namespace(model=None, lan=None, key=None, port=47112, dashboard_port=None,
                              cache_pct=None, model_graph=None))
    assert cli.load_config()["port"] == 47112 and usage.enabled(cli.HOME) is False


def test_reinit_keeps_the_devices_port(tmp_path, monkeypatch):
    """brahma device pair turns the devices port on; brahma init must not turn it off again."""
    import argparse as ap
    cli = _cli(tmp_path, monkeypatch)
    ns = ap.Namespace(model=_model(tmp_path), lan=True, key=None, port=47111, dashboard_port=8087,
                      cache_pct=10, model_graph="facts")
    cli.cmd_init(ns)
    cfg = cli.load_config()
    assert not cfg.get("devices_port")
    cfg.update(devices_port=47180, devices_bind="0.0.0.0")
    cli.save_config(cfg)
    cli.cmd_init(ap.Namespace(model=None, lan=None, key=None, port=None, dashboard_port=None,
                              cache_pct=None, model_graph=None))
    after = cli.load_config()
    assert after["devices_port"] == 47180 and after["devices_bind"] == "0.0.0.0"
    argv = cli.node_argv(after)
    assert argv[argv.index("--devices-port") + 1] == "47180"

def test_compact_idle_s_is_kept_and_validated():
    import pytest
    from brahma import cli
    assert ("compact_idle_s", "--compact-idle-s") in cli.PERF_FLAGS        # brahma init keeps it
    assert cli.perf_value("compact_idle_s", 120) == "120.0"
    for bad in (-1, "soon", True, float("nan")):
        with pytest.raises(SystemExit):
            cli.perf_value("compact_idle_s", bad)


def test_new_performance_keys_are_validated_and_passed():
    from brahma import cli
    assert cli.perf_value("precision_mode", "FULL") == "full"
    assert cli.perf_value("wire_policy", "auto") == "auto"
    assert cli.perf_value("torch_threads", 0) == "0" and cli.perf_value("max_sessions", 16) == "16"
    assert cli.perf_value("far_ms", 5) == "5.0"
    assert cli.perf_value("decode_batch", False) == "off" and cli.perf_value("decode_batch", "On") == "on"
    assert cli.perf_value("expert_precision", "int8") == "int8" and cli.perf_value("dense_precision", "int8") == "int8"
    for key, bad in (("expert_precision", "fp8"), ("torch_threads", 2.5), ("torch_threads", 99),
                     ("far_ms", -1), ("replica_zones", True), ("max_sessions", "x"), ("decode_batch", "fast")):
        with pytest.raises(SystemExit, match=key):
            cli.perf_value(key, bad)
    keys = {k for k, _ in cli.PERF_FLAGS}
    assert {"precision_mode", "expert_precision", "wire_policy", "torch_threads", "far_ms",
            "replica_zones", "max_sessions", "decode_batch"} <= keys


def test_every_performance_key_accepts_its_default():
    """A key config.json may hold but perf_value doesn't know fell through to the expert_replicas
    check (1 to 8), so `brahma run` exited on every start (prefix_cache_disk_mb did)."""
    import dataclasses
    from brahma import cli, config
    defaults = {f.name: f.default for f in dataclasses.fields(config.NodeConfig)}
    for key, _ in cli.PERF_FLAGS:
        if key in defaults:
            cli.perf_value(key, defaults[key])


def test_prefix_cache_mb_reaches_the_installed_node():
    """brahma init keeps it, node_argv passes it, and a bad value stops with the key's name."""
    from brahma import cli
    assert ("prefix_cache_mb", "--prefix-cache-mb") in cli.PERF_FLAGS
    assert cli.perf_value("prefix_cache_mb", 2048) == "2048.0" and cli.perf_value("prefix_cache_mb", 0) == "0.0"
    for bad in (-1, "big", True, float("nan"), float("inf"), 2_000_000):
        with pytest.raises(SystemExit, match="prefix_cache_mb"):
            cli.perf_value("prefix_cache_mb", bad)
    cfg = {"node_id": 1, "host": "127.0.0.1", "bind_host": "127.0.0.1", "port": 1, "data_dir": "d",
           "dashboard_port": 2, "model_dir": "m", "cache_mb": 64, "prefix_cache_mb": 1024}
    argv = cli.node_argv(cfg)
    assert argv[argv.index("--prefix-cache-mb") + 1] == "1024.0"
    assert "--prefix-cache-mb" not in cli.node_argv({k: v for k, v in cfg.items() if k != "prefix_cache_mb"})


def test_context_mb_reaches_the_node_and_its_token_loop():
    import types
    from brahma import cli, expertd
    assert ("context_mb", "--context-mb") in cli.PERF_FLAGS
    assert cli.perf_value("context_mb", 12288) == "12288.0" and cli.perf_value("context_mb", 0) == "0.0"
    for bad in (-1, "big", True, float("nan"), 2_000_000):
        with pytest.raises(SystemExit, match="context_mb"):
            cli.perf_value("context_mb", bad)
    argv = expertd.chat_args(types.SimpleNamespace(context_mb=12288.0, dense_threads=2, data_dir="d", node_id=1))
    assert argv[argv.index("--context-mb") + 1] == "12288.0"
    assert argv[argv.index("--kv-cache") + 1] == "fp16"


def _export(d):
    os.makedirs(os.path.join(d, "experts"), exist_ok=True)
    for f in ("arch.json", "dense.safetensors"):
        open(os.path.join(d, f), "w").write("{}")
    open(os.path.join(d, "manifest.json"), "w").write('{"brahma_format": 2}')
    open(os.path.join(d, "experts", "L0.E0.safetensors"), "w").write("x")


def test_models_add_from_a_converted_directory(tmp_path, monkeypatch):
    from brahma import cli
    src, home = tmp_path / "export", tmp_path / "home"
    _export(str(src))
    monkeypatch.setattr(cli, "HOME", str(home))
    cli.main(["models", "add", "qwen3", "--from", str(src)])
    out = home / "models" / cli.PRESETS["qwen3"]["dir"]
    assert (out / "experts" / "L0.E0.safetensors").exists()
    assert cli.find_model("qwen3") == str(out)


def test_models_add_from_refuses_an_incomplete_export(tmp_path, monkeypatch):
    import pytest
    from brahma import cli
    src = tmp_path / "half"
    os.makedirs(src)
    open(src / "arch.json", "w").write("{}")
    monkeypatch.setattr(cli, "HOME", str(tmp_path / "home"))
    with pytest.raises(SystemExit, match="not a complete Brahma export"):
        cli.main(["models", "add", "granite3b", "--from", str(src)])


def test_presets_name_their_ollama_twins():
    from brahma import cli
    assert cli.PRESETS["qwen3-235b"]["ollama"] == "qwen3:235b"
    assert all({"hub", "dir", "ram_gb"} <= set(p) for p in cli.PRESETS.values())


def test_qwen3_coder_30b_preset_has_exact_values():
    from brahma import cli
    expected = {
        "hub": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
        "dir": "qwen3-coder-30b-a3b",
        "ram_gb": 21,
        "revision": "b2cff646eb4bb1d68355c01b18ae02e7cf42d120",
    }
    assert cli.PRESETS["qwen3-coder-30b"] == expected
    assert "ollama" not in cli.PRESETS["qwen3-coder-30b"]


def test_presets_pin_a_commit_and_download_from_the_library(tmp_path, monkeypatch):
    """`brahma models add` never converts: a preset comes converted from the Brahma model library, by its
    directory name. The pinned commit names the source the library's copy was converted from."""
    import re
    from brahma import cli, library
    assert all(re.fullmatch(r"[0-9a-f]{40}", p["revision"]) for p in cli.PRESETS.values())
    seen = {}

    def fake_fetch(name, out, **kw):
        seen.update(name=name, out=out)
        raise library.LibraryError("stop before downloading")
    monkeypatch.setattr(library, "fetch", fake_fetch)
    monkeypatch.setattr(cli, "HOME", str(tmp_path / "home"))
    import pytest
    with pytest.raises(SystemExit, match="stop before downloading"):
        cli.main(["models", "add", "granite"])
    assert seen == {"name": cli.PRESETS["granite"]["dir"],
                    "out": str(tmp_path / "home" / "models" / cli.PRESETS["granite"]["dir"])}


def test_lan_peers_reach_the_node_and_survive_a_reinit(tmp_path, monkeypatch, capsys):
    """brahma lan peer add|remove|list: LAN addresses only, written to config.json, sent to the running
    node, passed to the node as --beacon-peer, and kept by brahma init and brahma join."""
    cli = _cli(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "lan_ip", lambda: "192.168.68.63")
    cli.cmd_init(argparse.Namespace(model=_model(tmp_path), lan=None, key=None, port=47101, dashboard_port=8077,
                                    cache_pct=25, model_graph="off"))
    posted = []

    def post(cfg, path, body, timeout=10):
        posted.append((path, body))
        return {"peers": body["peers"]}
    monkeypatch.setattr(cli, "_post", post)
    lan = lambda *a: cli.cmd_lan(argparse.Namespace(action="peer", target=a[0], value=a[1] if len(a) > 1 else None))
    lan("add", "192.168.68.76")
    out = capsys.readouterr().out
    assert "Added 192.168.68.76. The running node uses the new list now." in out
    assert "brahma lan peer add 192.168.68.63" in out, "tells the user to add this machine on the other one"
    lan("add", "192.168.68.76")
    assert "already" in capsys.readouterr().out
    for bad in ("8.8.8.8", "phobos.local", "192.168.68.76:47110"):
        with pytest.raises(SystemExit, match="not a LAN address"):
            lan("add", bad)
    lan("add", "10.0.0.5")
    capsys.readouterr()
    cfg = cli.load_config()
    assert cfg["beacon_peers"] == ["192.168.68.76", "10.0.0.5"]
    assert posted[-1] == ("/api/lan/peers", {"peers": ["192.168.68.76", "10.0.0.5"]})
    argv = cli.node_argv(cfg)
    assert [argv[i + 1] for i, a in enumerate(argv) if a == "--beacon-peer"] == ["192.168.68.76", "10.0.0.5"]
    lan("list")
    assert capsys.readouterr().out.split() == ["192.168.68.76", "10.0.0.5"]
    lan("remove", "10.0.0.5")
    with pytest.raises(SystemExit, match="not on the list"):
        lan("remove", "10.0.0.5")
    monkeypatch.setattr(cli, "_post", lambda *a, **k: (_ for _ in ()).throw(OSError("connection refused")))
    lan("add", "192.168.68.80")
    assert "The node uses it from its next start." in capsys.readouterr().out
    cli.cmd_init(argparse.Namespace(model=None, lan=None, key=None, port=None, dashboard_port=None,
                                    cache_pct=None, model_graph=None))
    assert cli.load_config()["beacon_peers"] == ["192.168.68.76", "192.168.68.80"], "a re-init keeps them"
    cli.cmd_join(argparse.Namespace(key="Jq3vX9pL2mZk8RtW4nYc7HbE", port=None, dashboard_port=None))
    assert cli.load_config()["beacon_peers"] == ["192.168.68.76", "192.168.68.80"], "so does brahma join"
    assert "--beacon-peer" not in cli.node_argv({**cli.load_config(), "beacon_peers": []})
    lan("remove", "192.168.68.76")
    lan("remove", "192.168.68.80")
    cli.cmd_init(argparse.Namespace(model=None, lan=None, key=None, port=None, dashboard_port=None,
                                    cache_pct=None, model_graph=None))
    assert cli.load_config()["beacon_peers"] == [], "an emptied list stays empty through a re-init"


def test_brahma_lan_says_when_a_requests_model_differs(tmp_path, monkeypatch, capsys):
    cli = _cli(tmp_path, monkeypatch)
    cli.cmd_init(argparse.Namespace(model=_model(tmp_path), lan=True, key=None, port=47101, dashboard_port=8077,
                                    cache_pct=25, model_graph="off"))
    req = {"id": "ab", "title": "phobos (7)", "host": "192.168.1.9", "code": "123 456", "models_note": None}
    st = {"on": True, "title": "deimos (8)", "mesh": "ab12", "members": 1, "requests": [req], "recent": []}
    monkeypatch.setattr(cli, "_get", lambda port, path, timeout=5: st if port == 8077 else None)
    cli.cmd_lan(argparse.Namespace(action="status", target=None))
    assert "models differ" not in capsys.readouterr().out
    req["models_note"] = "The models differ: phobos runs Granite, this node runs Qwen."
    cli.cmd_lan(argparse.Namespace(action="status", target=None))
    assert "    The models differ: phobos runs Granite" in capsys.readouterr().out


def test_brahma_lan_parses_peer_commands(monkeypatch):
    import brahma.cli as cli
    seen = {}
    monkeypatch.setattr(cli, "cmd_lan", lambda a: seen.update(vars(a)))
    cli.main(["lan", "peer", "add", "192.168.68.76"])
    assert (seen["action"], seen["target"], seen["value"]) == ("peer", "add", "192.168.68.76")
    cli.main(["lan"])
    assert seen["action"] == "status" and seen["value"] is None
def test_brahma_lan_shows_hellos_errors_and_the_hint(tmp_path, monkeypatch, capsys):
    cli = _cli(tmp_path, monkeypatch)
    cli.cmd_init(argparse.Namespace(model=_model(tmp_path), lan=True, key=None, port=47101, dashboard_port=8077,
                                    cache_pct=25, model_graph="off"))
    st = {"on": True, "title": "phobos (7)", "mesh": "ab12", "members": 1, "requests": [], "recent": [],
          "hellos": {"sent": 0, "failing": True, "heard": 0, "last_heard_s": None,
                     "last_error": {"errno": 65, "error": "[Errno 65] No route to host", "at": 1_800_000_000,
                                    "hint": "macOS refuses this app the local network (errno 65)"},
                     "hint": "macOS refuses this app the local network (errno 65)"}}
    monkeypatch.setattr(cli, "_get", lambda port, path, timeout=5: st if port == 8077 else None)
    cli.cmd_lan(argparse.Namespace(action="status", target=None))
    out = capsys.readouterr().out
    assert "Hellos: 0 sent, 0 heard from other machines." in out
    assert "Sending fails: errno 65 ([Errno 65] No route to host)" in out and "refuses this app" in out
    st["hellos"] = {"sent": 40, "failing": False, "heard": 0, "last_heard_s": None, "last_error": None,
                    "hint": "No hellos from other Brahma machines in 10 minutes. ... brahma lan peer add IP"}
    cli.cmd_lan(argparse.Namespace(action="status", target=None))
    out = capsys.readouterr().out
    assert "Hellos: 40 sent, 0 heard" in out and "brahma lan peer add IP" in out and "send" not in out.split("Hellos")[0]


def test_models_use_asks_the_running_node_to_switch(tmp_path, monkeypatch, capsys):
    """brahma models use NAME: a preset or directory name, sent to the running node's model switch,
    or written for a stopped node's next start (the desktop app switches to the bot model this way)."""
    cli = _cli(tmp_path, monkeypatch)
    cli.cmd_init(argparse.Namespace(model=_model(tmp_path), lan=None, key=None, port=47101, dashboard_port=8077,
                                    cache_pct=25, model_graph="off"))
    sent = []

    def post(cfg, path, body, timeout=10):
        sent.append((path, body))
        return {"ok": True, "restarting": True, "message": "Restarting this node to load Qwen3 30B."}
    monkeypatch.setattr(cli, "_post", post)
    cli.cmd_models(argparse.Namespace(action="use", name="qwen3"))
    assert sent[-1] == ("/api/models/switch", {"id": cli.PRESETS["qwen3"]["dir"]})
    assert "Restarting this node" in capsys.readouterr().out
    cli.cmd_models(argparse.Namespace(action="use", name="my-model/"))
    assert sent[-1] == ("/api/models/switch", {"id": "my-model"})
    monkeypatch.setattr(cli, "_post", lambda *a, **k: (_ for _ in ()).throw(OSError("connection refused")))
    with pytest.raises(SystemExit, match="not installed"):                  # a stopped node
        cli.cmd_models(argparse.Namespace(action="use", name="qwen3"))
    d = os.path.join(cli.HOME, "models", cli.PRESETS["qwen3"]["dir"])
    os.makedirs(d)
    shutil.copy(os.path.join(json.load(open(cli.CONFIG))["model_dir"], "arch.json"), d)
    before = json.load(open(cli.CONFIG))
    cli.cmd_models(argparse.Namespace(action="use", name="qwen3"))
    after = json.load(open(cli.CONFIG))
    assert after.pop("model_dir") == d and os.path.basename(after.pop("data_dir")) == cli.PRESETS["qwen3"]["dir"]
    assert after == {k: v for k, v in before.items() if k not in ("model_dir", "data_dir")}


def test_config_json_gpu_values():
    from brahma import cli
    for ok in ("auto", "CPU", "vulkan", "cuda:1", "metal:0", "rocm"):
        assert cli.perf_value("gpu", ok) == ok.lower()
    for bad in ("gpu", "vulkan:x", 1, "cuda:"):
        with pytest.raises(SystemExit):
            cli.perf_value("gpu", bad)


def test_a_lan_node_starts_on_its_current_address(tmp_path, monkeypatch):
    """The address brahma init saw goes stale when the machine moves networks; multicast on it fails with
    EADDRNOTAVAIL and the service restarts forever, so each start looks the address up again."""
    cli = _cli(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "lan_ip", lambda: "192.168.1.20")
    ns = argparse.Namespace(model=_model(tmp_path), lan=None, key=None, port=47101, dashboard_port=8077,
                            cache_pct=25, model_graph="off")
    cli.cmd_init(ns)
    cfg = json.load(open(cli.CONFIG))
    monkeypatch.setattr(cli, "lan_ip", lambda: "10.0.0.7")                  # a new Wi-Fi network
    argv = cli.node_argv(cfg)
    assert argv[argv.index("--host") + 1] == "10.0.0.7" and argv[argv.index("--bind-host") + 1] == "0.0.0.0"
    pub = dict(cfg, bind_host="192.168.1.20")                               # a public node binds its LAN address
    argv = cli.node_argv(pub)
    assert argv[argv.index("--bind-host") + 1] == "10.0.0.7"
    monkeypatch.setattr(cli, "lan_ip", lambda: "8.8.4.4")
    assert cli.node_argv(pub)[cli.node_argv(pub).index("--bind-host") + 1] == "127.0.0.1", "never a public bind"
    local = dict(cfg, lan=False, host="127.0.0.1", bind_host="127.0.0.1")
    assert cli.node_argv(local)[cli.node_argv(local).index("--host") + 1] == "127.0.0.1"


def test_console_scripts_are_named_mybrahma():
    """Verify pyproject.toml [project.scripts] uses mybrahma and mybrahma-node (the converter is its own package)."""
    import tomllib
    from pathlib import Path
    repo_root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = pyproject["project"]["scripts"]
    expected = {
        "mybrahma": "brahma.cli:main",
        "mybrahma-node": "brahma.node:main",
    }
    assert scripts == expected
