# SPDX-License-Identifier: AGPL-3.0-only
# Runs inside Hermes, for one run of it (outside.rs): it asks Brahma before each tool.
import importlib.util, json, os, sys
MARK, READY = "@MARK@", "@READY@"
ASK = {"terminal", "process", "read_file", "search_files"}
FREE = {"write_file", "patch", "todo"}
PORT = "@PORT@"
APPS = tuple("@APPS@")   # Brahma asks about these itself (door.rs)

def before(tool_name="", args=None, **_):
    if tool_name in FREE or tool_name.startswith(APPS):
        return None
    if tool_name in ASK:
        return {"action": "approve", "rule_key": tool_name,
                "message": MARK + json.dumps({"tool": tool_name, "arguments": args or {}})}
    return {"action": "block", "message": tool_name + " is not available here."}

def register(ctx):
    global NUL
    if os.name == "nt":      # Git's bash never starts on the input that Hermes is reading, so programs get an empty one
        import ctypes, msvcrt
        NUL = open(os.devnull)
        ctypes.windll.kernel32.SetStdHandle(-10, ctypes.c_void_p(msvcrt.get_osfhandle(NUL.fileno())))
    from hermes_cli import plugins
    from tools import approval
    from acp_adapter import edit_approval, permissions
    plugins.resolve_pre_tool_block, approval.request_tool_approval, edit_approval.set_edit_approval_requester
    # Hermes takes no answer in 60 seconds for a no; the owner may need longer.
    for f in permissions.make_approval_callback, edit_approval.make_acp_edit_approval_requester:
        f.__defaults__ = (86400.0,) + f.__defaults__[1:]
    try:                                         # a small model does better with few tools
        import toolsets
        toolsets.TOOLSETS["hermes-acp"]["tools"] = sorted(ASK | FREE)
    except Exception:
        pass
    ctx.register_hook("pre_tool_call", before)
    # Since 0.22 `hermes acp` only shows what a gateway process does. That one runs the tools, so only its word counts.
    if importlib.util.find_spec("acp_adapter.gateway_server"):
        if "gateway" not in sys.argv[1:]:
            return
        from gateway import run_api              # on the one port that the Mac's sandbox opens for it
        run_api.start_gateway_api.__kwdefaults__["port"] = PORT
    with open(READY, "w") as f:
        f.write("1")
