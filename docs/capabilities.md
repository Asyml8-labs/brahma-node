# Capabilities

A capability is one of Brahma's in-the-box features that you can turn on and off on a machine.
This doc covers how to switch them, what Brahma Perception (vision and hearing) does when it is
off, and how to add a capability. It is for users who manage Settings and for developers who add
capabilities.

The framework (`brahma/capabilities/`) is how more capabilities are added, by Brahma itself or by
an installed package. The first one is Brahma Perception.

## Turning capabilities on and off

Open Settings at `/settings`. You can reach it from:

- the cog at the bottom of the chat's chats pane, which opens it beside the chats;
- Settings in the nav at the top of the node's other pages;
- `brahma open settings`.

Or use the CLI. List capabilities and their state:

```bash
brahma capabilities
```

Turn a part off:

```bash
brahma capabilities disable perception.vision
```

Turn a capability on:

```bash
brahma capabilities enable perception
```

A reference is a capability (`perception`) or one of its parts (`perception.vision`,
`perception.hearing`). A part is on only while its capability is on. Turning a part on also turns
its capability on.

### Where switches are saved

Switches are saved in `~/.brahma/settings.json` (0600). It is a file separate from
`config.json`, so `brahma init` never rewrites them. `BRAHMA_SETTINGS` points to another file.

- A missing entry means the capability's default.
- If the file exists but cannot be read, every capability is off until it is fixed or removed
  (fail closed). A damaged file never turns the camera back on.

The node, its dashboard and the senses host read the file on every request, cached by its
modification time. So a change takes effect at once, with no restart. Chat pages that are already
open show the change when reloaded.

## Brahma Perception

On by default, with both parts on.

| Part | What it is | Docs |
|---|---|---|
| `perception.vision` | The camera button in chat: looks, find, read text, watch | [vision.md](vision.md) |
| `perception.hearing` | The microphone (direct and ambient listening), speech-to-text, and spoken replies | [voice.md](voice.md) |

Turning the capability on does not turn the camera or microphone on.

- The camera still waits for you to click the camera icon in the chat's message box (next to Send), or tick Camera on
  while this page is open in Settings.
- The microphone waits for you to start voice, unless you have ticked Start listening when Brahma
  opens there (off by default).

Turning a part off stops it everywhere:

| Where | Vision off | Hearing off |
|---|---|---|
| Chat page | the camera script is not loaded, so the senses icons next to Send have no camera icon; the Camera section of Settings says the camera is turned off | the microphone and speaker icons of the senses pill (the pill stays for the camera), the listening mode, the orb and the Voice section of the Settings dialog are hidden; no spoken replies are asked for |
| Dashboard routes | `/senses/eyes.js` and `/api/senses/eyes/*` answer 403 `capability_off` | `/api/senses/*` (other than eyes and the shared heartbeat) answers 403 |
| `/api/chat` | a camera look is not attached | `speak`, `ambient` and `voice_input` are ignored |
| Senses host | refuses the eyes plugin's ops; a page heartbeat cannot ask for the camera | refuses microphone and speech ops; stops listening and clears the room transcript within a second |
| Camera gate | the eyes plugin closes the camera within half a second | |
| Mesh | `vision_call` is refused | `speech_stt`, `speech_tts` and `speech_status` are refused |
| Graph | this node's vision facts are removed | speech placement facts are removed; new model graphs leave out speech models |
| Telemetry | | no microphone or speaker names, no speech model list |
| CLI | `brahma senses eyes look\|watch` exit with a hint (`doctor` still works) | `brahma senses say\|test-mic` exit with a hint |

While a part is off, turning things off is always allowed: pausing, stopping playback, clearing
the room transcript.

## Photos and recordings

On by default, with both parts on. Each part does nothing until its model is added, with the Add
button in Settings or `brahma models add vision|audio` ([attachments.md](attachments.md)).

| Part | What it is |
|---|---|
| `attachments.photos` | Describes attached pictures and reads the text in them |
| `attachments.recordings` | Turns speech in attached audio and video into text |

With a part off, its model is not used and the chat gets the file's size, length and format only.

## Adding a capability

A capability is a `Capability` object. It declares what it owns. Brahma's core refuses each of
those surfaces while the capability or the part is off, before any of the capability's code runs.

```python
from brahma.capabilities import Capability, Part

CAPABILITY = Capability(
    id="weather",                         # lowercase letters, digits and _
    title="Weather",
    summary="Local forecasts in chat.",
    parts=(Part("radar", "Radar", "Rain radar tiles"),),
    default=True,                         # honoured for built-ins only; see below
    docs="docs/weather.md",
    routes={"/api/weather/": "", "/api/weather/radar": "radar"},   # dashboard URL prefix -> part
    control_ops={"weather_get": ""},      # mesh Control op -> part
    host_plugins={},                      # senses host plugin name -> part
    page_scripts={"weather/chip.js": ""}, # loaded by the chat page while on
    http=handle,                          # (handler, "get"|"post", port) -> True if it served the route
    graph_facts=facts,                    # (node_id, enabled_parts, state) -> set of triples
    doctor=status,                        # () -> {part id: short status} for Settings
)
```

`""` as a part means the whole capability. A route is matched by its longest prefix.
The front serves the voice and camera routes and their mesh ops itself and checks their parts there
(`native/dataplane/src/senses/`).

| Field | Enforced by | What happens while off |
|---|---|---|
| `routes` | `dashboard._capability_route`, after the same-machine check | 403 `{"error": "capability_off", "capability", "message"}` |
| `control_ops` | `node.Control`, before the op's handler | a refusal (`CapabilityOff` is a `PermissionError`) |
| `host_plugins` | the senses host | refused, except `status`, `pause`, `watch_stop`; a heartbeat is passed on with `want: false` |
| `page_scripts` | `chat_page.render` | the script tag is left out |
| `http` | `capabilities.serve_http` | not called |
| `graph_facts` | `coordinator.sync_placement_facts` | the facts are removed from the graph |
| `doctor` | the Settings page and `brahma capabilities` | (always shown) |

Two capabilities cannot claim the same route prefix, Control op or host plugin: registration
fails. Code that is not one of these surfaces checks for itself:

```python
from brahma import capabilities
if capabilities.enabled("weather.radar"):
    ...
capabilities.require("weather")      # raises CapabilityOff (a PermissionError) while it is off
```

### Built in, or installed

A built-in capability is a module listed in `capabilities.BUILTIN` that defines `CAPABILITY`.
Brahma Perception is `brahma/capabilities/perception.py`. A built-in may default to on.

An installed capability comes from another Python package, through the entry point group
`brahma.capabilities`:

```toml
[project.entry-points."brahma.capabilities"]
weather = "brahma_weather:CAPABILITY"
```

The entry point may also name a function that returns the `Capability`.

An installed capability always starts off, whatever its `default` says. It stays off until the
user turns it on in Settings or with `brahma capabilities enable weather`. Settings marks it
"installed extension".

One that fails to load, or that claims a surface another capability owns, is skipped and logged.
Installed capabilities run inside the node with the node's permissions. Install only packages you
trust.

## Files

| File | What it holds |
|---|---|
| `brahma/capabilities/__init__.py` | `Capability`, `Part`, the registry, settings, and the lookups the core calls |
| `brahma/capabilities/perception.py` | Brahma Perception |
| `native/dataplane/src/pages/settings.html` | the owner's sections of Settings, a view of the chat page that `/settings` opens (put together in pages.rs) |
| `tests/test_capabilities.py` | defaults, settings, extensions, and every enforcement point above |
