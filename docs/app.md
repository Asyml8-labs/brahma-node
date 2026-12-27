# Brahma as an app

**Status (2026-11-23): built; the manifest, icons and page tags are tested, and the chat page was
checked at phone width in a browser on a Mac. Installing has not yet been tried on a real Mac
browser, a PC, an Android phone or an iPhone.**

A node's chat can be installed as an app: its own window, its own icon, no browser bars. The app
is the chat page the node already serves (`brahma/appinstall.py` adds a web app manifest and
icons to every page). It is not a second program and it does not run a model: it needs to reach
a node, and it shows nothing when it cannot.

| Device | Reaches | Install |
|---|---|---|
| Mac running a node | `brahma open` (127.0.0.1) | Chrome or Edge: the install icon in the address bar, or menu > Cast, save and share > Install page as app |
| Windows PC | a node's team address | Chrome or Edge: the same install icon |
| Android phone or tablet | a node's team address | Chrome: menu > Add to Home screen > Install |
| iPhone or iPad | a node's team address | Safari: Share > Add to Home Screen |

The team address is the node served over HTTPS with sign-in ([sign-in.md](sign-in.md)). Browsers
install an app only from HTTPS or from 127.0.0.1, so a plain `http://` LAN address will not offer
it.

## Limits

* **The Mac app locks when the node restarts.** The page on 127.0.0.1 needs the launch key
  ([sign-in.md](sign-in.md)), which changes at every start (it is kept when the node restarts
  itself, for example after a model change). Run `brahma open` again; the
  installed Chrome or Edge app shares that browser's cookie and opens. An app made with Safari's
  Add to Dock keeps its own cookies and stays locked, so use Chrome or Edge on the Mac itself.
* **No node on Windows, Android or iOS.** Those devices are screens for a node elsewhere.
  Phones and tablets can also lend compute to a node with the separate device apps
  ([devices.md](devices.md)).
* **Nothing works offline**, and there are no notifications.
* **Not in the app stores.** That needs native wrappers, signing accounts and review.

## What is public

`/app/manifest.webmanifest`, `/app/icon-192.png` and `/app/icon-512.png` are answered without
the launch key or sign-in, because browsers fetch them without cookies. They hold the name
"Brahma", two colours and the logo. The 127.0.0.1 Host check still applies to them.
