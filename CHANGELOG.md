# Changelog

Notable changes to Brahma, in the format of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
The protocol between nodes has its own version, set in `brahma/version.py`.

## [Unreleased]

## [0.7.3173b] - 2026-12-31

### Added

- Edit, retry and delete messages in the chat. A changed message or a new reply doesn't replace the old one: the arrows
  under it go back and forth between the versions, on every device that opens the chat. Delete takes a message out of the
  saved chat and out of what the model is given, with Undo ([docs/architecture.md](docs/architecture.md)).
- Reply in a message's "..." menu: your message quotes that one, for you and for the model. A click on the quote goes back
  to the message it came from ([docs/getting-started.md](docs/getting-started.md#replying-to-a-message)).
- **Suggest a connector** on the Connectors page, and in a search that finds nothing, asks Asyml8 to add a service to the
  marketplace. Only what you type in the form is sent, when you press Send
  ([docs/connectors.md](docs/connectors.md#suggest-a-connector)).
- Brahma reads 3D models: STL, OBJ and 3MF files of up to 25 MB, attached to a chat or in a folder it may use. It measures the
  shape (size, volume, holes, gaps, overhangs) instead of reading coordinates as text, which stopped at 60,000 characters. A
  model that reads pictures also sees the shape from four sides ([docs/attachments.md](docs/attachments.md#3d-models)).
- The Mybrahma app updates itself. Twice a day it looks for a new version, downloads it while Brahma goes on working, and
  installs it once nobody has used Brahma for 5 minutes and nothing runs, then opens again as it was. Settings > Updates turns
  that off; the menu bar icon's menu then offers the new version, as before. The same switch works for a node installed with
  `install.sh`, without a restart. Linux packages (.deb and .rpm) still only offer it
  (docs/desktop.md).
- Picking a model that needs several computers switches your linked computers on this network to it too. Before, the pick
  was refused. A computer that is off, lacks the model or runs an older version is left out and named, and nothing changes
  when the rest can't run it. A computer too small for the model's dense part chats through the biggest one
  ([docs/getting-started.md](docs/getting-started.md#a-model-that-needs-several-computers)).
- Auto mode in Brahma Code's full-screen interface (Shift+Tab or `/mode`): edits run, and so do commands that only read the
  project or run its usual build and test tools. Everything else asks. What only reads runs with the project read-only
  ([docs/code.md](docs/code.md#auto)).
- The abliterated Qwen4 models are always in the chat's Experimental list. On a node that can't use one now, its line says
  why and offers the switch to Qwen4. Before, they disappeared without a word whenever another model was running
  (docs/variants.md).
- Brahma Code opens from the chat in the Mybrahma app: the button is under New chat. On a Mac it is in the File menu as
  well, and File > Set Up the brahma Command makes `brahma` work in Terminal. Until now the only way in was the menu bar
  icon, which macOS hides behind the notch when the menu bar is full
  ([docs/code.md](docs/code.md#the-full-screen-interface)).
- Brahma can hear music and other sounds. Ask "can you hear this song?" and it listens for 5 seconds, then says what it heard,
  with any words in it. It listens only when asked, on the computer, and keeps no recording. Settings adds the 7 MB model
  ([docs/voice.md](docs/voice.md#asking-what-brahma-hears)).
- You can get an activation key inside the Mybrahma app. **Email me a key** on the activation screen asks for your name and email, sends
  a 6-digit code, and then emails the key. It works the same if you signed up before and lost the key. The node's `/activate` page
  and `brahma get-key` do it too. The website's sign-up is unchanged.
- Voice works on Intel Macs: talking to Brahma, and hearing its replies.
- The website's help bot answers questions about installing Mybrahma: which file to download, the warnings a Mac or Windows
  shows for an app that isn't signed yet, and where to get a key. It reads the Downloads page, the guide and asyml8.com's
  pages from the live sites, so a site change reaches it within minutes (docs/site.md).
- A paired phone's chat is on a secure address, where the phone uses its own microphone and camera: hold the orange button,
  talk and let go. The computer gets its name under `node.mybrahma.app` and its certificate by itself once a phone is paired,
  and the phone goes there by itself when it can reach it ([docs/phone.md](docs/phone.md#the-secure-address)).
- The card for reading a web page has a third choice: Always, for that website. Settings lists the sites and takes them back.
- A picture guide inside the app: installing, chat, voice, Tools, connectors, linked computers and phones, every Settings section and every
  command. The help icon on each page and beside each Settings heading opens it at the right section. It works offline, can be searched and
  filtered, and saves as a PDF. It follows one small Brahma Code project all the way, from the spec to the merge.

### Changed

- The chat's + menu is laid out anew: files first (⌘U or Ctrl+U), then skills, connectors, plugins and devices as lists that
  open beside it, then Effort, Layers and Memory. In a saved chat it can also move the chat to a group. Typing `/` in an empty message
  opens it, and the arrow keys work in it. The connectors' tools and documents are no longer listed there: pick the service, or name it
  in your message, and Brahma chooses the tools. A connector that needs a new sign-in shows in the menu
  ([docs/connectors.md](docs/connectors.md#in-the-chat)).
- Brahma Code's review knows what a change is for: it gets the task, the task's tests and the news that they passed, not the diff
  alone. A small model used to turn tested work down for tests it could not see. A task's tests are also run by name, because the
  whole suite fails while other pieces of a batch are not written yet.
- Ask about the camera and a model that reads pictures, such as Qwen4 35B, gets the camera's picture itself, not only a report of
  it. When the camera is on but gave no picture, the model is told so.
- Settings > Models says what each model is good at and where it is weaker. A glowing green light marks a downloaded and active
  model, a glowing yellow one a model that runs split across your devices, and an icon opens the model's page on the leaderboard.
- Intel Macs run the same PyTorch release as other computers (2.15.0), with current numpy and transformers. PyPI has none for them after
  2.2.2, so Brahma packs its own from conda-forge's build (`scripts/intel_mac_torch.py`).
- filelock moves to 4.7.0 and transformers to 5.25.0.
- serde_json moves to 1.0.157 and, on Linux, zbus to 5.19.2.
- The Network page no longer draws a computer whose place isn't known floating beside the globe. It is named above the globe, under
  **Place not known**. Other Mybrahma users' computers are called "Someone else's computer", have their own count and are in the side panel.
- The Network page's Nodes and Links tabs list your computers that have not joined, each with the reason, and time the round
  trip to each computer on your network. Where there is no figure they say why. The Links tab no longer asks for a prompt to
  fill it: each computer answers its own chats when the model fits.
- Brahma no longer asks for the same page twice in a reply, or repeats steps that bring nothing new: it answers with what it has.
  A page that only a web browser can show (Google Maps) says so, and so does a command that printed nothing.
- The Network page lists this computer and the others on your network together, under "LAN · 3 computers", instead of this one in a
  table of its own.
- A computer is named with its node number, "Studio (12602)", everywhere a name shows: the Network page and its list of your devices,
  Settings, the computers found on your Wi-Fi, Live view, Explore, the dashboard, a reply's trace, the node log, `brahma lan`,
  `brahma status` and `brahma device list`. Phones and tablets have no node number, so they show just their name.

### Fixed

- The PostgreSQL, Microsoft Learn, Stripe, Chroma, Qdrant, Elasticsearch and DuckDB connectors start again.
- A long reply takes less memory: Brahma no longer keeps a record of every expert each word used until the reply ends.
- After an ordinary reply that says it can't look something up, Brahma offers to. The page took the normal end of a reply
  for a reply that was cut off, so with a real model the offer never came.
- `search_files` searches a file when the model names one. It took the file for a folder and found nothing.
- Brahma's voice reads temperatures and times the way people say them. "46 F" is "46 degrees Fahrenheit", not "46 eff", and
  "7:05 PM ET" is "seven oh five PM Eastern Time", not "seven, zero five PM et". Ranges such as "5-7 PM" get their "to". Every
  voice does it, and the chat's text stays as written ([docs/voice.md](docs/voice.md#temperatures-and-times)).
- A reply that fails in the chat says why. The reason used to disappear as soon as it was shown.
- You can always pick another model. The model list refused every switch while another of your computers was in the mesh, and
  locked itself until a newly picked model had loaded. Each computer runs its own model, so only a model that needs their
  memory together is refused, with the reason.
- A catalog model shows its measured memory figure whatever its folder is called. Qwen4 version 2 showed 26 GB beside version
  1's 37 GB, so a 32 GB computer was told it would run fully in memory. The memory still missing for a model that is too big now
  counts the linked computers.
- An abliterated model whose files are missing or damaged says so, and how to get them again.
- With Tools on, a model that reads pictures (Qwen4 35B) gets the camera's picture, and can look at the windows of your apps. It
  always got the text report alone: the tools could not find out that it reads pictures.
- A request the dashboard refuses gets the refusal. On Windows the caller could get a dropped connection instead, because the
  dashboard closed it before it had read the request's body.
- Asked how to install, Brahma gives the download page and the public source code. It named one-line commands that don't exist.
- The Browser connector's first page has a minute to open instead of 20 seconds: on a slow or busy computer the browser itself
  can take half a minute to start.
- Web Fetch, Time, Memory and Browser work on a computer with nothing else installed. The desktop app carries uv, Node.js,
  these servers and, on macOS and Linux, a browser for computers without Chrome or Edge. Every other connector that runs
  on the computer finds uv and Node.js there too. On Intel Macs, Python connectors no longer need a Rust compiler.
- OpenCode answers on a computer without a GPU. It gives up on a model that says nothing for 5 minutes and asks again from the
  start, and its long first message can take longer than that to read. Brahma now says every 30 seconds that it is working.
- Sites you sign in to in the Browser connector's window stay signed in. They were forgotten when the window closed, after
  5 minutes without use. On Linux the window now shows.
- Scanning the code in Settings > Use on your phone opens the chat. The phone was added on the computer but told to pair first,
  because its browser holds the pairing back from a page another app opened, the camera here. A link preview no longer uses up
  the code, and a paired phone can open the chat from a link in another app.
- A paired phone can look things up. Asked for tomorrow's weather, its chat said it had no tools; now it shows the same card as
  on the computer, with the text of the search. The mic button on a phone showed "HTTP 404"; now it opens the keyboard and says
  to use the microphone there, because phone browsers keep theirs from this page. Replies can be spoken on the phone.
- Adding the live camera or the voice models no longer stops at the first lost connection. It tries again, carries on from what
  has arrived, and if it has to give up it says so in plain words.
- Intel Macs describe photos and the pictures of a video again. ONNX Runtime 1.23, the last version for Intel Macs, couldn't
  open the photo model with one of its optimizers on, so the model opens without it there.
- Photos stored turned, as iPhones often store them, open on Intel Macs. The system tried to write a file while turning them, which
  the file reader may not do, and that ended the reader.
- With location turned off (`BRAHMA_GEO=off`) the app still sent the computer's time zone to Mybrahma, so other people's maps showed its
  city. Now neither leaves the computer, and the next check-in takes the city off the map.
- One of your computers that is on your network was drawn and counted twice on the Network page ("Your node 4" with three).
- A Windows computer in India, Ukraine, Argentina, Greenland, Nepal, Myanmar or most of Indiana had no place on the globe, because Windows
  uses an old name for the time zone.
- With Tools on and a large folder chosen, such as all of Documents, a command could sit at "Working" for minutes and Stop did
  not end it. Brahma looks through the folder for keys and passwords before a command runs. That now ends with Stop, is done
  once for each reply in a large folder instead of before every command, and gives up after a minute with a plain message.
- Brahma no longer runs commands that do nothing (`echo ok`) when it has no tool for a question. It answers in words.
- "What is the route and travel time to the airport?" gets the card that offers to look it up. When Brahma asks "Where from?" and
  you answer, the card has your question and your answer in it.
- A chat no longer ends with "The agent did not say that it stopped."
- On a computer that follows another's mesh, the Network page showed the others as "unknown hardware" with no status, memory or
  load, because it never asked the mesh's coordinator for them.
- The node log says which computer called, and how the call ended: hung up without a word (often a firewall, antivirus or VPN), or refused.
- On Intel Macs with the firewall on, other computers and phones could not reach Mybrahma, even when it was on the firewall's allowed
  list, because the programs inside the app had no signature. The Mac build now signs them and checks that each one is signed.
- A computer that hears no multicast (a router or firewall that drops it one way) no longer runs alone while the others count it
  in and keep giving it experts it never confirms: they send it their beacons directly.
- Two computers could both run the mesh for one model, when one joined with another model and then changed it. Each gave the other
  work and took it back every 30 seconds. Now the one with the higher node number steps down and restarts as a member.
- A node installed with `install.sh` that places the experts of its mesh, as a single computer does, never updated itself:
  its own look at the store every 2 minutes counted as use, so 5 quiet minutes never came.

### Known issues

- On a computer without the optional sound recognition, Brahma can say it can't hear you when you ask "can you hear me?"
  out loud. It does hear you.
- On a Windows PC without Microsoft's Visual C++ Redistributable, the Chroma and Qdrant connectors don't start. Many PCs
  already have it. If yours doesn't, install the x64 version from Microsoft's website, then try the connector again.
- A long answer can have a stray foreign word in it.

## [0.7.3096b] - 2026-12-27

### Added

- A kitten on the chat's message box: it sleeps, and plays with a ball of yarn while Brahma writes a reply.

## [0.7.3094b] - 2026-12-27

First public release of the source.
