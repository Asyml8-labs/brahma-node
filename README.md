```text
         _oOOOOOOOOo_
      _OO"          "OO_
    _O"                "O_
   )O`                  `O(
  )O      qp_      ___    O(
 )O       @@@@, _@@@@      O(
 O\       "@@@@d@@@@"      /O
_O   q@@@@@P q@@p q@@qp_    O_
`O   `"@@@@L @@@P q@@@@@@   O`
 O(      _@@@@pq@@@,       )O
 `O(     @@@@P J@@@@      )O`
   "O(_                _)O"
      "OOo(________)oOO"
           `'""""'`
```

# Brahma

Brahma runs open-weight Mixture-of-Experts language models on the computers you already have.
One machine is enough to start. Add another and the two find each other. A model too big for one
machine is split between them, and one that fits runs on the machine you're using. It runs on ordinary CPUs, so you don't need a GPU or a cloud account.

A chat stays on the machine you use it from. When you link machines, only the numbers an expert
needs travel between them, over encrypted links.

This is an early release. Expect rough edges, and please report them.

The [version history](https://mybrahma.com/version-history/) lists what each version adds and fixes,
and the [Support page](https://mybrahma.com/support/#issues) lists the known issues. [CHANGELOG.md](CHANGELOG.md)
has the full detail.

## Install

On macOS 13 or newer, or Linux (x86-64 or ARM64), with 16 GB of RAM and 27 GB of free disk:

```bash
git clone https://github.com/Asyml8-labs/brahma-node.git brahma
cd brahma
./install.sh
brahma open
```

The installer builds Brahma's Rust kernels, so it needs `curl` and a C compiler. It checks for both
before it downloads anything and prints the command that installs what is missing. Then it downloads
MiniCPM5 15B (10.5 GB) from the Brahma model library, checks its signature, and starts a node that comes
back each time you log in. A machine with under 16 GB of memory gets the smaller Marco-Nano 8B. Everything
goes into `~/.brahma`, without `sudo`. An x86 processor needs AVX2, which most have had since 2013.

On Windows 10 or 11 (x64), run this in PowerShell from the checkout:

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1
```

Windows is newer and less tested. [What works there](docs/windows.md) lists the gaps.

`brahma open` opens the chat in your browser. [Getting started](docs/getting-started.md) covers
other models, voice and vision, adding machines, updating and uninstalling.

## Add a second machine

Install Brahma on it the same way. The two machines see each other on your network and show the same
6-digit code. Approve it on both and they're linked.

A linked machine that holds the whole model answers its own chats, because waiting for another machine
over Wi-Fi is much slower. A model that doesn't fit one machine is shared, and over Wi-Fi it is slow. Use a
cable if you can.

## How it works

A Mixture-of-Experts model uses only a few of its experts for each token. Brahma stores every expert
as its own small file and gives each machine a share that fits its memory, disk and processor. The
machine you chat on runs attention and the dense layers. It computes the experts itself when it holds
them all, and otherwise calls them wherever they live.
When a machine joins or leaves, its share moves.

| Directory | What it holds |
|---|---|
| `brahma/` | The node, the command line, model loading and the mesh, in Python |
| `native/` | The Rust data plane, expert kernels and web pages |
| `proto/` | The messages nodes send each other |
| `desktop/` | The Mybrahma desktop app |
| `devices/` | Android and Apple ports that lend a phone or tablet's memory |
| `tests/` | The test suite |

[Architecture](docs/architecture.md) goes through the parts in detail.

## Guides

- [Getting started](docs/getting-started.md)
- [Voice](docs/voice.md), [camera](docs/vision.md) and [attachments](docs/attachments.md)
- [The knowledge store](docs/knowledge.md), the facts Brahma keeps from your chats on your own machine
- [Connectors](docs/connectors.md), which let the chat read other tools through MCP
- [Tools and agents in the chat](docs/agents.md), and [Hermes and OpenCode](docs/agents-outside.md) through it
- [Computer use](docs/computer-use.md), letting an agent work in your other apps, and how to stop it
- [Coding agents](docs/code.md) with Brahma as the model
- [Running nodes](docs/node-operators.md) and [linking them over the internet](docs/federation.md)
- [Phones and tablets](docs/devices.md)
- [Sign-in for a shared node](docs/sign-in.md)

## Models

`brahma models list` shows what you can run, and `brahma models add NAME` downloads one. Brahma
downloads models already converted to its format and refuses any that aren't signed by a key it
trusts. The converter isn't part of this repository. Each model keeps its own license.

## Help and security

Open an issue here for a bug or a question. Report a vulnerability privately, as
[SECURITY.md](SECURITY.md) describes. [CONTRIBUTING.md](CONTRIBUTING.md) covers building from source
and sending changes.

## License

Brahma is free software under the GNU Affero General Public License, version 3 only
([LICENSE](LICENSE), [NOTICE](NOTICE)). If you run a modified Brahma as a network service, you must
offer its users your source. Companies that can't meet those terms can buy a
[commercial license](COMMERCIAL-LICENSE.md).

Two directories are not under the AGPL: `brahma/ee/` and `native/dataplane/src/auth/ee/`, which
hold SAML and wallet sign-in. You can read that code, and using it needs a
[commercial license](brahma/ee/LICENSE.md). Everything else works without it.
