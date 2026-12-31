# Use Brahma on your phone

The chat runs on your computer. Your phone or tablet can use it from its browser while both are on the same
Wi-Fi, with nothing to install.

1. On the computer, open Mybrahma and go to **Settings > Use on your phone > Show a code**.
2. Point the phone's camera at the code and open the link. The phone pairs and the chat opens in its browser. If a
   page saying **Pairing this phone** stays, tap **Open the chat**.
3. Add it to the home screen if you like (Share > Add to Home Screen on iPhone and iPad, the browser menu on Android).

Each code works once, for ten minutes. The phone stays paired until you remove it under the same heading in
Settings; removing it ends its access at once.

What a phone can do: chat with the computer's models, pick a model, hear replies spoken, and look things up. A question
about something live, such as tomorrow's weather, shows a card with the text of the search first, as on the computer.
Settings, the network, connectors' setup and your account stay on the computer.

## The secure address

The computer gets its own HTTPS name (node-https.md) once a phone is paired or a code is shown, and the
chat is also at `https://<name>:47191`. A phone that pairs goes there by itself if it can reach
it. One that paired earlier goes there when you tap the mic button. It stays one phone in Settings.

There the phone uses its own microphone and camera. Hold the orange button, talk, and let go. The sound goes to the
computer, which writes it down (at most a minute at a time). It never turns on the computer's microphone.

The name is made from the computer's key and says nothing about you. It is public, and so is the home-network address it
points to (such as 192.168.1.30), which nobody can reach from outside your network. To go without it, set `"node_api": ""`
in `~/.brahma/config.json`.

If the phone stays on the plain address, the router may hide the name: see
Router DNS rebinding protection.

## Limits today

- Without a secure address, the phone reaches the computer over plain HTTP on your local network (port 47190). Someone
  on the same Wi-Fi who can watch its traffic could read the chat. Use it on your own network. Phone browsers also
  keep the microphone and camera from such a page, so there the mic button opens the keyboard: tap the microphone on
  it and talk.
- Tools (files, commands and apps on the computer) work on the computer only. A phone's request to look something up is
  cut down to the search itself.
- The first time the listener opens, macOS or Windows may ask whether Mybrahma may accept incoming connections.
  Allow it on private networks.
  macOS asks only when its firewall is on, and names Brahma's engine, `brahma-expertd-fast`.

How it works: [brahma/phone.py](../brahma/phone.py). Lending a phone's memory to the computer's model (the phone
holds some experts) is a different feature: [devices.md](devices.md).
