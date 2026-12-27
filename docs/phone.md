# Use Brahma on your phone

The chat runs on your computer. Your phone or tablet can use it from its browser while both are on the same
Wi-Fi, with nothing to install.

1. On the computer, open Mybrahma and go to **Settings > Use on your phone > Show a code**.
2. Point the phone's camera at the code and open the link. The chat opens in the phone's browser.
3. Add it to the home screen if you like (Share > Add to Home Screen on iPhone and iPad, the browser menu on Android).

Each code works once, for ten minutes. The phone stays paired until you remove it under the same heading in
Settings; removing it ends its access at once.

What a phone can do: everything in the chat, with the computer's models and its model picker. Settings, the
network, connectors' setup and your account stay on the computer.

## Limits today

- The phone reaches the computer over plain HTTP on your local network (port 47190). Someone on the same Wi-Fi
  who can watch its traffic could read the chat. Use it on your own network.
- Phone browsers keep the microphone and camera from plain-HTTP pages, so talking to Brahma and showing it the
  camera work on the computer only. Both come to the phone with the node's own HTTPS name
  (node-https.md).
- The first time the listener opens, macOS or Windows may ask whether Mybrahma may accept incoming connections.
  Allow it on private networks.
  macOS asks only when its firewall is on, and names Brahma's engine, `brahma-expertd-fast`.

How it works: [brahma/phone.py](../brahma/phone.py). Lending a phone's memory to the computer's model (the phone
holds some experts) is a different feature: [devices.md](devices.md).
