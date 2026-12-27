# Ponytail (bundled skill pack)

These files are copied unchanged from Ponytail by Dietrich Gebert,
https://github.com/DietrichGebert/ponytail, at commit
`ebd8654c2c627f721eb8f9c0d1bd4090a29f9e10` (version 5.3.3), under the MIT License in `LICENSE`.

Only the text files listed in `native/dataplane/src/plugins/catalog.json` are included. Ponytail's hooks,
band, board, statusline and host manifests are code for other agent hosts and are not included.
Brahma's own band (`native/dataplane/src/plugins/band.rs`) is written for Brahma, after Ponytail's design.

The catalog's `files_sha256` covers the listed files; Brahma checks it every time it loads the
pack. This NOTICE is not covered by the hash. Do not edit the listed files: change the pin instead.
