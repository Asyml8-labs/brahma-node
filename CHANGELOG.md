# Changelog

Notable changes to Brahma, in the format of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
The protocol between nodes has its own version, set in `brahma/version.py`.

## [Unreleased]

### Changed

- Intel Macs run the same PyTorch release as other computers (2.15.0), with current numpy and transformers. PyPI has none for them after
  2.2.2, so Brahma packs its own from conda-forge's build (`scripts/intel_mac_torch.py`).

## [0.7.3094b]

First public release of the source.
