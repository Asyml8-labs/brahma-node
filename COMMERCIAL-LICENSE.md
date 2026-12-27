# Commercial license

Brahma is dual licensed. You can use it under either of these:

1. **GNU Affero General Public License, version 3 only** (SPDX: `AGPL-3.0-only`; the full text
   is in [LICENSE](LICENSE)). Free for everyone. Section 13 of the AGPL applies when you modify
   Brahma and let people interact with it over a network (a hosted service, an API, an app
   backend): you must offer those users the corresponding source of your modified version under
   the AGPL. A Brahma node links to its source on every page and at `GET /source`
   ([docs/licensing/source-offer.md](docs/licensing/source-offer.md)).
2. **A commercial license from the copyright holder**, for businesses that don't want the AGPL's
   obligations. Typical cases:
   * embedding Brahma in a closed-source product or appliance;
   * running a hosted service on modified Brahma without publishing the changes;
   * redistributing Brahma under other terms;
   * wanting an indemnity, warranty, support or SLA, which the AGPL does not provide.

Self-hosting unmodified Brahma, research, personal use and contributing upstream all work under
the AGPL. You don't need a commercial license for them.

The copyright holder is named in [NOTICE](NOTICE). Today that is Sunil Madhu; the copyright
moves to Asyml8, Inc. once the company is incorporated, and commercial licenses will then be
sold by Asyml8, Inc.

## How to get one

Write to **hello@asyml8.com** with your
organisation, how you plan to use Brahma, and roughly how many nodes, seats or tokens served.
Terms and pricing are agreed per customer; pricing depends on deployment size.

## License types

Each type is its own price line; prices are agreed per customer and are not published here.

| Type | For |
|---|---|
| Evaluation | Trying the enterprise build inside your organization for 30 days, with an evaluation key. No production use |
| Small organization | One-person companies |
| Commercial | Every other organization running Brahma under terms other than the AGPL |
| OEM and embedded | Shipping Brahma inside your own product, device or appliance, or redistributing it |

## The enterprise build

Organizations whose policies don't allow AGPL software can run the enterprise build: the same node,
built from the same source by `scripts/build_enterprise.py`, with no AGPL text or identifiers and
no GPL components, under the license text below. It is what an evaluation key unlocks. How it
differs from the community build, how it is built and checked, and the evaluation key format:
docs/licensing/enterprise-build.md.

The enterprise build's `LICENSE` is the text between the two markers below, copied by the build.

<!-- enterprise-license:start -->
Brahma commercial license (LicenseRef-Brahma-Commercial)

Draft, for counsel review. Until counsel approves a final text, this file does not grant any
rights beyond those stated in a signed agreement or an evaluation key issued by the copyright
holder.

Copyright: the holder named in NOTICE. All rights reserved, except as granted below.

1. The software. "The software" is this enterprise build of Brahma: its code, its NOTICE and
   these terms. Third-party components keep their own licenses (THIRD-PARTY-NOTICES), and model
   weights keep their publishers' licenses. Nothing here changes those terms.

2. Evaluation. If the copyright holder gave you an evaluation key for this build, you may
   install and run the software inside your organization, for evaluating it only, on no more
   seats than the key names, until the key expires (30 days from issue unless the key says
   otherwise). You may not use it in production, offer it to others as a service, or give
   copies to anyone outside your organization.

3. Commercial use. Any other use, including production use and use after an evaluation key
   expires, needs a signed agreement with the copyright holder. The agreement says which license
   type applies (small organization, commercial, or OEM and embedded), the seats and the term.

4. License keys. The key is how the software turns its enterprise features on. A key, an
   expired key, or a removed or bypassed key check grants no rights beyond this text and your
   agreement.

5. No warranty. Unless your signed agreement says otherwise, the software is provided "as is",
   without warranty of any kind, and the copyright holder is not liable for any damages arising
   from its use.

6. Contact. To buy a license, or for an evaluation key, write to the address in the README.
<!-- enterprise-license:end -->

## What a commercial license can include

* The right to use, modify and distribute Brahma under terms other than the AGPL
* The enterprise features in `brahma/ee/` (SAML single sign-on and Verifiable Credentials
  sign-in). These files are not under the AGPL; see [brahma/ee/LICENSE.md](brahma/ee/LICENSE.md).
* Support tiers (business hours, 24x7, named engineer) and security advisories before public
  disclosure

The signed agreement with each customer sets out what that customer gets. This page is a
summary, not the agreement.

## License keys (`brahma/licensing.py`)

A commercial customer also receives a license key file: a compact JWS signed with Ed25519 by the
Brahma license authority. It names the customer, the enterprise features bought (`saml`, `vc`),
the seat count and the validity dates. `brahma license install <file>` copies it to
`BRAHMA_HOME/license.jws`; `brahma/licensing.py` checks the signature against the authority keys
built into the node (`AUTHORITY_KEYS`) and the dates, and `brahma/ee` loads only the features the
key names. `scripts/license_tool.py` makes the authority key and signs keys.

* The key is the technical switch for the `brahma/ee/` features. The rights come from the signed
  commercial agreement, not from the key file.
* The AGPL core needs no key. Nothing in the core checks for one.
* The published build has no authority key yet (`AUTHORITY_KEYS` is empty), so it accepts no
  license keys. Builds for commercial customers carry the authority's public key.

## What a commercial license cannot change

A commercial license from the Brahma copyright holder covers Brahma's own code. It does not
change the licenses of third-party dependencies or of model weights, which keep their own terms.
docs/licensing/dependencies.md lists them and flags the
dependencies under GPL or AGPL, whose obligations remain whatever Brahma's own license is.

## Why dual licensing

The AGPL keeps the public mesh and every hosted fork open. Commercial licenses pay for core
development, verification infrastructure and node-operator rewards. Offering Brahma under both
needs the right to relicense every contribution, which is why contributors sign the
[Contributor License Agreement](CLA.md).

*Draft, for counsel review. This summary is not legal advice; the terms of each commercial
agreement govern.*
