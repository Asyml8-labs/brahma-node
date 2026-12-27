# Brahma Contributor License Agreement

> **Draft, for counsel review.** This text has not been reviewed by a lawyer. Until counsel
> approves it, Brahma accepts contributions from its maintainers only.

Version: 1.0-draft (2026-11-23)

Brahma is offered under the GNU Affero General Public License, version 3 only
(`AGPL-3.0-only`), and under commercial licenses sold by the copyright holder
([COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md)). To keep both possible, the copyright holder
needs the right to license every contribution under both. This agreement grants that right. You
keep the copyright in your work.

There are two forms. Sign the **individual** form if you contribute on your own behalf. If you
contribute as part of your work for an employer or other organisation, that organisation signs
the **entity** form and names you as an authorised contributor.

## Definitions (both forms)

* **"Licensor"** means the copyright holder of Brahma named in the [NOTICE](NOTICE) file at the
  time You sign, and its successors and assigns. The copyright in Brahma is expected to move to
  Asyml8, Inc. once that company is incorporated; Asyml8, Inc. is then a successor under this
  agreement.
* **"You"** means the individual (individual form) or the legal entity and its affiliates
  (entity form) signing this agreement.
* **"Contribution"** means any work of authorship, including code, documentation, tests, data,
  models, designs and translations, that You submit to the Licensor for inclusion in Brahma, in
  a pull request, patch, issue, comment or any other channel the project uses, except material
  You clearly mark "not a contribution" when You submit it.
* **"Brahma"** means the software and other material at
  https://github.com/Asyml8-labs/brahma-node and any other project the Licensor runs under that name.

## Individual Contributor License Agreement

1. **Copyright license.** You grant the Licensor, and recipients of software the Licensor
   distributes, a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable
   license to reproduce, prepare derivative works of, publicly display, publicly perform,
   sublicense and distribute Your Contributions and such derivative works.
2. **Relicensing, including commercial terms.** The license in section 1 includes the right for
   the Licensor to license Your Contributions, alone or as part of Brahma, under any terms the
   Licensor chooses: the AGPL-3.0-only, other open-source licenses, and proprietary or
   commercial licenses, for a fee or without one.
3. **Patent license.** You grant the Licensor, and recipients of software the Licensor
   distributes, a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable
   (except as stated in this section) patent license to make, have made, use, offer to sell,
   sell, import and otherwise transfer Your Contributions, where the license applies only to
   patent claims You can license that are necessarily infringed by Your Contribution alone or
   by its combination with Brahma. If anyone starts patent litigation alleging that Your
   Contribution, or Brahma, infringes a patent, the patent licenses that person received under
   this agreement for that Contribution end on the date the litigation is filed.
4. **You keep your rights.** You keep the copyright in Your Contributions. Apart from the
   licenses in sections 1 to 3, You keep all rights, and You may use Your Contributions for any
   purpose.
5. **Open-source availability.** The Licensor agrees that Brahma, including Your accepted
   Contributions, will remain available under the AGPL-3.0-only or another license approved by
   the Open Source Initiative.
6. **Your representations.** You represent that each Contribution is Your original work, or that
   You have the right to submit it under this agreement, and that it does not knowingly infringe
   anyone's rights. If Your employer has rights in what You create, You represent that You have
   its permission to make the Contribution under this agreement, or that it has waived those
   rights, or that it has signed the entity form naming You.
7. **Third-party material.** If a Contribution includes material that is not Your original work,
   You will say so when You submit it, and name its source and license.
8. **No warranty, no obligation to support.** Unless required by law or agreed in writing, You
   provide Your Contributions "as is", without warranties or conditions of any kind. You are not
   expected to provide support for them. The Licensor is not required to use any Contribution.
9. **Notice of changes.** You will tell the Licensor if any of Your representations stop being
   true.

**To sign the individual form**, post a comment on your pull request that contains only this
sentence, from the GitHub account that authored the commits:

```
I have read the Brahma CLA and I agree to it.
```

The signature is recorded automatically: your GitHub account id and name, the time of the
comment, the version of this text and a SHA-256 fingerprint of it as you signed it, and a link to
the comment. The record is `signatures.jsonl` on the `cla-signatures` branch, where lines are only
ever added. You sign once; later pull requests pass without a comment. If the version of this text
changes, the check may ask you to sign the new version.

## Entity Contributor License Agreement

Sections 1 to 9 of the individual form apply, with these changes:

* "You" is the legal entity named below, together with every entity that controls it, is
  controlled by it or is under common control with it ("control" meaning ownership of more than
  50% of the voting interests, or the power to direct its management).
* Contributions are those submitted by the employees or contractors the entity names as
  authorised contributors in Schedule A, for as long as they are on Schedule A.
* Section 6 becomes: the entity represents that it has the right to grant these licenses for the
  Contributions of everyone on Schedule A, and that each of them is authorised to submit
  Contributions on its behalf.
* The entity will tell the Licensor when someone should be added to or removed from Schedule A.
  Removal applies only to Contributions submitted after the Licensor receives the notice.

**To sign the entity form**, a person authorised to bind the entity sends the following to
hello@asyml8.com:

```
Entity CLA, version 1.0-draft
Legal name of the entity:
Jurisdiction and registered address:
Name and title of the person signing:
Signature and date:
Schedule A, authorised contributors (name, GitHub account, email):
```

A maintainer records the entity and its Schedule A in cla/signatures.json.

## How the check works

Every pull request runs the CLA check (`.github/workflows/cla.yml`, `scripts/cla_check.py`). It
sets the status `cla`, which must pass before the pull request can merge.

* Who must pass: the pull request author, every commit author, and everyone named in a
  `Co-authored-by` trailer. Commits by an AI coding agent listed in `cla/signatures.json` count as
  the pull request author's.
* Who passes: maintainers and listed bots; people in the signature ledger under an accepted version
  of this text, matched by GitHub account id, then by account name; and people a maintainer lists
  in `cla/signatures.json`, individually or under an entity's Schedule A.
* While `accepting_outside_contributions` in `cla/signatures.json` is `false`, only maintainers
  and bots pass. It stays `false` until counsel has approved this text.
* A commit whose email is not linked to any GitHub account can pass only if a maintainer lists
  that email for a signer.
* A pull request with more than 250 commits fails, because GitHub lists only the first 250.

The check posts one comment on the pull request saying who has not signed and how to sign, and
updates it as people sign. See [CONTRIBUTING.md](CONTRIBUTING.md#contributor-license-agreement).
