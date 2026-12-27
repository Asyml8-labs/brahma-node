# SPDX-License-Identifier: LicenseRef-Brahma-Commercial
"""Brahma enterprise features: SAML single sign-on and Verifiable Credentials sign-in. This
directory has its own license, the Brahma commercial license: see LICENSE.md here and
COMMERCIAL-LICENSE.md at the top of the repository.

The sign-in methods themselves are Rust (native/dataplane/src/auth/ee/, under the same license),
served by the node's team listener, which loads them only for the features the installed license
(brahma/licensing.py) names. What is left here is their `brahma remote saml|vc ...` commands
(saml.py, vc/), which write the settings; brahma/auth/cli.py runs them only with such a license.
"""
