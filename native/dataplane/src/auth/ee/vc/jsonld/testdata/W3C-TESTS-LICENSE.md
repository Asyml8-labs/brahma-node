# W3C test material

The files in this directory are copied from W3C test suites, regrouped into minified JSON and zlib-compressed (`*.json.zz`). They are
used only by the tests in `../tests.rs` and `../expand_tests.rs` and are not part of the built program.

| File | Source |
| --- | --- |
| `rdfc10-suite.json.zz` | https://github.com/w3c/rdf-canon, `tests/rdfc10/*` (the RDFC-1.0 evaluation tests) |
| `expand-suite.json.zz` | https://github.com/w3c/json-ld-api, `tests/expand/*` at fd4f7eb (inputs, expected output or error code, options, and the context files they load) |
| `torfd-suite.json.zz` | https://github.com/w3c/json-ld-api, `tests/toRdf/*` (the expected N-Quads; the inputs are stored in expanded form, expanded by PyLD) |
| `di-vectors.json.zz` | https://github.com/w3c/vc-di-eddsa and https://github.com/w3c/vc-di-ecdsa, `TestVectors/eddsa-rdfc-2022` and `TestVectors/ecdsa-rdfc-2019-p256` (canonical N-Quads and their SHA-256 hashes) |

Copyright © World Wide Web Consortium (MIT, ERCIM, Keio, Beihang).

The rdf-canon and json-ld-api test suites are distributed under the dual-licensing approach
described in [Licenses for W3C Test Suites](https://www.w3.org/Consortium/Legal/2008/04-testsuite-copyright.html):
the W3C Test Suite License and the W3C 3-clause BSD License. They are used here under the
W3C 3-clause BSD License, reproduced below.

The vc-di-eddsa and vc-di-ecdsa test vectors are distributed under the W3C Software and
Document License, reproduced below.

## W3C 3-clause BSD License

Redistribution and use in source and binary forms, with or without modification, are permitted
provided that the following conditions are met:

- Redistributions of works must retain the original copyright notice, this list of conditions
  and the following disclaimer.
- Redistributions in binary form must reproduce the original copyright notice, this list of
  conditions and the following disclaimer in the documentation and/or other materials provided
  with the distribution.
- Neither the name of the W3C nor the names of its contributors may be used to endorse or
  promote products derived from this work without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## W3C Software and Document License

This work is being provided by the copyright holders under the following license.

### License

By obtaining and/or copying this work, you (the licensee) agree that you have read, understood,
and will comply with the following terms and conditions.

Permission to copy, modify, and distribute this work, with or without modification, for any
purpose and without fee or royalty is hereby granted, provided that you include the following on
ALL copies of the work or portions thereof, including modifications:

- The full text of this NOTICE in a location viewable to users of the redistributed or
  derivative work.
- Any pre-existing intellectual property disclaimers, notices, or terms and conditions. If none
  exist, the W3C software and document short notice should be included.
- Notice of any changes or modifications, through a copyright statement on the new code or
  document such as "This software or document includes material copied from or derived from
  [title and URI of the W3C document]. Copyright © [$year-of-document] World Wide Web
  Consortium. https://www.w3.org/copyright/software-license-2023/"

### Disclaimers

THIS WORK IS PROVIDED "AS IS," AND COPYRIGHT HOLDERS MAKE NO REPRESENTATIONS OR WARRANTIES,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO, WARRANTIES OF MERCHANTABILITY OR FITNESS FOR
ANY PARTICULAR PURPOSE OR THAT THE USE OF THE SOFTWARE OR DOCUMENT WILL NOT INFRINGE ANY THIRD
PARTY PATENTS, COPYRIGHTS, TRADEMARKS OR OTHER RIGHTS.

COPYRIGHT HOLDERS WILL NOT BE LIABLE FOR ANY DIRECT, INDIRECT, SPECIAL OR CONSEQUENTIAL DAMAGES
ARISING OUT OF ANY USE OF THE SOFTWARE OR DOCUMENT.

The name and trademarks of copyright holders may NOT be used in advertising or publicity
pertaining to the work without specific, written prior permission. Title to copyright in this
work will at all times remain with copyright holders.

## Changes

The test files were regrouped into JSON arrays; the JSON-LD inputs are stored in their expanded
form rather than as written. The N-Quads text is unchanged.
