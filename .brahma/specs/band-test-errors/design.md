# Design: band-test-errors

## Overview

`test_counts` also reads pytest's `N error` and `N errors` and adds them to the failed count. Nothing
else in the band changes.

## Architecture

One function, `test_counts` in `native/dataplane/src/plugins/band.rs`. Its callers (`brahma review`, Brahma Code's
runner) keep their signatures.

## Components

- `test_counts(output) -> (passed, failed)`: the failed count becomes failures plus errors when
  either is present, else `None`.

## Data flow

Test output in, two counts out, as today.

## Error handling

Output with no counts still returns `(None, None)`. A count that appears twice (a summary line
repeated) is read once, from the first match, as today.

## Testing strategy

Unit tests in the same file, beside the existing `test_counts` assertions. The regression
tests for the unchanged behavior come first and pass before the fix.

## Correctness properties

### Property 1: errors count as failures

For a pytest summary with p passed, f failed and e errors, each of them present or absent, in any
order, `test_counts` returns p (or None) and f + e (or None when both are absent).

Validates: 2.1, 2.2, 3.1, 3.3

### Property 2: other runners are unchanged

For jest, vitest, cargo, node --test and TAP output, `test_counts` returns what it returned before.

Validates: 3.2
