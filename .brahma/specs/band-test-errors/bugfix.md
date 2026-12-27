# Bugfix: band-test-errors

`test_counts` in `native/dataplane/src/plugins/band.rs` reads the pass and fail counts in test output for the
band. pytest reports collection and fixture errors as "N error" or "N errors", and the function does
not count them, so a run with errors shows fewer failures than it had.

Reproduce: `test_counts("3 passed, 2 errors in 0.5s")` returns `(Some(3), None)`, and
`test_counts("1 failed, 3 passed, 2 errors in 0.5s")` returns `(Some(3), Some(1))`.

## Current behavior

1. WHEN pytest output reports errors and no failures THE SYSTEM returns no failed count, so a band without an exit status shows the tests as passed
2. WHEN pytest output reports failures and errors THE SYSTEM returns only the failures as the failed count

## Expected behavior

1. WHEN pytest output reports N errors and no failures THE SYSTEM SHALL return N as the failed count
2. WHEN pytest output reports F failures and N errors THE SYSTEM SHALL return F + N as the failed count

## Unchanged behavior

1. WHEN pytest output reports only passes and failures THE SYSTEM SHALL CONTINUE TO return those two counts
2. WHEN the output is from jest, vitest, cargo, node --test or TAP THE SYSTEM SHALL CONTINUE TO return the counts it returns today
3. WHEN the output has no counts THE SYSTEM SHALL CONTINUE TO return (None, None)
