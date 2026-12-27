# Tasks: band-test-errors

- [ ] 1.1 Add regression tests for `test_counts` in `native/dataplane/src/plugins/band.rs`: pytest passes and failures, jest, cargo, node --test and TAP output, and output with no counts, each with the counts it returns today
  - _Requirements: 3.1, 3.2, 3.3_
- [ ] 1.2 Count pytest's errors as failures in `test_counts` in `native/dataplane/src/plugins/band.rs`, with tests for errors alone and errors with failures that fail before the fix
  - _Requirements: 2.1, 2.2_
  - _After: 1.1_
