# Test fixtures

`sbpfv3_return_ok.so` and `sbpfv3_return_err.so` are hand-assembled SBPF v3 programs: the
first returns 0, the second returns an error.

They are not Rome code. Both are unmodified copies of the test ELFs in the
`solana-bpf-loader-program` crate, version 4.2.1 (`test_elfs/out/`), from
<https://github.com/anza-xyz/agave>, licensed under the Apache License, Version 2.0
([LICENSE-APACHE-2.0](LICENSE-APACHE-2.0)).
