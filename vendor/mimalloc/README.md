# mimalloc v3.7.3

This directory contains the unmodified C sources and headers under `src/`
and `include/`, plus `LICENSE`, from [microsoft/mimalloc v3.7.3](https://github.com/microsoft/mimalloc/tree/v3.7.3).
The [source archive](https://codeload.github.com/microsoft/mimalloc/tar.gz/refs/tags/v3.7.3)
has SHA-256 `c588f4c202a6e009258125f163b4964a435aa2c9abc0f158de2a7c8d2682e684`.

Arvon compiles `src/static.c` with hidden visibility and without the malloc
override. Keeping these sources here allows offline builds from sdists.
