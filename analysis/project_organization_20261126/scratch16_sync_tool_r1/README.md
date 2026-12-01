# Temporary Scratch16 Git tool used for canonical sync R8/R7

The Rockfish login image in this session had no `git` executable or module. For the two approved fast-forward-only Scratch16 updates, Git 2.45.2 was built under the user's own `MigrationBench_data_archive/storage_audits/` directory from the official source archive. The binary was used only to verify incremental bundles, fast-forward `main`, inspect refs/status, and run connectivity/tree checks; it was not installed into either project checkout.

The source archive is retained at:

`/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/tool_sources/git-2.45.2/git-2.45.2.tar.xz`

Source SHA-256: `51bfe87eb1c02fed1484051875365eeab229831d30d0cec5d89a14f9e40e9adb`.

The temporary source/build/install directory consumed 438,049,069 logical bytes and was removed after both checkouts were synchronized. The 7,487,680-byte verified source archive and this build note remain. The actual synchronization bundles and receipts remain in the per-project `canonical_mainline_sync_20261201_r8` and `..._r7` folders.

Build invocation used `./configure --prefix=<personal Scratch16 audit path>/install --without-tcltk` followed by `make -j2` and `make install` with `NO_PERL`, `NO_PYTHON`, `NO_TCLTK`, `NO_GETTEXT`, `NO_CURL`, and `NO_EXPAT` enabled. Build dependencies were the login image's `gcc` and `make`.
