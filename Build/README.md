# Native pre-commit check

The compiled checker examines the Git index, including C and C++ sources and headers. It compares whole files, repeated code and wording, renamed blocks, lists and similar short functions. A finding or a failure to read the index stops the commit. Unstaged edits stay out of the comparison.

Run from the s&brain root with a C++20 compiler, CMake, Git, PCRE2 and json-c available.

```sh
cmake -S Build -B obj/hooks -DCMAKE_BUILD_TYPE=Release
cmake --build obj/hooks --target install-hook
git hook run pre-commit
```

The explicit install target sets this repository’s local hooks path to the native executable directory under the common Git directory. It replaces the previous local path and covers linked worktrees. Reinstall after editing the checker, moving the repository or creating a new clone. The Git setting and compiled binary stay local. Normal builds leave hooks alone.

Another repository uses the same checker without a copy of it: its hook builds `Build/` from a s&brain checkout and runs the result.
