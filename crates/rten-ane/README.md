# rten-ane

Experimental support for running programs on the Apple Neural Engine (ANE).

This compiles and runs programs written in MIL, the language that Core ML uses,
with macOS's private `e5rt` API. Unlike Core ML, this makes it possible to require that a
program runs on the ANE. The API is undocumented and **could change or be removed in any
macOS release**. This crate was developed on macOS 27.3.
