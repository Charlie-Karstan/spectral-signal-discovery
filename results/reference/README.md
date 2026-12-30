# Reference run

These CSVs contain the default run summarized in the project README and executed notebooks. Commands, output schemas and interpretation appear in the [project README](../../README.md).

The benchmark ran on an Apple M1 MacBook Air with four performance cores, four efficiency cores and 8 GB of memory. The host ran macOS 27.2.1 (26B131), arm64. The build used AppleClang 21.0.0.21000503, Eigen 5.0.1, C++20 and CMake Release flags `-O3 -DNDEBUG`. Eigen ran with one thread. Timings are five-repetition medians with one warmup per case. CSV minima and maxima show timing dispersion. Allocation columns are theoretical sizes for the indicated buffers.

The [data provenance](data_provenance.json) records the source archive, CRSP vintage and both SHA-256 digests. The daily input CSV and detailed regenerated outputs are written under `.build/`.
