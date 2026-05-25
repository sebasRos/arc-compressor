## What does this PR do?

<!-- Brief description of the change -->

## Type of change

- [ ] Bug fix (lossless correctness, roundtrip integrity)
- [ ] Performance improvement (compression ratio or throughput)
- [ ] New feature (new preset, new algorithm stage)
- [ ] Refactor (no behaviour change)
- [ ] Documentation / CI

## Checklist

- [ ] `cargo test --release` passes locally (all 20 tests green)
- [ ] `cargo fmt --all` applied
- [ ] `cargo clippy --all-targets -- -D warnings` clean
- [ ] Roundtrip correctness verified: `compress → decompress` equals input for all presets
- [ ] If changing `recompute_probs`: verified `Σ prob == PROB_SCALE` on 256 and 257 symbols
- [ ] If changing the header format: bumped magic to next version (`ARC3`, etc.) and updated `HEADER_BASE`
- [ ] README / CHANGELOG updated if externally visible behaviour changed

## Benchmark delta (if performance-relevant)

<!-- Run `arc bench` before and after on bench_text.bin, bench_weights.bin -->

| File | Before | After | Δ ratio | Δ throughput |
|------|--------|-------|---------|--------------|
|      |        |       |         |              |
