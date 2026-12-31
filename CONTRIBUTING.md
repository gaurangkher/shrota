# Contributing to Shrota

Contributions to MIR, Indian musicology, dataset tooling, assessment and documentation are welcome. Open an issue with the problem, evidence, and reproduction steps before large changes. Please follow the [code of conduct](CODE_OF_CONDUCT.md).

1. Create an isolated environment and install `python -m pip install -e '.[research,dev]'`.
2. Add or update tests with synthetic or explicitly redistributable fixtures.
3. Run `python -m unittest discover -v`, `ruff check .` and `python scripts/check_public_files.py`.
4. Describe the musical assumptions, provenance, uncertainty and any change to measurement, cache or report schema.
5. For raga/taal claims, distinguish acoustic compatibility, sourced grammar and independent expert validation; never train/evaluate against the engine's own labels.

Do not submit private recordings, credentials, derived contours, reviewer data, restricted third-party material or corpus-trained weights. Document citations and access terms when adding sources. Contributions to the original software are accepted under Apache-2.0; ensure you have rights to contribute them.
