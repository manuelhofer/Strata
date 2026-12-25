# Arc A770 build for Qwen4-35B-A3B

The guide is [docs/ARC_A770_QWEN4.md](../docs/ARC_A770_QWEN4.md).

| File | Purpose |
| --- | --- |
| `build.sh` | Builds the engine and the picture reader and collects their libraries |
| `run-config.example.json` | The complete run configuration, paths to be filled in |
| `make_draft_vocab.py` | Writes the list of tokens the draft layer may propose |
| `make_token_ban.py` | Writes the list of tokens that never appear (foreign scripts) |
| `vision.sh` | Starts the picture reader without the engine's compiler setting |
