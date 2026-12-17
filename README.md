# Unison

Several GPUs, presented to your games as one.

Unison makes a game see a single GPU (for example a GeForce RTX 5080) while
two or more GPUs, even from different vendors, share the work underneath. It
rebuilds what SLI's driver used to do, in open user-mode layers, without
NVIDIA's help. See [docs/DESIGN.md](docs/DESIGN.md).

Status: **scaffold**. The front end, GPU discovery, the virtual-GPU rules and
game scanning work. The runtime layer that actually renders on several GPUs
is the next step ([docs/HANDOFF.md](docs/HANDOFF.md)).

## Build and run

```powershell
cargo test --workspace
cargo run -p unison-app --release
```

Settings are saved to `unison.toml` in the working folder (or the path in
`UNISON_CONFIG`).

## Layout

- `crates/unison-core`: GPU discovery, virtual-GPU plan, game scanning, settings.
- `crates/unison-app`: the Slint front end (`ui/`).
- `docs/`: design and handoff.
- `third_party/`: reference sources (not committed).
