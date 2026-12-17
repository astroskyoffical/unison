//! Unison core: everything the front end needs that is not UI.
//!
//! - `gpu`: find the GPUs in this machine (DXGI on Windows).
//! - `plan`: turn "which GPU does what" into one virtual GPU the game sees,
//!   with the rules (reported memory, identity, what each mode needs).
//! - `game`: look inside a game executable for the graphics APIs it uses and
//!   for signs it already knows about SLI / CrossFire.
//! - `config`: the settings file.
//! - `trace`: what the runtime layer records in calibration passes.
//! - `classify`: static / per-frame / carried-over resources.
//! - `codec`: lossless GPU-style codecs and their calibration.
//! - `transport`: ways to move data between GPUs (peer-to-peer included) and their costs.
//! - `synthetic`: a made-up but typical game trace for tests.

pub mod classify;
pub mod codec;
pub mod config;
pub mod estimate;
pub mod game;
pub mod gpu;
pub mod live;
pub mod plan;
pub mod synthetic;
pub mod trace;
pub mod transport;
