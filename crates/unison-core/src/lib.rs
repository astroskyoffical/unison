//! Unison core: everything the front end needs that is not UI.
//!
//! - `gpu`: find the GPUs in this machine (DXGI on Windows).
//! - `plan`: turn "which GPU does what" into one virtual GPU the game sees,
//!   with the rules (reported memory, identity, what each mode needs).
//! - `game`: look inside a game executable for the graphics APIs it uses and
//!   for signs it already knows about SLI / CrossFire.
//! - `config`: the settings file.

pub mod config;
pub mod game;
pub mod gpu;
pub mod plan;
