//! Point-cloud (3D-3D) alignment helpers: closed-form Kabsch/Umeyama,
//! brute-force nearest neighbours and trajectory association.
//!
//! # Convention
//!
//! `dst ≈ scale·R·src + t`: [`align_kabsch`] returns the transform that maps
//! `src` into the `dst` frame.

pub mod association;
pub mod kabsch;
pub mod nn;

pub use kabsch::align_kabsch;
pub use nn::nearest_neighbors;
