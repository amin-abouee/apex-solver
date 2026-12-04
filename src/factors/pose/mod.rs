//! Pose-graph core factors: relative constraints between two variables and
//! unary priors anchoring a single one.
//!
//! These carry no sensor model — they express graph topology and are shared by
//! every front end (odometry, loop closure, marginalization anchoring).

pub mod between;
pub mod hand_eye;
pub mod partial_prior;
pub mod prior;
pub mod relative_4dof;
pub mod rotation_closure;

pub use between::BetweenFactor;
pub use hand_eye::HandEyeClosureFactor;
pub use partial_prior::{PoseRotationPrior, PoseTranslationPrior};
pub use prior::{EuclideanPriorFactor, PriorFactor};
pub use relative_4dof::Relative4DofFactor;
pub use rotation_closure::RotationClosureFactor;
