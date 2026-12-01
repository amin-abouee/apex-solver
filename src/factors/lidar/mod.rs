//! LiDAR odometry factors.
//!
//! Two graph topologies coexist deliberately: the two-pose family
//! ([`distance_field`], [`edge`]) registers a scan against a reference frame
//! with the query point baked into the factor, while the pose-and-point family
//! ([`plane`], [`point_to_point`], [`gicp`]) treats the body-frame point as a
//! variable.

mod action;
pub mod distance_field;
pub mod edge;
pub mod extrinsic;
pub mod gicp;
pub mod map_plane;
pub mod map_planes;
pub mod plane;
pub mod plane_bundle;
pub mod plane_moments;
pub mod point_to_point;
pub mod submap_field;

pub use crate::factors::spline::{LIDAR_SPLINE_WINDOW_KNOTS, PointToPlaneSplineFactor};
pub use apex_sensor_models::lidar::{Moments, fit_plane_pca};
pub use distance_field::{DistanceField, IcpFactor};
pub use edge::LidarEdgeFactor;
pub use extrinsic::{LidarExtrinsicFactor, LineExtrinsicFactor, PlaneExtrinsicFactor};
pub use gicp::GicpFactor;
pub use map_plane::LidarMapPlaneFactor;
pub use map_plane::{LidarPointChain, lidar_point_chain, point_to_plane_sigma};
pub use map_planes::{LidarMapPlanesFactor, PlaneMatch};
pub use plane::{
    LidarPlaneFactor, Plane, PointToPlaneFactor, PrecomputedPlane, lidar_plane_factor_isotropic,
};
pub use plane_bundle::LidarPlaneBundleFactor;
pub use plane_moments::LidarPlaneMomentFactor;
pub use point_to_point::PoseToPointFactor;
pub use submap_field::LidarSubmapFieldFactor;
pub use submap_field::SubmapAlignmentFactor;
pub use submap_field::occupancy_sigma;
