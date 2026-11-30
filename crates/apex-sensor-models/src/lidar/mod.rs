//! LiDAR point-cloud math: moments, plane fitting, voxel maps, registration helpers.
//!
//! Pure sensor-side math with no dependency on the optimizer: per-point noise
//! ([`point_covariance`]), edge-feature extraction, point [`Moments`], plane
//! fitting with uncertainty, sparse voxel maps ([`voxel`]) and closed-form
//! alignment ([`registration`]).

pub mod edges;
pub mod error;
pub mod moments;
pub mod noise;
pub mod plane;
pub mod registration;
pub mod voxel;

pub use error::{LidarError, LidarResult};
pub use moments::Moments;
pub use noise::point_covariance;
pub use plane::{
    EnclosingRect2D, OrientedLine3D, OrientedPlane, PlaneError, PlaneFit, PlaneResult,
    fit_enclosing_rectangle_2d, fit_plane, fit_plane_irls, fit_plane_pca,
};
pub use registration::{align_kabsch, nearest_neighbors};
pub use voxel::{
    MapPlane, PlaneBundle, PlaneMatch, PlaneVoxel, PointAccumulator, ScanPoint, UNTAGGED, VoxelBox,
    VoxelHash, VoxelKey, VoxelMap, VoxelPlaneConfig, VoxelPlaneMap, VoxelStorage, WindowPlaneMatch,
    WindowVoxelConfig, WindowVoxelMap, downsample_points, voxel_center, voxel_index,
};
