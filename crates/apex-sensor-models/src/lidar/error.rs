//! Errors of the LiDAR point-cloud math.

/// Result of a LiDAR point-cloud entry point.
pub type LidarResult<T> = Result<T, LidarError>;

/// Errors from the voxel-map constructors, point ingestion and registration.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LidarError {
    /// The voxel size must be finite and strictly positive: it is the grid
    /// quantum everything else derives from.
    #[error("voxel size must be finite and positive, got {voxel_size}")]
    InvalidVoxelSize { voxel_size: f64 },
    /// Fewer correspondences than the alignment needs.
    #[error("need at least {needed} points, got {got}")]
    TooFewPoints { needed: usize, got: usize },
    /// Source and destination point sets differ in length.
    #[error("src ({src_len}) and dst ({dst_len}) have different lengths")]
    SizeMismatch { src_len: usize, dst_len: usize },
    /// Degenerate configuration: rank-deficient covariance or zero point-set
    /// variance.
    #[error("degenerate configuration (rank-deficient covariance or zero point-set variance)")]
    Degenerate,
    /// The SVD of the cross covariance did not converge.
    #[error("SVD did not converge")]
    SvdFailed,
    /// The cross covariance holds a non-finite value.
    #[error("non-finite value in the cross covariance")]
    NonFinite,
}
