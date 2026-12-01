//! First and second moments of a point set (`N`, `Σp`, `Σp·pᵀ`).
//!
//! The one moment accumulator of the LiDAR math: it merges, moves with a rigid
//! or affine transform without revisiting the points, and yields the mean,
//! scatter, eigenvalues and best-fit plane. Voxel-SLAM's local mapping keeps
//! these per frame and per voxel, so a re-optimized pose moves the moments and
//! a sweep never re-sums the points.

use nalgebra::{Isometry3, Matrix3, SymmetricEigen, Vector3};

/// Smallest gap between the two smallest scatter eigenvalues for a defined
/// normal in [`Moments::plane`].
const MIN_EIGEN_GAP: f64 = 1e-14;

/// First and second moments of a point set: `N`, `Σp`, `Σp·pᵀ`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Moments {
    /// Number of points.
    pub count: f64,
    /// `Σ p`.
    pub sum: Vector3<f64>,
    /// `Σ p·pᵀ`.
    pub outer: Matrix3<f64>,
}

impl Moments {
    /// The moments of `points`.
    pub fn from_points<'a>(points: impl IntoIterator<Item = &'a Vector3<f64>>) -> Self {
        let mut moments = Self::default();
        for point in points {
            moments.push(point);
        }
        moments
    }

    /// Add one point.
    pub fn push(&mut self, point: &Vector3<f64>) {
        self.count += 1.0;
        self.sum += point;
        self.outer += point * point.transpose();
    }

    /// Merge another point set.
    pub fn merge(&mut self, other: &Self) {
        self.count += other.count;
        self.sum += other.sum;
        self.outer += other.outer;
    }

    /// The moments of the points carried by the rigid `pose`.
    pub fn transformed(&self, pose: &Isometry3<f64>) -> Self {
        let a = pose.rotation.to_rotation_matrix().into_inner();
        self.transformed_affine(&a, &pose.translation.vector)
    }

    /// The moments of the points carried by `p ↦ A·p + b`.
    pub fn transformed_affine(&self, a: &Matrix3<f64>, b: &Vector3<f64>) -> Self {
        let a_sum = a * self.sum;
        Self {
            count: self.count,
            sum: a_sum + b * self.count,
            outer: a * self.outer * a.transpose()
                + a_sum * b.transpose()
                + b * a_sum.transpose()
                + b * b.transpose() * self.count,
        }
    }

    /// Mean and scatter (`Σ(p − μ)(p − μ)ᵀ / N`); `None` without points or
    /// with non-finite moments.
    pub fn mean_and_scatter(&self) -> Option<(Vector3<f64>, Matrix3<f64>)> {
        if !self.count.is_finite() || self.count <= 0.0 {
            return None;
        }
        let mean = self.sum / self.count;
        let scatter = self.outer / self.count - mean * mean.transpose();
        let scatter = (scatter + scatter.transpose()) * 0.5;
        if !mean.iter().all(|v| v.is_finite()) || !scatter.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some((mean, scatter))
    }

    /// Scatter eigenvalues in ascending order; `None` without points.
    pub fn eigenvalues(&self) -> Option<[f64; 3]> {
        let (_, scatter) = self.mean_and_scatter()?;
        let eigen = SymmetricEigen::new(scatter);
        let mut values = [
            eigen.eigenvalues[0],
            eigen.eigenvalues[1],
            eigen.eigenvalues[2],
        ];
        values.sort_by(f64::total_cmp);
        Some(values)
    }

    /// The best-fit plane `(n, d)` with `nᵀp + d = 0`, and the scatter's
    /// eigenvalues in ascending order. `None` for fewer than three points or
    /// no unique normal (eigenvalue gap below `1e-14`, absolute; the
    /// point-based [`fit_plane`](super::plane::fit_plane) uses `1e-12`).
    pub fn plane(&self) -> Option<(Vector3<f64>, f64, [f64; 3])> {
        if !self.count.is_finite() || self.count < 3.0 {
            return None;
        }
        let (mean, scatter) = self.mean_and_scatter()?;
        let eigen = SymmetricEigen::new(scatter);
        let mut order = [0, 1, 2];
        order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
        let values = order.map(|k| eigen.eigenvalues[k]);
        let gap = values[1] - values[0];
        if !gap.is_finite() || gap < MIN_EIGEN_GAP {
            return None;
        }
        let normal = eigen.eigenvectors.column(order[0]).into_owned();
        Some((normal, -normal.dot(&mean), values))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Translation3, UnitQuaternion};

    /// Deterministic points in `[-1, 1]³` from a 64-bit LCG.
    fn points(seed: u64, n: usize) -> Vec<Vector3<f64>> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        };
        (0..n)
            .map(|_| Vector3::new(next(), next(), next()))
            .collect()
    }

    fn assert_close(a: &Moments, b: &Moments, tol: f64) {
        assert!((a.count - b.count).abs() <= tol);
        assert!((a.sum - b.sum).norm() <= tol, "sum {} vs {}", a.sum, b.sum);
        assert!((a.outer - b.outer).norm() <= tol);
    }

    /// Merged moments equal the moments of the concatenated points.
    #[test]
    fn merged_moments_equal_moments_of_concatenated_points() {
        for seed in 0..50u64 {
            let n_a = 1 + (seed as usize * 7) % 120;
            let n_b = 1 + (seed as usize * 13) % 150;
            let a = points(seed, n_a);
            let b = points(seed + 1000, n_b);
            let mut merged = Moments::from_points(&a);
            merged.merge(&Moments::from_points(&b));
            let all: Vec<_> = a.iter().chain(b.iter()).copied().collect();
            assert_close(&merged, &Moments::from_points(&all), 1e-12);
        }
    }

    #[test]
    fn transformed_matches_moments_of_transformed_points() {
        let pts = points(3, 80);
        let pose = Isometry3::from_parts(
            Translation3::new(1.0, -2.0, 0.5),
            UnitQuaternion::from_euler_angles(0.3, -0.2, 0.9),
        );
        let moved: Vec<_> = pts
            .iter()
            .map(|p| pose.transform_point(&(*p).into()).coords)
            .collect();
        let direct = Moments::from_points(&moved);
        let via = Moments::from_points(&pts).transformed(&pose);
        assert_close(&via, &direct, 1e-12);

        let a = pose.rotation.to_rotation_matrix().into_inner();
        let b = pose.translation.vector;
        assert_eq!(Moments::from_points(&pts).transformed_affine(&a, &b), via,);
    }

    #[test]
    fn empty_moments_have_no_mean_eigenvalues_or_plane() {
        let empty = Moments::default();
        assert!(empty.mean_and_scatter().is_none());
        assert!(empty.eigenvalues().is_none());
        assert!(empty.plane().is_none());
    }

    #[test]
    fn plane_of_a_tilted_sheet_recovers_normal_and_offset() -> Result<(), String> {
        let normal = Vector3::new(0.2, -0.4, 0.9).normalize();
        let u = normal.cross(&Vector3::x()).normalize();
        let v = normal.cross(&u);
        let pts: Vec<_> = (0..6)
            .flat_map(|i| (0..5).map(move |j| (i, j)))
            .map(|(i, j)| u * f64::from(i) * 0.3 + v * f64::from(j) * 0.2 + normal * 0.7)
            .collect();
        let (n, d, values) = Moments::from_points(&pts).plane().ok_or("no plane")?;
        assert!(n.dot(&normal).abs() > 1.0 - 1e-12);
        assert!((d.abs() - 0.7).abs() < 1e-10);
        assert!(values[0].abs() < 1e-12 && values[0] <= values[1] && values[1] <= values[2]);
        let values2 = Moments::from_points(&pts)
            .eigenvalues()
            .ok_or("no eigenvalues")?;
        assert_eq!(values, values2);
        Ok(())
    }

    #[test]
    fn non_finite_moments_have_no_mean_eigenvalues_or_plane() {
        let nan_sum = Moments {
            count: 5.0,
            sum: Vector3::new(f64::NAN, 0.0, 0.0),
            outer: Matrix3::identity(),
        };
        assert!(nan_sum.mean_and_scatter().is_none());
        assert!(nan_sum.eigenvalues().is_none());
        assert!(nan_sum.plane().is_none());

        let nan_count = Moments {
            count: f64::NAN,
            sum: Vector3::zeros(),
            outer: Matrix3::identity(),
        };
        assert!(nan_count.plane().is_none());
    }
}
