//! Photometric residual between two views of a plane, with the camera
//! extrinsic in both — what makes an online extrinsic estimate honest.
//!
//! [`PhotometricPatchFactor`](super::photometric_patch::PhotometricPatchFactor)
//! compares the current image with a reference patch prepared beforehand, so
//! the extrinsic `T_SC` enters only the current view: two nearby views of a
//! plane then appear to pin the extrinsic, though its effect largely cancels
//! between them, and an estimate chases its own references. Here both views
//! are rendered through the same `T_SC`:
//!
//! ```text
//! T_WC = X·T_SC             (current camera; X is a variable)
//! T_WR = X_ref·T_SC         (reference camera; X_ref held)
//! c    = π(T_WC⁻¹·P)         the point's pixel in the current image
//! Qᵢ   = ray(T_WC, c + δᵢ) ∩ plane(P, n)
//! rᵢ   = ((I(c + δᵢ) − Ī) − g·(R(π(T_WR⁻¹·Qᵢ)) − R̄)) / σ
//! ```
//!
//! — the plane-induced homography between the views, re-evaluated at every
//! linearization, with fixed gain `g`.
//!
//! # Jacobian
//!
//! Central differences on each block's tangent (`2·(dof(G) + 6)` residual
//! evaluations): the chain runs through an unprojection, a ray–plane
//! intersection and two bilinear lookups, and is cheap to evaluate. A patch
//! that leaves either image contributes nothing: zero residuals, zero
//! Jacobian.

use std::marker::PhantomData;
use std::sync::Arc;

use faer::prelude::ReborrowMut;
use nalgebra::{Vector2, Vector3};

use apex_manifolds::capability::ActsOnPoints3;
use apex_manifolds::se3::SE3;
use apex_manifolds::{LieGroup, Tangent};
use apex_sensor_models::camera::CameraModel;

use super::photometric_patch::IntensityImage;
use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::validate::{
    expect_at_least, expect_finite, expect_manifolds, expect_positive,
};
use crate::factors::{Factor, FactorError, FactorResult};

/// Finite-difference step on the tangent.
const STEP: f64 = 1e-6;

/// The reference view: its image and the body pose it was taken from.
#[derive(Clone)]
pub struct ReferenceView<G: ActsOnPoints3> {
    /// The reference image.
    pub image: Arc<IntensityImage>,
    /// Body pose at the reference image (held).
    pub body: G,
}

/// A point on a plane: the patch's centre and the plane's unit normal.
#[derive(Clone, Copy, Debug)]
pub struct PlanePoint {
    /// World position.
    pub point: Vector3<f64>,
    /// Unit normal of its plane.
    pub normal: Vector3<f64>,
}

/// The two views and the plane; see the module docs.
///
/// Blocks `[X ∈ G, T_SC ∈ SE3]`. Whitens internally: register with
/// `NoiseModel::null()`.
pub struct PhotometricTwoViewFactor<G: ActsOnPoints3, CAM: CameraModel> {
    camera: CAM,
    current: Arc<IntensityImage>,
    reference: Arc<IntensityImage>,
    reference_body: G,
    point: Vector3<f64>,
    normal: Vector3<f64>,
    offsets: Arc<[Vector2<f64>]>,
    gain: f64,
    sigma: f64,
    /// The reference body pose is a variable (block 1) rather than held.
    free_reference: bool,
    group: PhantomData<fn() -> G>,
}

impl<G: ActsOnPoints3, CAM: CameraModel> PhotometricTwoViewFactor<G, CAM> {
    /// A plane point `point` with unit normal `normal`, seen in `reference`
    /// from body pose `reference_body` and in `current`.
    ///
    /// # Errors
    ///
    /// A group without a 3-D point action, fewer than two offsets, a normal
    /// that is not unit length, non-finite input, or a gain or sigma that is
    /// not finite and positive.
    pub fn new(
        camera: CAM,
        current: Arc<IntensityImage>,
        reference: ReferenceView<G>,
        plane: PlanePoint,
        offsets: impl Into<Arc<[Vector2<f64>]>>,
        gain: f64,
        sigma: f64,
    ) -> FactorResult<Self> {
        let PlanePoint { point, normal } = plane;
        let name = "PhotometricTwoViewFactor";
        let offsets = offsets.into();
        expect_at_least(name, "patch offsets", offsets.len(), 2)?;
        expect_finite(name, "plane point", point.iter())?;
        expect_finite(name, "plane normal", normal.iter())?;
        expect_finite(name, "patch offsets", offsets.iter().flat_map(|o| o.iter()))?;
        if (normal.norm() - 1.0).abs() > 1e-6 {
            return Err(FactorError::InvalidValue {
                factor: name,
                what: "plane normal length",
                requirement: "1",
                value: normal.norm(),
            }
            .log());
        }
        expect_positive(name, "gain", gain)?;
        expect_positive(name, "sigma", sigma)?;
        Ok(Self {
            camera,
            current,
            reference: reference.image,
            reference_body: reference.body,
            point,
            normal,
            offsets,
            gain,
            sigma,
            free_reference: false,
            group: PhantomData,
        })
    }

    /// Make the reference body pose a variable: blocks become
    /// `[X, X_ref ∈ G, T_SC ∈ SE3]`, and both poses and the extrinsic move
    /// together — the consistent form when the reference frame is itself
    /// being estimated.
    #[must_use]
    pub fn with_free_reference(mut self) -> Self {
        self.free_reference = true;
        self
    }

    /// Offsets of a `size × size` patch centred on the projected point, one
    /// pixel apart.
    #[must_use]
    pub fn offsets_square(size: usize) -> Vec<Vector2<f64>> {
        super::photometric_patch::PhotometricPatchFactor::<G, CAM>::square_offsets(size, 1.0)
    }

    /// Camera → world of body `body` through extrinsic `t_sc`.
    fn camera_pose(body: &G, t_sc: &SE3) -> Option<(Vector3<f64>, nalgebra::Matrix3<f64>)> {
        // The body's action on the camera frame's origin and axes gives the
        // camera pose for every group that acts on points.
        let origin = body.act(&t_sc.translation(), None, None);
        let rotation = t_sc.rotation_so3().rotation_matrix();
        let axis =
            |k: usize| body.act(&(t_sc.translation() + rotation.column(k)), None, None) - origin;
        let r = nalgebra::Matrix3::from_columns(&[axis(0), axis(1), axis(2)]);
        r.iter().all(|v| v.is_finite()).then_some((origin, r))
    }

    /// Write the residual at `(body, reference, t_sc)` into `out`, returning
    /// `false` if the patch leaves either image or the geometry degenerates.
    fn write_residual_at(
        &self,
        body: &G,
        reference_pose: &G,
        t_sc: &SE3,
        out: &mut [f64],
        curr_buf: &mut [f64],
        ref_buf: &mut [f64],
    ) -> bool {
        let Some((origin, rotation)) = Self::camera_pose(body, t_sc) else {
            return false;
        };
        let Some((r_origin, r_rotation)) = Self::camera_pose(reference_pose, t_sc) else {
            return false;
        };
        let in_camera = rotation.transpose() * (self.point - origin);
        if in_camera.z <= 0.0 {
            return false;
        }
        // Projection and unprojection failures below are expected per-residual
        // outcomes (D3): the residual is unavailable and nothing is logged.
        let Ok(centre) = self.camera.project(&in_camera) else {
            return false;
        };
        for (i, offset) in self.offsets.iter().enumerate() {
            let u = centre + offset;
            let Ok(unproj) = self.camera.unproject(&u) else {
                return false;
            };
            let ray = rotation * unproj;
            let along = ray.dot(&self.normal);
            if along.abs() < 1e-9 {
                return false;
            }
            let distance = (self.point - origin).dot(&self.normal) / along;
            if distance <= 0.0 {
                return false;
            }
            let on_plane = origin + ray * distance;
            let seen = r_rotation.transpose() * (on_plane - r_origin);
            if seen.z <= 0.0 {
                return false;
            }
            let Ok(v) = self.camera.project(&seen) else {
                return false;
            };
            let Some((c_val, _)) = self.current.sample(u.x, u.y) else {
                return false;
            };
            let Some((r_val, _)) = self.reference.sample(v.x, v.y) else {
                return false;
            };
            curr_buf[i] = c_val;
            ref_buf[i] = r_val;
        }
        let n = self.offsets.len() as f64;
        let mc = curr_buf.iter().sum::<f64>() / n;
        let mr = ref_buf.iter().sum::<f64>() / n;
        for ((dst, &c), &r) in out.iter_mut().zip(curr_buf.iter()).zip(ref_buf.iter()) {
            *dst = ((c - mc) - self.gain * (r - mr)) / self.sigma;
        }
        true
    }
}

impl<G, CAM> Factor for PhotometricTwoViewFactor<G, CAM>
where
    G: ActsOnPoints3 + Send + Sync + 'static,
    CAM: CameraModel,
{
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let body = G::from_param_slice(params[0]);
        let reference = match self.free_reference {
            true => G::from_param_slice(params[1]),
            false => self.reference_body.clone(),
        };
        let t_sc = SE3::from_param_slice(params[if self.free_reference { 2 } else { 1 }]);
        let m = self.offsets.len();
        let mut curr_buf = vec![0.0; m];
        let mut ref_buf = vec![0.0; m];

        let mut jac = jacobian;
        if let Some(jac) = jac.as_mut() {
            jac.rb_mut().fill(0.0);
        }
        if !self.write_residual_at(
            &body,
            &reference,
            &t_sc,
            residual,
            &mut curr_buf,
            &mut ref_buf,
        ) {
            residual.fill(0.0);
            return;
        }
        let Some(jac) = jac.as_mut() else {
            return;
        };

        // Central differences on each block's tangent with reused scratch buffers.
        let dof = G::TangentVector::DIM;
        let mut plus_buf = vec![0.0; m];
        let mut minus_buf = vec![0.0; m];
        let mut tan_buf = vec![0.0; dof.max(SE3::DOF)];

        let write_col =
            |jac: &mut faer::mat::MatMut<'_, f64>, col: usize, plus: &[f64], minus: &[f64]| {
                for row in 0..m {
                    *jac.rb_mut().get_mut(row, col) = (plus[row] - minus[row]) / (2.0 * STEP);
                }
            };

        for k in 0..dof {
            tan_buf[..dof].fill(0.0);
            tan_buf[k] = STEP;
            let moved_p =
                body.right_plus(&G::TangentVector::from_slice(&tan_buf[..dof]), None, None);
            tan_buf[k] = -STEP;
            let moved_m =
                body.right_plus(&G::TangentVector::from_slice(&tan_buf[..dof]), None, None);
            if self.write_residual_at(
                &moved_p,
                &reference,
                &t_sc,
                &mut plus_buf,
                &mut curr_buf,
                &mut ref_buf,
            ) && self.write_residual_at(
                &moved_m,
                &reference,
                &t_sc,
                &mut minus_buf,
                &mut curr_buf,
                &mut ref_buf,
            ) {
                write_col(jac, k, &plus_buf, &minus_buf);
            }
        }

        let mut column = dof;
        if self.free_reference {
            for k in 0..dof {
                tan_buf[..dof].fill(0.0);
                tan_buf[k] = STEP;
                let moved_p = reference.right_plus(
                    &G::TangentVector::from_slice(&tan_buf[..dof]),
                    None,
                    None,
                );
                tan_buf[k] = -STEP;
                let moved_m = reference.right_plus(
                    &G::TangentVector::from_slice(&tan_buf[..dof]),
                    None,
                    None,
                );
                if self.write_residual_at(
                    &body,
                    &moved_p,
                    &t_sc,
                    &mut plus_buf,
                    &mut curr_buf,
                    &mut ref_buf,
                ) && self.write_residual_at(
                    &body,
                    &moved_m,
                    &t_sc,
                    &mut minus_buf,
                    &mut curr_buf,
                    &mut ref_buf,
                ) {
                    write_col(jac, column + k, &plus_buf, &minus_buf);
                }
            }
            column += dof;
        }

        for k in 0..SE3::DOF {
            tan_buf[..SE3::DOF].fill(0.0);
            tan_buf[k] = STEP;
            let moved_p = t_sc.right_plus(
                &<SE3 as LieGroup>::TangentVector::from_slice(&tan_buf[..SE3::DOF]),
                None,
                None,
            );
            tan_buf[k] = -STEP;
            let moved_m = t_sc.right_plus(
                &<SE3 as LieGroup>::TangentVector::from_slice(&tan_buf[..SE3::DOF]),
                None,
                None,
            );
            if self.write_residual_at(
                &body,
                &reference,
                &moved_p,
                &mut plus_buf,
                &mut curr_buf,
                &mut ref_buf,
            ) && self.write_residual_at(
                &body,
                &reference,
                &moved_m,
                &mut minus_buf,
                &mut curr_buf,
                &mut ref_buf,
            ) {
                write_col(jac, column + k, &plus_buf, &minus_buf);
            }
        }
    }

    fn residual_dim(&self) -> usize {
        self.offsets.len()
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        let poses = if self.free_reference { 2 } else { 1 };
        (self.offsets.len(), poses * G::TangentVector::DIM + SE3::DOF)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        match self.free_reference {
            true => expect_manifolds(
                variables,
                &[G::NAME, G::NAME, SE3::NAME],
                "PhotometricTwoViewFactor",
            ),
            false => expect_manifolds(variables, &[G::NAME, SE3::NAME], "PhotometricTwoViewFactor"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_manifolds::se23::SE23;
    use apex_sensor_models::camera::PinholeCamera;
    use nalgebra::UnitQuaternion;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn texture(x: f64, y: f64) -> f64 {
        128.0 + 50.0 * (40.0 * x).sin() * (35.0 * y).cos() + 30.0 * (70.0 * x + 50.0 * y).sin()
    }

    fn camera() -> PinholeCamera {
        PinholeCamera::from([400.0, 400.0, 320.0, 240.0])
    }

    /// The wall `z = 3` seen through extrinsic `t_sc` from body `body`.
    fn render(body: &SE23, t_sc: &SE3) -> Result<Arc<IntensityImage>, Box<dyn std::error::Error>> {
        let (origin, rotation) =
            PhotometricTwoViewFactor::<SE23, PinholeCamera>::camera_pose(body, t_sc)
                .ok_or("no camera pose")?;
        let cam = camera();
        let image = IntensityImage::from_fn(640, 480, |x, y| {
            let Ok(ray) = cam.unproject(&Vector2::new(x as f64, y as f64)) else {
                return 0.0;
            };
            let ray = rotation * ray;
            let hit = origin + ray * ((3.0 - origin.z) / ray.z);
            texture(hit.x, hit.y) as f32
        })?;
        Ok(Arc::new(image))
    }

    fn body(x: f64, yaw: f64) -> SE23 {
        SE23::new(
            Vector3::new(x, 0.05, 0.0),
            Vector3::zeros(),
            UnitQuaternion::from_euler_angles(0.02, -0.03, yaw),
        )
    }

    fn extrinsic() -> SE3 {
        SE3::new(
            Vector3::new(0.05, -0.02, 0.03),
            UnitQuaternion::from_euler_angles(0.01, -0.02, 0.015),
        )
    }

    fn factor(
        t_sc: &SE3,
    ) -> Result<PhotometricTwoViewFactor<SE23, PinholeCamera>, Box<dyn std::error::Error>> {
        let (a, b) = (body(0.0, 0.0), body(0.12, 0.05));
        Ok(PhotometricTwoViewFactor::new(
            camera(),
            render(&b, t_sc)?,
            ReferenceView {
                image: render(&a, t_sc)?,
                body: a,
            },
            PlanePoint {
                point: Vector3::new(0.2, -0.1, 3.0),
                normal: Vector3::new(0.0, 0.0, -1.0),
            },
            PhotometricTwoViewFactor::<SE23, PinholeCamera>::offsets_square(8),
            1.0,
            10.0,
        )?)
    }

    fn cost(f: &PhotometricTwoViewFactor<SE23, PinholeCamera>, body: &SE23, t_sc: &SE3) -> f64 {
        let mut r = vec![0.0; f.residual_dim()];
        f.linearize(
            &[body.as_param_slice(), t_sc.as_param_slice()],
            &mut r,
            None,
        );
        r.iter().map(|v| v * v).sum()
    }

    /// Both views rendered through the true extrinsic explain each other at
    /// the true pose; moving the body breaks that, and the Jacobian matches
    /// a coarser finite difference of the residual.
    #[test]
    fn two_views_agree_at_the_truth() -> TestResult {
        let t_sc = extrinsic();
        let f = factor(&t_sc)?;
        let truth = body(0.12, 0.05);
        let at_truth = cost(&f, &truth, &t_sc);
        assert!(
            at_truth / 64.0 < 0.05,
            "mean squared residual at truth {at_truth}"
        );
        let nudged = truth.right_plus(
            &<SE23 as LieGroup>::TangentVector::from_slice(&[
                0.01, 0.0, 0.0, 0.0, 0.004, 0.0, 0.0, 0.0, 0.0,
            ]),
            None,
            None,
        );
        assert!(cost(&f, &nudged, &t_sc) > 10.0 * at_truth.max(1.0));

        let (rows, cols) = f.jacobian_shape();
        let mut r = vec![0.0; rows];
        let mut jac = faer::Mat::<f64>::zeros(rows, cols);
        f.linearize(
            &[nudged.as_param_slice(), t_sc.as_param_slice()],
            &mut r,
            Some(jac.as_mut()),
        );
        let h = 1e-4;
        for col in [0, 4, 9, 13] {
            let shifted = |sign: f64| {
                let (mut b, mut e) = (nudged.clone(), t_sc.clone());
                if col < 9 {
                    let mut t = vec![0.0; 9];
                    t[col] = sign * h;
                    b = b.right_plus(
                        &<SE23 as LieGroup>::TangentVector::from_slice(&t),
                        None,
                        None,
                    );
                } else {
                    let mut t = [0.0; 6];
                    t[col - 9] = sign * h;
                    e = e.right_plus(
                        &<SE3 as LieGroup>::TangentVector::from_slice(&t),
                        None,
                        None,
                    );
                }
                let mut out = vec![0.0; rows];
                f.linearize(&[b.as_param_slice(), e.as_param_slice()], &mut out, None);
                out
            };
            let (p, m) = (shifted(1.0), shifted(-1.0));
            let mut error = 0.0;
            let mut scale = 0.0;
            for row in 0..rows {
                let fd = (p[row] - m[row]) / (2.0 * h);
                error += (jac[(row, col)] - fd).powi(2);
                scale += fd * fd;
            }
            assert!(
                error.sqrt() < 0.05 * scale.sqrt().max(1.0),
                "col {col}: {} vs {}",
                error.sqrt(),
                scale.sqrt()
            );
        }
        Ok(())
    }

    /// A common extrinsic error is mostly invisible between two nearby views
    /// — the reason the extrinsic must enter both.
    #[test]
    fn a_shared_extrinsic_error_largely_cancels() -> TestResult {
        let t_sc = extrinsic();
        let f = factor(&t_sc)?;
        let truth = body(0.12, 0.05);
        let off = t_sc.right_plus(
            &<SE3 as LieGroup>::TangentVector::from_slice(&[0.01, 0.0, 0.0, 0.0, 0.0, 0.0]),
            None,
            None,
        );
        let pose_error = truth.right_plus(
            &<SE23 as LieGroup>::TangentVector::from_slice(&[
                0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ]),
            None,
            None,
        );
        assert!(cost(&f, &truth, &off) < 0.5 * cost(&f, &pose_error, &t_sc));
        Ok(())
    }

    /// With the reference pose free the factor spans both poses and the
    /// extrinsic: zero residual at the truth, and a nudged reference shows in
    /// the residual and in its own Jacobian columns.
    #[test]
    fn a_free_reference_is_a_third_block() -> TestResult {
        let t_sc = extrinsic();
        let f = factor(&t_sc)?.with_free_reference();
        let (reference, current) = (body(0.0, 0.0), body(0.12, 0.05));
        let (rows, cols) = f.jacobian_shape();
        assert_eq!(cols, 9 + 9 + 6);
        let eval = |r: &SE23| {
            let mut out = vec![0.0; rows];
            f.linearize(
                &[
                    current.as_param_slice(),
                    r.as_param_slice(),
                    t_sc.as_param_slice(),
                ],
                &mut out,
                None,
            );
            out.iter().map(|v| v * v).sum::<f64>()
        };
        let at_truth = eval(&reference);
        assert!(
            at_truth / 64.0 < 0.05,
            "mean squared residual at truth {at_truth}"
        );
        let nudged = reference.right_plus(
            &<SE23 as LieGroup>::TangentVector::from_slice(&[
                0.01, 0.0, 0.0, 0.0, 0.004, 0.0, 0.0, 0.0, 0.0,
            ]),
            None,
            None,
        );
        assert!(eval(&nudged) > 10.0 * at_truth.max(1.0));
        let mut r = vec![0.0; rows];
        let mut jac = faer::Mat::<f64>::zeros(rows, cols);
        f.linearize(
            &[
                current.as_param_slice(),
                nudged.as_param_slice(),
                t_sc.as_param_slice(),
            ],
            &mut r,
            Some(jac.as_mut()),
        );
        let reference_columns: f64 = (0..rows)
            .flat_map(|row| (9..18).map(move |c| (row, c)))
            .map(|(row, c)| jac[(row, c)].abs())
            .sum();
        assert!(reference_columns > 0.0);
        Ok(())
    }

    #[test]
    fn construction_rejects_bad_input() -> TestResult {
        let t_sc = extrinsic();
        let image = render(&body(0.0, 0.0), &t_sc)?;
        let make = |normal: Vector3<f64>, gain: f64| {
            PhotometricTwoViewFactor::<SE23, PinholeCamera>::new(
                camera(),
                image.clone(),
                ReferenceView {
                    image: image.clone(),
                    body: body(0.0, 0.0),
                },
                PlanePoint {
                    point: Vector3::new(0.0, 0.0, 3.0),
                    normal,
                },
                PhotometricTwoViewFactor::<SE23, PinholeCamera>::offsets_square(4),
                gain,
                10.0,
            )
        };
        assert!(make(Vector3::new(0.0, 0.0, 2.0), 1.0).is_err());
        assert!(make(Vector3::new(0.0, 0.0, -1.0), 0.0).is_err());
        assert!(make(Vector3::new(0.0, 0.0, -1.0), 1.0).is_ok());
        Ok(())
    }

    /// The factor on group `G`, with images rendered from the equivalent
    /// `SE23` poses, checked column by column away from the truth.
    fn conforms_on<G: ActsOnPoints3 + Send + Sync + 'static>(
        lift: impl Fn(&SE23) -> G,
    ) -> TestResult {
        let t_sc = extrinsic();
        let (a, b) = (body(0.0, 0.0), body(0.12, 0.05));
        let f = PhotometricTwoViewFactor::<G, PinholeCamera>::new(
            camera(),
            render(&b, &t_sc)?,
            ReferenceView {
                image: render(&a, &t_sc)?,
                body: lift(&a),
            },
            PlanePoint {
                point: Vector3::new(0.2, -0.1, 3.0),
                normal: Vector3::new(0.0, 0.0, -1.0),
            },
            PhotometricTwoViewFactor::<G, PinholeCamera>::offsets_square(8),
            1.0,
            10.0,
        )?;
        let step = |dof: usize, col: usize, size: f64| {
            let mut t = vec![0.0; dof];
            t[col] = size;
            t
        };
        let pose = lift(&b).right_plus(
            &<G::TangentVector as Tangent<G>>::from_slice(&step(G::DOF, 0, 0.01)),
            None,
            None,
        );
        let (rows, cols) = f.jacobian_shape();
        assert_eq!(cols, G::DOF + 6);
        let mut r = vec![0.0; rows];
        let mut jac = faer::Mat::<f64>::zeros(rows, cols);
        f.linearize(
            &[pose.as_param_slice(), t_sc.as_param_slice()],
            &mut r,
            Some(jac.as_mut()),
        );
        let h = 1e-4;
        for col in 0..cols {
            let shifted = |sign: f64| {
                let (mut p, mut e) = (pose.clone(), t_sc.clone());
                if col < G::DOF {
                    let t = step(G::DOF, col, sign * h);
                    p = p.right_plus(
                        &<G::TangentVector as Tangent<G>>::from_slice(&t),
                        None,
                        None,
                    );
                } else {
                    let t = step(6, col - G::DOF, sign * h);
                    e = e.right_plus(
                        &<SE3 as LieGroup>::TangentVector::from_slice(&t),
                        None,
                        None,
                    );
                }
                let mut out = vec![0.0; rows];
                f.linearize(&[p.as_param_slice(), e.as_param_slice()], &mut out, None);
                out
            };
            let (p, m) = (shifted(1.0), shifted(-1.0));
            let mut error = 0.0;
            let mut scale = 0.0;
            for row in 0..rows {
                let fd = (p[row] - m[row]) / (2.0 * h);
                error += (jac[(row, col)] - fd).powi(2);
                scale += fd * fd;
            }
            assert!(
                error.sqrt() < 0.05 * scale.sqrt().max(1.0),
                "{} col {col}: {} vs {}",
                G::NAME,
                error.sqrt(),
                scale.sqrt()
            );
        }
        Ok(())
    }

    #[test]
    fn jacobian_matches_fd_on_se3_and_sim3() -> TestResult {
        use apex_manifolds::sim3::Sim3;

        conforms_on(|b| SE3::new(b.translation(), b.rotation_quaternion()))?;
        conforms_on(|b| Sim3::new(b.translation(), b.rotation_quaternion(), 1.0))
    }
}
