//! LiDAR foreground depth-discontinuity and intensity edge extraction.
//!
//! Within each ring (or elevation-quantized pseudo-ring when ring indices are
//! omitted), returns are sorted by azimuth and checked against their immediate
//! neighbors. Only the **foreground** (smaller-range) return at a depth jump
//! is kept so occluded background points do not bleed across silhouette edges.

use std::collections::BTreeMap;

use nalgebra::Vector3;

/// One LiDAR return supplied to [`extract_lidar_edges`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LidarRingReturn {
    /// Point position in the LiDAR frame, metres.
    pub xyz: Vector3<f64>,
    /// Return intensity.
    pub intensity: f32,
    /// Laser ring index when available; `None` falls back to quantized elevation.
    pub ring: Option<u16>,
    /// Per-point timestamp offset relative to scan header, seconds.
    pub offset_s: f64,
}

/// Options for [`extract_lidar_edges`].
#[derive(Debug, Clone, PartialEq)]
pub struct LidarEdgeOptions {
    /// Absolute depth jump threshold between adjacent ring returns, metres.
    pub depth_jump_abs_m: f64,
    /// Relative depth jump fraction (`other_range - cur_range > rel * cur_range`).
    pub depth_jump_rel: f64,
    /// Intensity jump threshold for reflectivity edges (`None` disables).
    pub intensity_jump: Option<f32>,
    /// Minimum LiDAR point range, metres.
    pub min_range_m: f64,
    /// Maximum LiDAR point range, metres.
    pub max_range_m: f64,
}

impl Default for LidarEdgeOptions {
    fn default() -> Self {
        Self {
            depth_jump_abs_m: 0.25,
            depth_jump_rel: 0.08,
            intensity_jump: Some(40.0),
            min_range_m: 0.5,
            max_range_m: 60.0,
        }
    }
}

/// One extracted LiDAR depth-discontinuity or intensity edge point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LidarEdgePoint {
    /// Point position in the LiDAR frame, metres.
    pub xyz: Vector3<f64>,
    /// Per-point timestamp offset relative to scan header, seconds.
    pub offset_s: f64,
    /// Relative edge strength weight in `[0.25, 1.0]`.
    pub weight: f64,
    /// `true` when triggered by a foreground depth jump, `false` for intensity-only.
    pub is_depth_edge: bool,
}

/// Extract foreground depth-discontinuity and intensity edge points from `points`.
pub fn extract_lidar_edges(
    points: &[LidarRingReturn],
    options: &LidarEdgeOptions,
) -> Vec<LidarEdgePoint> {
    struct RingPoint {
        az: f64,
        range: f64,
        intensity: f32,
        xyz: Vector3<f64>,
        offset_s: f64,
    }
    let mut rings: BTreeMap<i32, Vec<RingPoint>> = BTreeMap::new();
    for p in points {
        let range = p.xyz.norm();
        if !(range.is_finite() && range >= options.min_range_m && range <= options.max_range_m) {
            continue;
        }
        let ring_key = match p.ring {
            Some(r) => i32::from(r),
            None => {
                let elev = (p.xyz.z / range).clamp(-1.0, 1.0).asin();
                (elev.to_degrees() * 2.0).round() as i32
            }
        };
        let az = p.xyz.y.atan2(p.xyz.x);
        rings.entry(ring_key).or_default().push(RingPoint {
            az,
            range,
            intensity: p.intensity,
            xyz: p.xyz,
            offset_s: p.offset_s,
        });
    }

    let mut edges = Vec::new();
    for (_, mut pts) in rings {
        if pts.len() < 3 {
            continue;
        }
        pts.sort_unstable_by(|a, b| a.az.total_cmp(&b.az));
        for i in 0..pts.len() {
            let cur = &pts[i];
            let mut is_edge = false;
            let mut is_depth_edge = false;
            let mut max_jump = 0.0_f64;
            for nb in [i.checked_sub(1), (i + 1 < pts.len()).then_some(i + 1)]
                .into_iter()
                .flatten()
            {
                let other = &pts[nb];
                let thresh = options
                    .depth_jump_abs_m
                    .max(options.depth_jump_rel * cur.range);
                if thresh > 0.0 && other.range - cur.range > thresh {
                    is_edge = true;
                    is_depth_edge = true;
                    max_jump = max_jump.max((other.range - cur.range) / thresh);
                } else if let Some(ij) = options.intensity_jump
                    && (cur.intensity - other.intensity).abs() > ij
                    && (other.range - cur.range).abs() <= thresh
                {
                    is_edge = true;
                    max_jump = max_jump.max(0.5);
                }
            }
            if is_edge {
                edges.push(LidarEdgePoint {
                    xyz: cur.xyz,
                    offset_s: cur.offset_s,
                    weight: (max_jump / (1.0 + max_jump)).clamp(0.25, 1.0),
                    is_depth_edge,
                });
            }
        }
    }
    edges
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_foreground_only_at_depth_discontinuities() {
        let mut pts = Vec::new();
        for i in 0..20 {
            let az = -0.5 + 0.05 * f64::from(i);
            let r = if (8..=11).contains(&i) { 4.0 } else { 10.0 };
            pts.push(LidarRingReturn {
                xyz: Vector3::new(r * az.cos(), r * az.sin(), 0.0),
                intensity: 10.0,
                ring: Some(0),
                offset_s: 0.0,
            });
        }
        let edges = extract_lidar_edges(&pts, &LidarEdgeOptions::default());
        assert_eq!(edges.len(), 2);
        for e in &edges {
            assert!(e.xyz.norm() < 5.0);
            assert!(e.is_depth_edge);
        }
    }

    #[test]
    fn intensity_jump_on_planar_surface_emits_intensity_edge() {
        let pts: Vec<LidarRingReturn> = (0..10)
            .map(|i| {
                let az = 0.02 * f64::from(i);
                let r = 6.0;
                LidarRingReturn {
                    xyz: Vector3::new(r * az.cos(), r * az.sin(), 0.0),
                    intensity: if i < 5 { 10.0 } else { 90.0 },
                    ring: None,
                    offset_s: 0.0,
                }
            })
            .collect();
        let edges = extract_lidar_edges(&pts, &LidarEdgeOptions::default());
        assert_eq!(edges.len(), 2);
        assert!(edges.iter().all(|e| !e.is_depth_edge));
    }

    #[test]
    fn zenith_and_zero_threshold_do_not_produce_nan_weights() {
        let pts = vec![
            LidarRingReturn {
                xyz: Vector3::new(0.0, 0.0, 5.0),
                intensity: 10.0,
                ring: None,
                offset_s: 0.0,
            },
            LidarRingReturn {
                xyz: Vector3::new(0.0, 0.0, 6.0),
                intensity: 10.0,
                ring: None,
                offset_s: 0.0,
            },
            LidarRingReturn {
                xyz: Vector3::new(0.0, 0.0, 7.0),
                intensity: 10.0,
                ring: None,
                offset_s: 0.0,
            },
        ];
        let opts = LidarEdgeOptions {
            depth_jump_abs_m: 0.0,
            depth_jump_rel: 0.0,
            ..LidarEdgeOptions::default()
        };
        let edges = extract_lidar_edges(&pts, &opts);
        assert!(edges.iter().all(|e| e.weight.is_finite()));
    }
}
