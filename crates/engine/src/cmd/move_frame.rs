//! A Move/Copy orientation frame. `translate` and `axis` are then along that frame, and the
//! command stores the same move in world axes, so a saved design rebuilds without the face.
//!
//! A planar face gives Z as its outward normal and X, Y in the face, from the face's own plane.
//! A cylinder gives Z along its axis. `place` sets the turn's pivot when `origin` is omitted.

use serde_json::{Value, json};
use solidcore_record::{Plane, Vec3};
use solidcraft_doc::expr::Kind;
use solidcraft_geom::Mesh;
use solidcraft_geom::prelude::*;

use super::features::point_param;
use crate::params::{bad, direction3, vec3};
use crate::{Result, Session};

const CMD: &str = "solid.move";

/// Where a face frame puts the turn when `origin` is left out.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Place {
    Centroid,
    Point,
}

/// Axes, the picked point, and the face centre, all in world coordinates.
struct FaceFrame {
    axes: [Vec3; 3],
    point: Vec3,
    centroid: Vec3,
}

/// `solid.move` parameters with `frame` written out as world `translate`, `axis` and `origin`.
/// `None` when there is no frame. The feature then stores that world move, not the face.
pub(crate) fn resolve(s: &Session, p: &Value) -> Result<Option<Value>> {
    let Some(frame) = p.get("frame") else { return Ok(None) };
    if p.get("matrix").is_some() {
        return Err(bad(CMD, "frame cannot be combined with matrix"));
    }
    if p.get("about").is_some() {
        return Err(bad(CMD, "frame cannot be combined with about"));
    }
    let frame = frame.as_object().ok_or_else(|| bad(CMD, "`frame` must be an object"))?;
    for key in frame.keys() {
        if !matches!(key.as_str(), "face" | "body" | "x" | "y" | "z" | "place") {
            return Err(bad(CMD, format!("`frame.{key}` is not a frame field")));
        }
    }
    let face = optional_point(frame, "face")?;
    let axes_given = ["x", "y", "z"]
        .map(|key| frame.get(key).map(|v| direction3(v).ok_or_else(|| bad(CMD, format!("`frame.{key}` must be a non-zero direction [x, y, z]")))));
    let any_axis = axes_given.iter().any(Option::is_some);
    let place = match frame.get("place") {
        None => None,
        Some(Value::String(s)) if s == "centroid" => Some(Place::Centroid),
        Some(Value::String(s)) if s == "point" => Some(Place::Point),
        Some(_) => return Err(bad(CMD, "`frame.place` must be centroid or point")),
    };
    let (axes, snap) = match (face, any_axis) {
        (Some(_), true) => return Err(bad(CMD, "frame takes a face or axes, not both")),
        (None, false) => return Err(bad(CMD, "frame needs a face or the axes x, y and z")),
        (Some(at), false) => {
            let body = match frame.get("body") {
                None => None,
                Some(Value::String(name)) if !name.trim().is_empty() && name.len() <= 512 => Some(name.clone()),
                Some(_) => return Err(bad(CMD, "`frame.body` must name a body")),
            };
            let found = face_frame(s, at, body.as_deref())?;
            // An explicit origin stays; `place` fills one in only when `origin` is omitted.
            let snap = place.map(|place| match place {
                Place::Centroid => found.centroid,
                Place::Point => found.point,
            });
            (found.axes, snap)
        }
        (None, true) => {
            if place.is_some() {
                return Err(bad(CMD, "`frame.place` needs a face"));
            }
            let [x, y, z] = axes_given.map(|slot| match slot {
                Some(Ok(v)) => Ok(v),
                Some(Err(e)) => Err(e),
                None => Err(bad(CMD, "frame axes need x, y and z")),
            });
            (orthonormal(x?, y?, z?)?, None)
        }
    };
    let translate = point_param(s, p, "translate", CMD)?.unwrap_or_else(|| solidcraft_doc::point_expr(Vec3::ZERO));
    let texts = [translate[0].as_str(), translate[1].as_str(), translate[2].as_str()];
    let world = [0, 1, 2].map(|row| combine(texts, [component(axes[0], row), component(axes[1], row), component(axes[2], row)]));
    if world.iter().any(|expr| expr.len() > 4096) {
        return Err(bad(CMD, "the frame makes a translation expression that is too long"));
    }
    for (axis, expr) in ["x", "y", "z"].into_iter().zip(world.iter()) {
        let value = s.doc.eval(expr, Kind::Length).map_err(|err| bad(CMD, format!("frame translate {axis}: {err}")))?;
        if !(value.is_finite() && value.abs() < 1e9) {
            return Err(bad(CMD, format!("frame translate {axis} is out of range")));
        }
    }
    let mut out = p.clone();
    if let Some(obj) = out.as_object_mut() {
        obj.remove("frame");
        obj.insert("translate".into(), json!(world));
        if let Some(axis) = p.get("axis") {
            let local = direction3(axis).ok_or_else(|| bad(CMD, "axis must be a finite non-zero [x, y, z]"))?;
            let turned = axes[0] * local.x + axes[1] * local.y + axes[2] * local.z;
            let turned = turned.normalized().ok_or_else(|| bad(CMD, "axis must be non-zero"))?;
            obj.insert("axis".into(), json!([turned.x, turned.y, turned.z]));
        }
        if p.get("origin").is_none()
            && let Some(at) = snap
        {
            obj.insert("origin".into(), json!([mm(at.x), mm(at.y), mm(at.z)]));
        }
    }
    Ok(Some(out))
}

/// Right-handed axes of a planar face: Z is the outward normal, X and Y lie in the face.
pub fn axes_of_plane(plane: &Plane) -> Option<[Vec3; 3]> {
    let x = plane.x.normalized()?;
    let z = plane.x.cross(plane.y).normalized()?;
    let y = z.cross(x);
    (x.is_finite() && y.is_finite() && z.is_finite()).then_some([x, y, z])
}

/// Right-handed axes of a cylinder: Z along its axis, X from the axis toward `at`.
pub fn axes_of_cylinder(origin: Vec3, axis: Vec3, at: Vec3) -> Option<[Vec3; 3]> {
    let z = solidcraft_doc::construct::canonical_dir(axis).normalized()?;
    let radial = (at - origin) - z * (at - origin).dot(z);
    let x = radial.normalized()?;
    let y = z.cross(x);
    (x.is_finite() && y.is_finite() && z.is_finite()).then_some([x, y, z])
}

/// Area-weighted centre of the display triangles of face `face`.
pub fn face_mesh_centroid(mesh: &Mesh, face: usize) -> Option<Vec3> {
    let mut sum = Vec3::ZERO;
    let mut area = 0.0;
    for (tri, &owner) in mesh.triangles.iter().zip(mesh.tri_face.iter()) {
        if owner as usize != face {
            continue;
        }
        let [ia, ib, ic] = *tri;
        let (Some(a), Some(b), Some(c)) = (mesh.positions.get(ia as usize), mesh.positions.get(ib as usize), mesh.positions.get(ic as usize)) else {
            continue;
        };
        let patch = (*b - *a).cross(*c - *a);
        let patch_area = 0.5 * patch.len();
        if patch_area < 1e-18 {
            continue;
        }
        sum += (*a + *b + *c) * (patch_area / 3.0);
        area += patch_area;
    }
    (area > 1e-18).then_some(sum / area)
}

fn face_frame(s: &Session, at: Vec3, body: Option<&str>) -> Result<FaceFrame> {
    if !at.is_finite() {
        return Err(bad(CMD, "`frame.face` must be a finite point"));
    }
    let world = s.world_state().map_err(|err| bad(CMD, err.to_string()))?;
    match solidcraft_doc::project::pick_planar_face(&world, body, at) {
        Ok((name, _, plane)) => {
            let owner = world.body(&name).ok_or_else(|| bad(CMD, format!("body `{name}` does not exist")))?;
            let axes = axes_of_plane(&plane).ok_or_else(|| bad(CMD, "that face has no usable plane"))?;
            let index = planar_index(owner, at, &plane).ok_or_else(|| bad(CMD, "that face has no usable plane"))?;
            let point = at - axes[2] * (at - plane.origin).dot(axes[2]);
            let centroid = face_mesh_centroid(&owner.mesh(), index).unwrap_or(point);
            Ok(FaceFrame { axes, point, centroid })
        }
        Err(reason) => {
            cylinder_frame(&world, body, at).ok_or_else(|| bad(CMD, format!("`frame.face` must lie on a planar face or a cylinder: {reason}")))
        }
    }
}

fn planar_index(body: &solidcraft_doc::ModelBody, at: Vec3, plane: &Plane) -> Option<usize> {
    let tol = (body.body.size() * 1e-9).max(1e-6);
    let hits = solidcraft_kernel::guard("move frame face", || Ok(solidcraft_kernel::query::Query::of(&body.body).faces_at(at, tol))).ok()?;
    hits.into_iter()
        .map(|(_, index)| index)
        .find(|index| body.body.planar_face(*index).is_some_and(|face| solidcraft_kernel::planar::same_plane(&face, plane)))
}

fn cylinder_frame(world: &solidcraft_doc::ModelState, body: Option<&str>, at: Vec3) -> Option<FaceFrame> {
    let mut found: Vec<FaceFrame> = Vec::new();
    for owner in world.bodies.iter().filter(|b| body.is_none_or(|name| b.name == name) && !b.body.is_mesh()) {
        let tol = (owner.body.size() * 1e-9).max(1e-6);
        let Ok(hits) = solidcraft_kernel::guard("move frame cylinder", || Ok(solidcraft_kernel::query::Query::of(&owner.body).faces_at(at, tol)))
        else {
            continue;
        };
        for (_, index) in hits {
            let Ok(Some(surface)) = solidcraft_kernel::guard("move frame cylinder", || Ok(solidcraft_kernel::face_surface(&owner.body, index)))
            else {
                continue;
            };
            let solidcraft_kernel::FaceSurface::Cylinder { origin, axis, .. } = surface else { continue };
            let Some(axes) = axes_of_cylinder(origin, axis.into(), at) else { continue };
            let point = origin + axes[2] * (at - origin).dot(axes[2]);
            let centroid = face_mesh_centroid(&owner.mesh(), index).map(|c| origin + axes[2] * (c - origin).dot(axes[2])).unwrap_or(point);
            found.push(FaceFrame { axes, point, centroid });
        }
    }
    let axis = found.first()?.axes[2];
    // One axis: a point on a seam of two equal cylinders is still that axis.
    found.iter().all(|frame| frame.axes[2].cross(axis).len() < 1e-6).then(|| found.swap_remove(0))
}

fn orthonormal(x: Vec3, y: Vec3, z: Vec3) -> Result<[Vec3; 3]> {
    let x = x.normalized().ok_or_else(|| bad(CMD, "frame axes must be non-zero"))?;
    let z = z.normalized().ok_or_else(|| bad(CMD, "frame axes must be non-zero"))?;
    let y = y.normalized().ok_or_else(|| bad(CMD, "frame axes must be non-zero"))?;
    if x.cross(z).len() < 1e-8 {
        return Err(bad(CMD, "frame axes x and z must not be parallel"));
    }
    let y_want = z.cross(x).normalized().ok_or_else(|| bad(CMD, "frame axes x and z must not be parallel"))?;
    if y.dot(y_want) < 1.0 - 1e-4 {
        return Err(bad(CMD, "frame axes must be right-handed, with y along z × x"));
    }
    let y = y_want;
    let z = x.cross(y);
    Ok([x, y, z])
}

fn optional_point(frame: &serde_json::Map<String, Value>, key: &str) -> Result<Option<Vec3>> {
    match frame.get(key) {
        None => Ok(None),
        Some(v) => match vec3(v) {
            Some(p) if p.x.is_finite() && p.y.is_finite() && p.z.is_finite() => Ok(Some(p)),
            _ => Err(bad(CMD, format!("`frame.{key}` must be a finite point [x, y, z]"))),
        },
    }
}

/// `cx * ex + cy * ey + cz * ez` as one length expression. A zero coefficient is left out.
fn combine(exprs: [&str; 3], coeffs: [f64; 3]) -> String {
    let mut parts = Vec::new();
    for (expr, coeff) in exprs.iter().zip(coeffs) {
        if coeff.abs() < 1e-12 {
            continue;
        }
        let coeff = format_coeff(coeff);
        if coeff == "1" {
            parts.push(format!("({expr})"));
        } else if coeff == "-1" {
            parts.push(format!("-({expr})"));
        } else {
            parts.push(format!("({coeff}) * ({expr})"));
        }
    }
    if parts.is_empty() { "0 mm".to_string() } else { parts.join(" + ") }
}

fn format_coeff(v: f64) -> String {
    let text = format!("{v:.12}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text.is_empty() || text == "-" || text == "-0" { "0".to_string() } else { text.to_string() }
}

fn mm(v: f64) -> String {
    format!("{v} mm")
}

fn component(v: Vec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}
