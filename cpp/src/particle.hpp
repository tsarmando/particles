#pragma once
// Ferrofluid model in reduced units:
//   length  : particle diameter sigma
//   energy  : kT (thermal energy)
//   mass    : particle mass
//   dipole  : mu* = sqrt(lambda), where lambda = mu0 m^2 / (4 pi sigma^3 kT)
//             is the dipolar coupling constant (~1-5 for 10-15 nm magnetite).
// Particles are soft spheres (WCA repulsion) with a point dipole at the center.
#include <Eigen/Dense>
#include <vector>

using Vec3 = Eigen::Vector3d;

struct Particle {
    Vec3 r = Vec3::Zero();  // position
    Vec3 v = Vec3::Zero();  // velocity
    Vec3 u = Vec3::UnitZ(); // unit dipole orientation
    Vec3 w = Vec3::Zero();  // angular velocity (kept perpendicular to u)
    Vec3 f = Vec3::Zero();  // force
    Vec3 t = Vec3::Zero();  // torque
    double diam = 1.0;
};

// Axis-aligned periodic box.
struct Box {
    Vec3 lo, hi;
    Vec3 length() const { return hi - lo; }
    Vec3 center() const { return 0.5 * (lo + hi); }

    // Map a point back into [lo, hi).
    Vec3 wrap(Vec3 p) const {
        Vec3 L = length();
        for (int k = 0; k < 3; ++k) {
            p[k] -= L[k] * std::floor((p[k] - lo[k]) / L[k]);
            if (p[k] >= hi[k]) p[k] = lo[k]; // guard against round-off
        }
        return p;
    }
    // Minimum-image displacement a - b.
    Vec3 minImage(const Vec3& a, const Vec3& b) const {
        Vec3 d = a - b, L = length();
        for (int k = 0; k < 3; ++k) d[k] -= L[k] * std::round(d[k] / L[k]);
        return d;
    }
};
