#include "forces.hpp"
#include <cmath>

PairResult dipolePair(const Vec3& r, const Vec3& mi, const Vec3& mj) {
    const double d2 = r.squaredNorm(), d = std::sqrt(d2);
    const Vec3 rh = r / d;
    const double inv3 = 1.0 / (d2 * d), inv4 = inv3 / d;
    const double ai = mi.dot(rh), aj = mj.dot(rh), mm = mi.dot(mj);

    PairResult p;
    p.energy = (mm - 3.0 * ai * aj) * inv3;
    p.fi = 3.0 * inv4 * (ai * mj + aj * mi + (mm - 5.0 * ai * aj) * rh);
    // Field of j at i, and of i at j (rh flips sign, but enters twice).
    const Vec3 Bi = (3.0 * aj * rh - mj) * inv3;
    const Vec3 Bj = (3.0 * ai * rh - mi) * inv3;
    p.ti = mi.cross(Bi);  // the original had (-1/3) here, which is 0 in integer math
    p.tj = mj.cross(Bj);
    return p;
}

PairResult wcaPair(const Vec3& r, double sigma) {
    PairResult p{Vec3::Zero(), Vec3::Zero(), Vec3::Zero(), 0.0};
    const double d2 = r.squaredNorm();
    const double rcut2 = std::pow(2.0, 1.0 / 3.0) * sigma * sigma;
    if (d2 >= rcut2) return p;
    const double s2 = sigma * sigma / d2, s6 = s2 * s2 * s2, s12 = s6 * s6;
    p.energy = 4.0 * (s12 - s6) + 1.0;
    p.fi = (24.0 * (2.0 * s12 - s6) / d2) * r;
    return p;
}
