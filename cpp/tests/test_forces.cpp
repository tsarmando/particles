#include <gtest/gtest.h>

#include <cmath>

#include "forces.hpp"

namespace {

const Vec3 kMi(0.3, 1.1, -0.5), kMj(-0.8, 0.2, 0.9);

double dipoleEnergy(const Vec3& r, const Vec3& mi, const Vec3& mj) {
    return dipolePair(r, mi, mj).energy;
}

TEST(Dipole, ForceIsMinusGradientOfEnergy) {
    const Vec3 r(1.3, -0.4, 0.7);
    const PairResult p = dipolePair(r, kMi, kMj);
    const double h = 1e-6;
    for (int k = 0; k < 3; ++k) {
        Vec3 e = Vec3::Zero();
        e[k] = h;
        const double g = (dipoleEnergy(r + e, kMi, kMj) - dipoleEnergy(r - e, kMi, kMj)) / (2 * h);
        EXPECT_NEAR(p.fi[k], -g, 1e-6) << "axis " << k;
    }
}

TEST(Dipole, TorqueIsMinusAngularDerivative) {
    // Rotating m_i by angle a about axis n changes U at rate -n . torque_i.
    const Vec3 r(0.9, 0.8, -1.1);
    const PairResult p = dipolePair(r, kMi, kMj);
    const double h = 1e-6;
    for (const Vec3& n : {Vec3::UnitX().eval(), Vec3::UnitY().eval(), Vec3::UnitZ().eval()}) {
        auto rot = [&](const Vec3& m, double a) { return Eigen::AngleAxisd(a, n) * m; };
        double gi = (dipoleEnergy(r, rot(kMi, h), kMj) - dipoleEnergy(r, rot(kMi, -h), kMj)) / (2 * h);
        double gj = (dipoleEnergy(r, kMi, rot(kMj, h)) - dipoleEnergy(r, kMi, rot(kMj, -h))) / (2 * h);
        EXPECT_NEAR(p.ti.dot(n), -gi, 1e-6);
        EXPECT_NEAR(p.tj.dot(n), -gj, 1e-6);
    }
}

TEST(Dipole, SwappingParticlesGivesOppositeForce) {
    const Vec3 r(1.3, -0.4, 0.7);
    const PairResult ij = dipolePair(r, kMi, kMj);
    const PairResult ji = dipolePair(-r, kMj, kMi);
    EXPECT_NEAR((ij.fi + ji.fi).norm(), 0.0, 1e-12);
    EXPECT_NEAR(ij.energy, ji.energy, 1e-12);
    EXPECT_NEAR((ij.ti - ji.tj).norm(), 0.0, 1e-12);
}

TEST(Dipole, KnownConfigurations) {
    const Vec3 z = Vec3::UnitZ();
    // Head to tail along z: U = -2/r^3, attractive.
    PairResult a = dipolePair(2.0 * z, z, z);
    EXPECT_NEAR(a.energy, -2.0 / 8.0, 1e-12);
    EXPECT_LT(a.fi.z(), 0.0);
    EXPECT_NEAR(a.fi.z(), -6.0 / 16.0, 1e-12);  // F = -dU/dr = -6/r^4
    // Side by side, parallel: U = +1/r^3, repulsive.
    PairResult b = dipolePair(2.0 * Vec3::UnitX(), z, z);
    EXPECT_NEAR(b.energy, 1.0 / 8.0, 1e-12);
    EXPECT_GT(b.fi.x(), 0.0);
    // Aligned dipoles feel no torque.
    EXPECT_NEAR(a.ti.norm() + b.ti.norm(), 0.0, 1e-15);
}

TEST(Dipole, TorqueOnPerpendicularDipole) {
    // m_i along x sits above m_j (along z): field of j at i is 2/r^3 z,
    // so torque_i = x cross (2/r^3 z) = -2/r^3 y.
    PairResult p = dipolePair(Vec3(0, 0, 2), Vec3::UnitX(), Vec3::UnitZ());
    EXPECT_NEAR((p.ti - Vec3(0, -2.0 / 8.0, 0)).norm(), 0.0, 1e-12);
}

TEST(Wca, ZeroAtAndBeyondCutoff) {
    const double rc = std::pow(2.0, 1.0 / 6.0);
    PairResult p = wcaPair(Vec3(rc + 1e-9, 0, 0), 1.0);
    EXPECT_EQ(p.energy, 0.0);
    EXPECT_EQ(p.fi.norm(), 0.0);
    PairResult q = wcaPair(Vec3(rc - 1e-6, 0, 0), 1.0);
    EXPECT_NEAR(q.energy, 0.0, 1e-9);  // continuous energy at the cutoff
    EXPECT_NEAR(q.fi.norm(), 0.0, 1e-4);
}

TEST(Wca, RepulsiveAndMinusGradient) {
    const Vec3 r(0.6, 0.5, 0.3);
    PairResult p = wcaPair(r, 1.0);
    EXPECT_GT(p.fi.dot(r), 0.0);
    const double h = 1e-7;
    for (int k = 0; k < 3; ++k) {
        Vec3 e = Vec3::Zero();
        e[k] = h;
        double g = (wcaPair(r + e, 1.0).energy - wcaPair(r - e, 1.0).energy) / (2 * h);
        EXPECT_NEAR(p.fi[k], -g, 1e-4 * std::abs(g) + 1e-6);
    }
}

}  // namespace
