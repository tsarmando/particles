#include <gtest/gtest.h>

#include <cmath>

#include "sim.hpp"

namespace {

Params makeParams(int n, double side, double lambda, double gamma) {
    Params p;
    p.n = n;
    p.dt = 0.002;
    p.rc = 3.5;
    p.lambda = lambda;
    p.kT = 1.0;
    p.gamma = gamma;
    p.box = Box{Vec3::Zero(), Vec3::Constant(side)};
    return p;
}

TEST(Init, LatticeStartIsSane) {
    Params p = makeParams(216, 8.0, 2.0, 1.0);
    std::mt19937_64 rng(1);
    auto ps = init(p, rng);
    Vec3 mom = Vec3::Zero();
    double minDist = 1e9;
    for (size_t i = 0; i < ps.size(); ++i) {
        EXPECT_NEAR(ps[i].u.norm(), 1.0, 1e-12);
        EXPECT_NEAR(ps[i].w.dot(ps[i].u), 0.0, 1e-12);
        mom += ps[i].v;
        for (size_t j = i + 1; j < ps.size(); ++j)
            minDist = std::min(minDist, p.box.minImage(ps[i].r, ps[j].r).norm());
    }
    EXPECT_NEAR(mom.norm(), 0.0, 1e-10);
    EXPECT_GT(minDist, 1.0);
}

TEST(Forces, OctreeMatchesBruteForce) {
    Params p = makeParams(400, 9.0, 3.0, 1.0);
    std::mt19937_64 rng(2);
    auto ps = init(p, rng);
    std::uniform_real_distribution<double> U(-0.3, 0.3);
    for (auto& q : ps) q.r = p.box.wrap(q.r + Vec3(U(rng), U(rng), U(rng)));
    auto ref = ps;
    Energies a = computeForces(ps, p), b = bruteForces(ref, p);
    EXPECT_NEAR(a.potential(), b.potential(), 1e-9 * std::abs(b.potential()));
    for (size_t i = 0; i < ps.size(); ++i) {
        EXPECT_NEAR((ps[i].f - ref[i].f).norm(), 0.0, 1e-9);
        EXPECT_NEAR((ps[i].t - ref[i].t).norm(), 0.0, 1e-9);
    }
}

TEST(Forces, NetForceIsZero) {
    // Newton's third law: pair forces cancel (torques need not).
    Params p = makeParams(300, 9.0, 3.0, 1.0);
    std::mt19937_64 rng(3);
    auto ps = init(p, rng);
    computeForces(ps, p);
    Vec3 net = Vec3::Zero();
    for (const auto& q : ps) net += q.f;
    EXPECT_NEAR(net.norm(), 0.0, 1e-9);
}

TEST(Forces, SmoothCutoffIsContinuous) {
    Params p = makeParams(2, 10.0, 4.0, 0.0);
    std::mt19937_64 rng(1);
    auto ps = init(p, rng);
    ps[0].r = Vec3(2, 5, 5);
    ps[0].u = ps[1].u = Vec3::UnitX();
    auto energyAt = [&](double d) {
        ps[1].r = Vec3(2 + d, 5, 5);
        return computeForces(ps, p).dipole;
    };
    EXPECT_NEAR(energyAt(p.rc - 1e-6), 0.0, 1e-12);
    EXPECT_EQ(energyAt(p.rc + 1e-6), 0.0);
    // Inside the switching region's inner edge the interaction is unmodified.
    EXPECT_NEAR(energyAt(2.0), -2.0 * 4.0 / 8.0, 1e-12);
}

TEST(Dynamics, EnergyConservedWithoutThermostat) {
    Params p = makeParams(216, 8.0, 2.0, 0.0);
    std::mt19937_64 rng(4);
    auto ps = init(p, rng);
    Energies e = computeForces(ps, p);
    const double e0 = kineticEnergy(ps) + e.potential();
    for (int s = 0; s < 2000; ++s) e = step(ps, p, rng);
    const double e1 = kineticEnergy(ps) + e.potential();
    EXPECT_LT(std::abs(e1 - e0) / p.n, 2e-3) << e0 / p.n << " -> " << e1 / p.n;
}

TEST(Dynamics, OrientationsStayUnitAndParticlesStayInBox) {
    Params p = makeParams(216, 8.0, 4.0, 1.0);
    std::mt19937_64 rng(5);
    auto ps = init(p, rng);
    computeForces(ps, p);
    for (int s = 0; s < 500; ++s) step(ps, p, rng);
    for (const auto& q : ps) {
        EXPECT_NEAR(q.u.norm(), 1.0, 1e-9);
        EXPECT_TRUE(((q.r.array() >= p.box.lo.array()) && (q.r.array() < p.box.hi.array())).all());
    }
}

TEST(Dynamics, ThermostatGivesEquipartition) {
    // Many particles and a short cutoff (dipoles are off) so the averages are
    // tight: the statistical error here is ~1%, well inside the 5% tolerance.
    Params p = makeParams(1000, 17.0, 0.0, 1.0);
    p.rc = 1.5;
    p.kT = 1.5;
    std::mt19937_64 rng(6);
    auto ps = init(p, rng);
    computeForces(ps, p);
    for (int s = 0; s < 1000; ++s) step(ps, p, rng);
    double kt = 0, kr = 0;
    const int samples = 300;
    for (int k = 0; k < samples; ++k) {
        for (int s = 0; s < 10; ++s) step(ps, p, rng);
        for (const auto& q : ps) kt += 0.5 * q.v.squaredNorm(), kr += 0.5 * 0.1 * q.w.squaredNorm();
    }
    const double n = double(p.n) * samples;
    EXPECT_NEAR(kt / n, 1.5 * p.kT, 0.05 * 1.5 * p.kT);  // 3 translational dofs
    EXPECT_NEAR(kr / n, 1.0 * p.kT, 0.05 * p.kT);        // 2 rotational dofs
}

}  // namespace
