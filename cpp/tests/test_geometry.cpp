#include <gtest/gtest.h>

#include <algorithm>
#include <random>

#include "octree.hpp"

namespace {

// Off-center, anisotropic box: every axis behaves differently, so a bug on
// one axis (like the original z / y bugs) can't hide behind symmetry.
Box testBox() { return Box{Vec3(-4.0, -1.0, 2.0), Vec3(5.0, 7.5, 9.0)}; }

std::vector<Particle> randomParticles(const Box& b, int n, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0, 1);
    std::vector<Particle> ps(n);
    for (auto& p : ps) p.r = b.lo + Vec3(U(rng), U(rng), U(rng)).cwiseProduct(b.length());
    return ps;
}

TEST(Box, WrapMapsIntoBox) {
    const Box b = testBox();
    for (const Vec3& p : {Vec3(-4.5, 8.0, 1.0), Vec3(100.0, -100.0, 33.3), Vec3(5.0, 7.5, 9.0)}) {
        Vec3 q = b.wrap(p);
        for (int k = 0; k < 3; ++k) {
            EXPECT_GE(q[k], b.lo[k]);
            EXPECT_LT(q[k], b.hi[k]);
            // Moved by a whole number of box lengths.
            double s = (p[k] - q[k]) / b.length()[k];
            EXPECT_NEAR(s, std::round(s), 1e-9);
        }
    }
}

TEST(Box, MinImageIsShortest) {
    const Box b = testBox();
    Vec3 d = b.minImage(Vec3(4.9, 7.4, 8.9), Vec3(-3.9, -0.9, 2.1));
    EXPECT_NEAR((d - Vec3(-0.2, -0.2, -0.2)).norm(), 0.0, 1e-12);
    for (int k = 0; k < 3; ++k) EXPECT_LE(std::abs(d[k]), 0.5 * b.length()[k]);
}

TEST(Octree, QueryMatchesBruteForceOnEveryAxis) {
    const Box b = testBox();
    auto ps = randomParticles(b, 2000, 5);
    Octree t(b.center(), 0.5 * b.length());
    for (int i = 0; i < (int)ps.size(); ++i) t.insert(i, ps);
    std::mt19937_64 rng(9);
    std::uniform_real_distribution<double> U(0, 1);
    for (int trial = 0; trial < 50; ++trial) {
        Vec3 c = b.lo + Vec3(U(rng), U(rng), U(rng)).cwiseProduct(b.length());
        Vec3 h(0.3 + 2 * U(rng), 0.3 + 2 * U(rng), 0.3 + 2 * U(rng));
        std::vector<int> got;
        t.query(c - h, c + h, ps, got);
        std::vector<int> want;
        for (int i = 0; i < (int)ps.size(); ++i)
            if (((ps[i].r - c).cwiseAbs().array() <= h.array()).all()) want.push_back(i);
        std::sort(got.begin(), got.end());
        EXPECT_EQ(got, want) << "trial " << trial;
    }
}

TEST(Octree, RegressionZBoundIsLowerBound) {
    // The original rejected points with z < maxr.z, i.e. nearly everything.
    std::vector<Particle> ps(1);
    ps[0].r = Vec3(0.0, 0.0, 0.0);
    Octree t(Vec3::Zero(), Vec3::Constant(1.0));
    t.insert(0, ps);
    std::vector<int> out;
    t.query(Vec3::Constant(-0.5), Vec3::Constant(0.5), ps, out);
    EXPECT_EQ(out, std::vector<int>{0});
}

TEST(Octree, CoincidentPointsDoNotRecurseForever) {
    std::vector<Particle> ps(100);  // all at the origin
    Octree t(Vec3::Zero(), Vec3::Constant(1.0));
    for (int i = 0; i < 100; ++i) t.insert(i, ps);
    std::vector<int> out;
    t.query(Vec3::Constant(-0.1), Vec3::Constant(0.1), ps, out);
    EXPECT_EQ(out.size(), 100u);
}

TEST(Octree, PeriodicNeighborsMatchBruteForce) {
    const Box b = testBox();
    auto ps = randomParticles(b, 1500, 7);
    Octree t(b.center(), 0.5 * b.length());
    for (int i = 0; i < (int)ps.size(); ++i) t.insert(i, ps);
    const double rc = 3.4;  // <= half the smallest side (7.0)
    for (int i = 0; i < (int)ps.size(); i += 7) {
        std::vector<int> got;
        periodicNeighbors(t, b, i, rc, ps, got);
        std::sort(got.begin(), got.end());
        EXPECT_TRUE(std::adjacent_find(got.begin(), got.end()) == got.end()) << "duplicates for " << i;
        std::vector<int> want;
        for (int j = 0; j < (int)ps.size(); ++j)
            if (j != i && b.minImage(ps[i].r, ps[j].r).norm() < rc) want.push_back(j);
        EXPECT_EQ(got, want) << "particle " << i;
    }
}

}  // namespace
