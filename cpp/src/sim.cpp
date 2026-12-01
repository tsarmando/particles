#include "sim.hpp"

#include <cmath>
#include <cstdio>

#include "forces.hpp"
#include "octree.hpp"

static Vec3 randomUnit(std::mt19937_64& rng) {
    std::normal_distribution<double> g;
    Vec3 v(g(rng), g(rng), g(rng));
    return v.normalized();
}

// Particles start on a simple cubic lattice (random placement overlaps and
// blows up the repulsion), with random orientations and thermal velocities.
std::vector<Particle> init(const Params& p, std::mt19937_64& rng) {
    std::vector<Particle> ps(p.n);
    const Vec3 L = p.box.length();
    const int m = (int)std::ceil(std::cbrt((double)p.n));
    const Vec3 a = L / m;
    if (a.minCoeff() < 0.9) std::fprintf(stderr, "warning: box is crowded (spacing %.2f sigma)\n", a.minCoeff());
    std::normal_distribution<double> g;
    const double sv = std::sqrt(p.kT / kMass), sw = std::sqrt(p.kT / kInertia);
    for (int i = 0; i < p.n; ++i) {
        Vec3 cell(i % m, (i / m) % m, i / (m * m));
        ps[i].r = p.box.lo + (cell.array() + 0.5).matrix().cwiseProduct(a);
        ps[i].u = randomUnit(rng);
        ps[i].v = sv * Vec3(g(rng), g(rng), g(rng));
        Vec3 w = sw * Vec3(g(rng), g(rng), g(rng));
        ps[i].w = w - w.dot(ps[i].u) * ps[i].u;
    }
    Vec3 vcm = Vec3::Zero();
    for (auto& q : ps) vcm += q.v;
    vcm /= p.n;
    for (auto& q : ps) q.v -= vcm;
    return ps;
}

// Smoothly switch the dipole interaction off over [rc - kSwitch, rc] so that
// a hard cutoff doesn't inject energy whenever a pair crosses it.
static constexpr double kSwitch = 1.0;

static void accumulate(std::vector<Particle>& ps, int i, int j, const Vec3& r, double mu, double rc,
                Energies& e) {
    PairResult d = dipolePair(r, mu * ps[i].u, mu * ps[j].u);
    const double dist = r.norm(), rs = std::max(0.0, rc - kSwitch);
    if (dist > rs) {
        const double x = (dist - rs) / (rc - rs);
        const double S = 1 - x * x * x * (10 - 15 * x + 6 * x * x);
        const double dS = -30 * x * x * (1 - x) * (1 - x) / (rc - rs);
        d.fi = S * d.fi - d.energy * dS / dist * r;
        d.ti *= S, d.tj *= S, d.energy *= S;
    }
    PairResult w = wcaPair(r, 0.5 * (ps[i].diam + ps[j].diam));
    ps[i].f += d.fi + w.fi;
    ps[j].f -= d.fi + w.fi;
    ps[i].t += d.ti;
    ps[j].t += d.tj;
    e.dipole += d.energy;
    e.wca += w.energy;
}

Energies computeForces(std::vector<Particle>& ps, const Params& p) {
    for (auto& q : ps) q.f.setZero(), q.t.setZero();
    Octree tree(p.box.center(), 0.5 * p.box.length());
    for (int i = 0; i < (int)ps.size(); ++i) tree.insert(i, ps);
    const double mu = std::sqrt(p.lambda);
    Energies e;
    std::vector<int> nb;
    for (int i = 0; i < (int)ps.size(); ++i) {
        nb.clear();
        periodicNeighbors(tree, p.box, i, p.rc, ps, nb);
        for (int j : nb)
            if (j > i) accumulate(ps, i, j, p.box.minImage(ps[i].r, ps[j].r), mu, p.rc, e);
    }
    return e;
}

Energies bruteForces(std::vector<Particle>& ps, const Params& p) {
    for (auto& q : ps) q.f.setZero(), q.t.setZero();
    const double mu = std::sqrt(p.lambda);
    Energies e;
    for (int i = 0; i < (int)ps.size(); ++i)
        for (int j = i + 1; j < (int)ps.size(); ++j) {
            Vec3 r = p.box.minImage(ps[i].r, ps[j].r);
            if (r.norm() < p.rc) accumulate(ps, i, j, r, mu, p.rc, e);
        }
    return e;
}

// Rotate u about axis w by angle |w| dt (Rodrigues), keeping |u| = 1.
static Vec3 rotate(const Vec3& u, const Vec3& w, double dt) {
    double th = w.norm() * dt;
    if (th < 1e-14) return u;
    return Eigen::AngleAxisd(th, w.normalized()) * u;
}

// BAOAB Langevin splitting for translation and rotation.
Energies step(std::vector<Particle>& ps, const Params& p, std::mt19937_64& rng) {
    const double h = p.dt;
    const bool thermo = p.gamma > 0 && p.kT > 0;
    const double c = std::exp(-p.gamma * h);
    const double sv = std::sqrt((1 - c * c) * p.kT / kMass);
    const double sw = std::sqrt((1 - c * c) * p.kT / kInertia);
    std::normal_distribution<double> g;
    for (auto& q : ps) {
        q.v += 0.5 * h / kMass * q.f;                       // B
        q.w += 0.5 * h / kInertia * q.t;
        q.w -= q.w.dot(q.u) * q.u;
        q.r += 0.5 * h * q.v;                               // A
        q.u = rotate(q.u, q.w, 0.5 * h);
        if (thermo) {                                       // O
            q.v = c * q.v + sv * Vec3(g(rng), g(rng), g(rng));
            q.w = c * q.w + sw * Vec3(g(rng), g(rng), g(rng));
        }
        q.w -= q.w.dot(q.u) * q.u;
        q.r += 0.5 * h * q.v;                               // A
        q.u = rotate(q.u, q.w, 0.5 * h).normalized();
        q.r = p.box.wrap(q.r);
    }
    Energies e = computeForces(ps, p);
    for (auto& q : ps) {                                    // B
        q.v += 0.5 * h / kMass * q.f;
        q.w += 0.5 * h / kInertia * q.t;
        q.w -= q.w.dot(q.u) * q.u;
    }
    return e;
}

double kineticEnergy(const std::vector<Particle>& ps) {
    double k = 0;
    for (const auto& q : ps) k += 0.5 * kMass * q.v.squaredNorm() + 0.5 * kInertia * q.w.squaredNorm();
    return k;
}
