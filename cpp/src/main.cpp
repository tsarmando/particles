// Ferrofluid molecular dynamics: dipolar soft spheres in a periodic box.
//
// Usage (positional args are the same as the original program):
//   forces N dt xlo xhi ylo yhi zlo zhi cutoff steps [options]
// Options:
//   --lambda X   dipolar coupling constant (default 3)
//   --kT X       temperature in reduced units (default 1; 0 = no thermostat)
//   --gamma X    Langevin friction (default 1; 0 = plain NVE dynamics)
//   --seed N     RNG seed (default 1)
//   --out FILE   write an extended-XYZ trajectory (OVITO-readable)
//   --every N    log/output interval in steps (default 100)
//   --check      compare octree forces with an O(N^2) brute-force sum and exit
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "forces.hpp"
#include "octree.hpp"

#include "sim.hpp"

namespace {

[[noreturn]] void usage(const char* msg) {
    std::fprintf(stderr, "error: %s\nusage: forces N dt xlo xhi ylo yhi zlo zhi cutoff steps "
                         "[--lambda X] [--kT X] [--gamma X] [--seed N] [--out FILE] "
                         "[--every N] [--check]\n", msg);
    std::exit(2);
}

Params parse(int argc, char** argv) {
    if (argc < 11) usage("expected at least 10 positional arguments");
    Params p;
    p.n = std::atoi(argv[1]);
    p.dt = std::atof(argv[2]);
    double b[6];
    for (int i = 0; i < 6; ++i) b[i] = std::atof(argv[3 + i]);
    // Original bug: corners were built as (x0, y1, z0) / (x1, y0, z1), which
    // gave the tree a negative half-width along y.
    p.box.lo = Vec3(b[0], b[2], b[4]);
    p.box.hi = Vec3(b[1], b[3], b[5]);
    p.rc = std::atof(argv[9]);
    p.steps = std::atoi(argv[10]);
    for (int i = 11; i < argc; ++i) {
        auto need = [&](const char* f) {
            if (i + 1 >= argc) usage((std::string(f) + " needs a value").c_str());
            return argv[++i];
        };
        if (!std::strcmp(argv[i], "--lambda")) p.lambda = std::atof(need("--lambda"));
        else if (!std::strcmp(argv[i], "--kT")) p.kT = std::atof(need("--kT"));
        else if (!std::strcmp(argv[i], "--gamma")) p.gamma = std::atof(need("--gamma"));
        else if (!std::strcmp(argv[i], "--seed")) p.seed = std::atoi(need("--seed"));
        else if (!std::strcmp(argv[i], "--out")) p.out = need("--out");
        else if (!std::strcmp(argv[i], "--every")) p.every = std::max(1, std::atoi(need("--every")));
        else if (!std::strcmp(argv[i], "--check")) p.check = true;
        else usage((std::string("unknown option ") + argv[i]).c_str());
    }
    if (p.n <= 0 || p.dt <= 0 || p.steps < 0) usage("N and dt must be positive");
    if ((p.box.length().array() <= 0).any()) usage("each upper bound must exceed the lower bound");
    if (p.rc <= 0 || p.rc > 0.5 * p.box.length().minCoeff())
        usage("cutoff must be in (0, half the smallest box side]");
    return p;
}

void writeFrame(std::FILE* fp, const std::vector<Particle>& ps, const Params& p, int stepNo) {
    const Vec3 L = p.box.length();
    std::fprintf(fp, "%zu\nLattice=\"%g 0 0 0 %g 0 0 0 %g\" Origin=\"%g %g %g\" "
                     "Properties=species:S:1:pos:R:3:dipole:R:3 Time=%g\n",
                 ps.size(), L.x(), L.y(), L.z(), p.box.lo.x(), p.box.lo.y(), p.box.lo.z(),
                 stepNo * p.dt);
    for (const auto& q : ps)
        std::fprintf(fp, "P %.6f %.6f %.6f %.6f %.6f %.6f\n", q.r.x(), q.r.y(), q.r.z(),
                     q.u.x(), q.u.y(), q.u.z());
}

void report(int s, const std::vector<Particle>& ps, const Energies& e) {
    double ke = 0, kr = 0;
    Vec3 M = Vec3::Zero();
    for (const auto& q : ps) {
        ke += 0.5 * kMass * q.v.squaredNorm();
        kr += 0.5 * kInertia * q.w.squaredNorm();
        M += q.u;
    }
    const double n = ps.size();
    std::printf("%8d %12.5f %12.5f %12.5f %12.5f %12.5f %8.4f\n", s, ke / n, kr / n,
                e.dipole / n, e.wca / n, (ke + kr + e.dipole + e.wca) / n, M.norm() / n);
}

}  // namespace

int main(int argc, char** argv) {
    Params p = parse(argc, argv);
    std::mt19937_64 rng(p.seed);
    std::vector<Particle> ps = init(p, rng);

    if (p.check) {
        // Scramble positions so that many neighbor searches cross the box faces.
        std::uniform_real_distribution<double> U(0, 1);
        for (auto& q : ps)
            q.r = p.box.lo + Vec3(U(rng), U(rng), U(rng)).cwiseProduct(p.box.length());
        Energies a = computeForces(ps, p);
        std::vector<Particle> ref = ps;
        Energies b = bruteForces(ref, p);
        double maxf = 0, scale = 0;
        for (size_t i = 0; i < ps.size(); ++i) {
            maxf = std::max(maxf, (ps[i].f - ref[i].f).norm() + (ps[i].t - ref[i].t).norm());
            scale = std::max(scale, ref[i].f.norm() + ref[i].t.norm());
        }
        double rel = maxf / std::max(scale, 1e-300);
        std::printf("octree vs brute force: energy %.10g vs %.10g, max rel force/torque diff %.3g\n",
                    a.dipole + a.wca, b.dipole + b.wca, rel);
        return rel < 1e-9 ? 0 : 1;
    }

    std::FILE* fp = nullptr;
    if (!p.out.empty() && !(fp = std::fopen(p.out.c_str(), "w"))) {
        std::perror(p.out.c_str());
        return 1;
    }
    std::printf("#   step    KE_trans/N     KE_rot/N  U_dipole/N     U_wca/N      E_tot/N    |M|/N\n");
    Energies e = computeForces(ps, p);
    for (int s = 0; s <= p.steps; ++s) {
        if (s % p.every == 0) {
            report(s, ps, e);
            if (fp) writeFrame(fp, ps, p, s);
        }
        if (s < p.steps) e = step(ps, p, rng);
    }
    if (fp) std::fclose(fp);
    return 0;
}
