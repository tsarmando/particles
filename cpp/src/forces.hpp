#pragma once
#include "particle.hpp"

struct PairResult {
    Vec3 fi;      // force on i (force on j is -fi)
    Vec3 ti, tj;  // torques on i and j
    double energy;
};

// Point dipole-dipole interaction, r = r_i - r_j, dipoles mi = mu*u_i, mj = mu*u_j.
// Units with mu0/(4 pi) = 1:  U = (mi.mj - 3 (mi.rh)(mj.rh)) / r^3
PairResult dipolePair(const Vec3& r, const Vec3& mi, const Vec3& mj);

// Weeks-Chandler-Andersen (purely repulsive Lennard-Jones), epsilon = kT = 1.
PairResult wcaPair(const Vec3& r, double sigma);
