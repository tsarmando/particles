#pragma once
// Simulation state and dynamics, split out of main.cpp so they can be tested.
#include <random>
#include <string>
#include <vector>

#include "particle.hpp"

constexpr double kMass = 1.0;
constexpr double kInertia = 0.1;  // solid sphere, m = 1, diameter 1

struct Params {
    int n = 0, steps = 0, every = 100;
    double dt = 0, rc = 0, lambda = 3.0, kT = 1.0, gamma = 1.0;
    unsigned seed = 1;
    Box box;
    std::string out;
    bool check = false;
};

struct Energies {
    double dipole = 0, wca = 0;
    double potential() const { return dipole + wca; }
};

std::vector<Particle> init(const Params& p, std::mt19937_64& rng);
// Forces/torques via the octree neighbor search.
Energies computeForces(std::vector<Particle>& ps, const Params& p);
// Same interactions via an O(N^2) loop over all pairs (reference).
Energies bruteForces(std::vector<Particle>& ps, const Params& p);
// One BAOAB Langevin step; returns the potential energies after it.
Energies step(std::vector<Particle>& ps, const Params& p, std::mt19937_64& rng);
// Translational and rotational kinetic energy.
double kineticEnergy(const std::vector<Particle>& ps);
