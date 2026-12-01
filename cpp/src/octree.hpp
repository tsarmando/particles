#pragma once
#include <memory>
#include <vector>
#include "particle.hpp"

// Bucket octree over particle indices, used for cutoff neighbor queries.
class Octree {
public:
    Octree(const Vec3& center, const Vec3& half, int depth = 0);
    void insert(int idx, const std::vector<Particle>& ps);
    // Append indices of particles whose position lies in [minr, maxr] (inclusive).
    void query(const Vec3& minr, const Vec3& maxr, const std::vector<Particle>& ps,
               std::vector<int>& out) const;

private:
    static constexpr int kBucket = 8;
    static constexpr int kMaxDepth = 20;
    int octant(const Vec3& p) const;
    void split(const std::vector<Particle>& ps);

    Vec3 center_, half_;
    int depth_;
    std::vector<int> items_;
    std::unique_ptr<Octree> child_[8];
};

// All particles j != i with |minImage(r_i, r_j)| < rc in a periodic box.
// Requires rc <= L/2 along each axis so that each neighbor is found once.
void periodicNeighbors(const Octree& tree, const Box& box, int i, double rc,
                       const std::vector<Particle>& ps, std::vector<int>& out);
