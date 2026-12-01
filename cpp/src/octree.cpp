#include "octree.hpp"

Octree::Octree(const Vec3& center, const Vec3& half, int depth)
    : center_(center), half_(half), depth_(depth) {}

int Octree::octant(const Vec3& p) const {
    int oct = 0;
    if (p.x() >= center_.x()) oct |= 4;
    if (p.y() >= center_.y()) oct |= 2;
    if (p.z() >= center_.z()) oct |= 1;
    return oct;
}

void Octree::split(const std::vector<Particle>& ps) {
    for (int i = 0; i < 8; ++i) {
        Vec3 c = center_;
        c.x() += half_.x() * (i & 4 ? 0.5 : -0.5);
        c.y() += half_.y() * (i & 2 ? 0.5 : -0.5);
        c.z() += half_.z() * (i & 1 ? 0.5 : -0.5);
        child_[i] = std::make_unique<Octree>(c, 0.5 * half_, depth_ + 1);
    }
    for (int idx : items_) child_[octant(ps[idx].r)]->insert(idx, ps);
    items_.clear();
}

void Octree::insert(int idx, const std::vector<Particle>& ps) {
    if (child_[0]) {
        child_[octant(ps[idx].r)]->insert(idx, ps);
        return;
    }
    items_.push_back(idx);
    // Bucket leaves + depth cap: coincident points can't recurse forever.
    if ((int)items_.size() > kBucket && depth_ < kMaxDepth) split(ps);
}

void Octree::query(const Vec3& minr, const Vec3& maxr, const std::vector<Particle>& ps,
                   std::vector<int>& out) const {
    Vec3 bmin = center_ - half_, bmax = center_ + half_;
    if ((bmax.array() < minr.array()).any() || (bmin.array() > maxr.array()).any()) return;
    if (child_[0]) {
        for (const auto& c : child_) c->query(minr, maxr, ps, out);
        return;
    }
    for (int idx : items_) {
        const Vec3& p = ps[idx].r;
        // Original bug: z was tested against maxr instead of minr, which
        // rejected nearly every neighbor along z.
        if ((p.array() >= minr.array()).all() && (p.array() <= maxr.array()).all())
            out.push_back(idx);
    }
}

void periodicNeighbors(const Octree& tree, const Box& box, int i, double rc,
                       const std::vector<Particle>& ps, std::vector<int>& out) {
    const Vec3 L = box.length();
    const Vec3& ri = ps[i].r;
    // The search cube [ri - rc, ri + rc] may stick out of the box; query each
    // periodic image of the cube that overlaps it.
    int lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
        lo[k] = (ri[k] - rc < box.lo[k]) ? -1 : 0;
        hi[k] = (ri[k] + rc >= box.hi[k]) ? 1 : 0;
    }
    std::vector<int> cand;
    for (int sx = lo[0]; sx <= hi[0]; ++sx)
        for (int sy = lo[1]; sy <= hi[1]; ++sy)
            for (int sz = lo[2]; sz <= hi[2]; ++sz) {
                Vec3 shift(sx * L.x(), sy * L.y(), sz * L.z());
                Vec3 rc3 = Vec3::Constant(rc);
                tree.query(ri - rc3 - shift, ri + rc3 - shift, ps, cand);
            }
    const double rc2 = rc * rc;
    for (int j : cand)
        if (j != i && box.minImage(ri, ps[j].r).squaredNorm() < rc2) out.push_back(j);
}
