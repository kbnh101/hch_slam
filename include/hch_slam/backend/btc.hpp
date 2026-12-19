// Ground-projected BTC (Binary Triangle Combined) descriptor: the road-scene variant of Yuan et al.,
// "BTC: A Binary and Triangle Combined Descriptor for 3-D Place Recognition" (T-RO 2024).
//
//  1. PCA patches on a coarse grid; flat, upward patches near the vehicle define the ground plane
//  2. every point above the ground sets bit floor(height / resolution) of its 2-D grid cell
//  3. cells with many occupied layers (poles, trunks, facades) are vertices, thinned by distance
//  4. vertex triples with distinct side lengths form triangles (rotation / translation invariant)
//  5. matching: side lengths + vertex bit similarity, a rigid transform from one triangle pair,
//     verification by point-to-plane registration of the PCA patches (RegisterPatches)
// The PCA patches double as plane observations for the backend plane BA.
#pragma once

#include <cstdint>
#include <vector>

#include "hch_slam/common/params.hpp"
#include "hch_slam/common/types.hpp"

namespace hch
{
struct BtcPlane
{
    Vec3 p = Vec3::Zero();      // patch centre
    Vec3 n = Vec3::UnitZ();     // unit normal, n.z >= 0
};

struct BtcVertex
{
    Vec3 p = Vec3::Zero();
    uint64_t bits = 0;  // occupied height layers
};

struct BtcTriangle
{
    BtcVertex v[3];             // v[k] is the vertex opposite side k
    Vec3 sides = Vec3::Zero();  // ascending
};

struct BtcDescriptor
{
    std::vector<BtcPlane> patches;
    std::vector<BtcTriangle> triangles;  // sorted by the longest side
};

/// Descriptor of one cloud in the body frame (z roughly up).
BtcDescriptor DescribeBtc(const std::vector<Vec3f>& cloud, const BtcParams& p);

/// Height-bit similarity 2|a & b| / (|a| + |b|).
double BitSimilarity(uint64_t a, uint64_t b);

struct TrianglePair
{
    const BtcTriangle* query;
    const BtcTriangle* ref;
};

/// Triangle pairs whose sides agree within `side_tol` and whose three vertices have bit similarity
/// above `min_similarity`.
std::vector<TrianglePair> MatchTriangles(const BtcDescriptor& query, const BtcDescriptor& ref, double side_tol,
                                         double min_similarity);

/// Rigid transform that maps triangle `a` onto triangle `b` (vertex order is canonical).
Pose AlignTriangles(const BtcTriangle& a, const BtcTriangle& b);

/// Least-squares rigid transform dst ~= T src (Kabsch / Umeyama without scale). False if degenerate.
bool FitRigid(const std::vector<Vec3>& src, const std::vector<Vec3>& dst, Pose& T);

/// Refines T (maps src into dst) by robust point-to-plane registration of the patches.
/// Returns the fraction of src patches registered, or 0 if rejected (too few patches,
/// unobservable translation, divergent step or residual too large).
double RegisterPatches(const BtcDescriptor& src, const BtcDescriptor& dst, Pose& T);

/// Right perturbation: R Exp(d.head<3>()), p + d.tail<3>().
inline Pose PlusDelta(const Pose& T, const Vec6& d)
{
    return Pose(T.q * ExpQuat(d.head<3>()), T.p + d.tail<3>());
}

}  // namespace hch
