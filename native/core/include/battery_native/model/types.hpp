#pragma once

// Layer 1 (Contract & Domain Specs): Primitive value types, enums, and small
// device-copyable constitutive lookup tables shared across all physical domains.

namespace battery {

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

enum class ShapeKind { Cylinder, Prismatic, Pouch };
enum class TransitionKind { Constant, Smooth, FirstOrder, SecondOrder, StateGeometry, DirectedGeometry };
enum class EdgePhase { Low, High, Destroyed };
enum class CellMode { Healthy, Runaway, Spent, PartiallySpent, Quenched };
enum class RunawayProfile { ConstantPower, BurstTail, Kinetic };

const char* name(ShapeKind value);
const char* name(TransitionKind value);
const char* name(EdgePhase value);
const char* name(CellMode value);

// Small, device-copyable constitutive table. Linear interpolation, constant
// endpoint extension. An empty table preserves the scalar constitutive law.
struct ScalarTable {
    int count = 0;
    double temperature_k[8]{};
    double value[8]{};
};

} // namespace battery
