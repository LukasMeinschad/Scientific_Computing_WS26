// Gmsh project created on Tue Nov 17 13:32:29 2026
SetFactory("OpenCASCADE");
//+
Disk(1) = {0, 0, 0, 1, 1};
//+
Rectangle(2) = {-5, -5, 0, 15, 15, 0};
//+
Physical Curve("top", 6) = {4};
//+
Physical Curve("bottome", 7) = {2};
//+
Physical Surface("inner", 8) = {2};
//+
Physical Surface("surface", 9) = {2};
