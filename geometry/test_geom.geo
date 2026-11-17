// Gmsh project created on Tue Nov 17 13:25:33 2026
SetFactory("OpenCASCADE");

// Point(<id>) = {<X>, <Y>, <Z>, <Prescribed mesh size at point>}
Point(1) = {-5, -5, 0, 1.0};
Point(2) = {-5, 5, 0, 1.0};
Point(3) = {15, -5, 0, 1.0};
Point(4) = {15, 5, 0, 1.0};

Point(5) = {0, 0, 0, 1.0};
Point(6) = {-1, 0, 0, 1.0};
Point(7) = {1, 0, 0, 1.0};

// Line(<id>) = {<id of start point>, <id of end point>}
Line(1) = {1, 2};
Line(2) = {2, 4};
Line(3) = {4, 3};
Line(4) = {3, 1};

// Circle(<id>) = {<id of start point>, <id of middle point>, <id of end point>}
Circle(5) = {6, 5, 7};
Circle(6) = {7, 5, 6};

// Curve Loop(<id>) = {<id of line>, ...}
Curve Loop(1) = {1, 2, 3, 4};
Curve Loop(2) = {5, 6};
// Plane Surface(<id>) = {<id of curve loop>, ...}
Plane Surface(1) = {1, 2};

// Physical Curve(<id>) = {<id of curve element>, ...}
Physical Curve("left", 1) = {1};
Physical Curve("top", 2) = {2};
Physical Curve("right", 3) = {3};
Physical Curve("bottom", 4) = {4};
Physical Curve("hole", 5) = {5, 6};

// Physical Surface(id) = {<id of surface element>, ...}
Physical Surface("domain", 6) = {1};

// read_mesh.py only understands MSH format 2.2
Mesh.MshFileVersion = 2.2;
