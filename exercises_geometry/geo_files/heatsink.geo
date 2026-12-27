SetFactory("OpenCASCADE");

// ---- parameters (same as the OpenSCAD design) ----
num_fins = 7;
fin_size = 0.2;     // fin width
W = 5;              // total width
H = 1.5;            // total height
base = 0.3;         // thickness of the solid base plate

cut = (W - num_fins*fin_size)/(num_fins-1);   // gap between fins

// solid block
Rectangle(1) = {-W/2, 0, 0, W, H};

// slots between the fins (taller than H so they open at the top)
cuts[] = {};
For i In {0:num_fins-2}
  x = -W/2 + i*(fin_size+cut) + fin_size;
  Rectangle(10+i) = {x, base, 0, cut, H};
  cuts[] += {10+i};
EndFor

BooleanDifference(100) = { Surface{1}; Delete; }{ Surface{cuts[]}; Delete; };

// ---- boundary groups ----
eps = 1e-6;
bottom[] = Curve In BoundingBox{-W/2-eps, -eps, -eps, W/2+eps, eps, eps}; // heated base y=0
air[] = Abs(Boundary{ Surface{100}; });   // every boundary curve ...
air[] -= bottom[];                         // ... except the bottom = surface touching air

Physical Surface("domain") = {100};
Physical Curve("bottom")   = bottom[];
Physical Curve("air")      = air[];

Mesh.MeshSizeMax = 0.05;     // fins are 0.2 wide -> about 4 elements across
Mesh.MshFileVersion = 2.2;   // the format your read_msh2 expects
