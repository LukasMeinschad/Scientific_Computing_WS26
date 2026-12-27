import gmsh
import pygmsh

def heatsink_mesh(num_fins=7, fin_size=0.2, W=5.0, H=1.5, base=0.3,
                  mesh_size=0.05, filename="heatsink.msh"):
    cut = (W - num_fins * fin_size) / (num_fins - 1)   # gap between fins

    with pygmsh.occ.Geometry() as geom:          # OpenCASCADE kernel -> boolean ops
        geom.characteristic_length_max = mesh_size

        block = geom.add_rectangle([-W / 2, 0, 0], W, H)
        slots = []
        for i in range(num_fins - 1):
            x = -W / 2 + i * (fin_size + cut) + fin_size
            slots.append(geom.add_rectangle([x, base, 0], cut, H))  # taller than H -> open at top

        sink = geom.boolean_difference(block, slots)
        geom.synchronize()

        # sort the boundary curves: those lying on y = 0 are the heated base
        bottom, air = [], []
        for dim, tag in gmsh.model.getBoundary(sink[0].dim_tags, oriented=False):
            xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(dim, tag)
            (bottom if max(abs(ymin), abs(ymax)) < 1e-8 else air).append(tag)

        gmsh.model.addPhysicalGroup(2, [t for _, t in sink[0].dim_tags], name="domain")
        gmsh.model.addPhysicalGroup(1, bottom, name="bottom")
        gmsh.model.addPhysicalGroup(1, air, name="air")

        geom.generate_mesh(dim=2)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)  # format read_msh2 expects
        gmsh.write(filename)                               # must stay inside the with-block

if __name__ == "__main__":
    heatsink_mesh()
