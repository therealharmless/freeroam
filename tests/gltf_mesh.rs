//! Checks that glTF primitives convert into the engine vertex format.

use freeroam::assets::gltf::parse_gltf_bytes;
use freeroam::graphics::pipeline::Vertex;

#[test]
fn engine_vertex_layout_is_56_bytes() {
    assert_eq!(std::mem::size_of::<Vertex>(), 56);
}

#[test]
fn test_monument_gltf_loads_into_engine_vertices() {
    let bytes = std::fs::read("assets/models/test_monument.gltf").expect("test model exists");
    let model = parse_gltf_bytes(&bytes).expect("glTF parses");
    assert_eq!(model.meshes.len(), 1);
    assert_eq!(model.materials.len(), 1);
    assert_eq!(model.nodes.len(), 1);
    assert_eq!(model.nodes[0].mesh_index, Some(0));

    let mesh = &model.meshes[0];
    assert_eq!(mesh.vertices.len(), 16);
    assert_eq!(mesh.indices.len(), 18);
    assert_eq!(mesh.material_index, Some(0));
    assert_eq!(mesh.bounds.0, glam::Vec3::new(-1.0, 0.0, -1.0));
    assert_eq!(mesh.bounds.1, glam::Vec3::new(1.0, 4.0, 1.0));

    // Side faces keep their sloped normals; the base points down
    let mut side_normals = 0;
    let mut base_normals = 0;
    for vertex in &mesh.vertices {
        let n = glam::Vec3::from(vertex.normal);
        assert!((n.length() - 1.0).abs() < 1e-3, "normal {:?} is not unit length", vertex.normal);
        if vertex.normal[1] < -0.9 {
            base_normals += 1;
        } else if vertex.normal[1] < 0.9 {
            side_normals += 1;
        }
    }
    assert_eq!(side_normals, 12, "4 side faces use sloped normals");
    assert_eq!(base_normals, 4, "base face points down");

    // All indices point at valid vertices
    assert!(mesh.indices.iter().all(|&i| (i as usize) < mesh.vertices.len()));
}
