//! Checks for glTF materials, texture mipmaps and the material/instance GPU layouts.

use freeroam::assets::gltf::parse_gltf_bytes;
use freeroam::assets::manager::{AlphaMode, MaterialData};
use freeroam::assets::texture::generate_mipmaps;
use freeroam::graphics::pipeline::InstanceData;
use freeroam::graphics::renderer::MaterialUniform;

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

#[test]
fn material_uniform_matches_shader_layout() {
    assert_eq!(std::mem::size_of::<MaterialUniform>(), 64);
    assert_eq!(std::mem::size_of::<InstanceData>(), 64);

    let data = MaterialData {
        name: "Test".to_string(),
        albedo_factor: [0.2, 0.4, 0.6, 0.8],
        metallic_factor: 0.7,
        roughness_factor: 0.3,
        normal_scale: 0.5,
        occlusion_strength: 0.9,
        emissive_factor: [0.1, 0.2, 0.3],
        alpha_mode: AlphaMode::Mask,
        alpha_cutoff: 0.35,
        double_sided: true,
        albedo_texture: None,
        normal_texture: None,
        metallic_roughness_texture: None,
        occlusion_texture: None,
        emissive_texture: None,
    };

    let uniform = MaterialUniform::from_material(&data);
    assert_eq!(uniform.base_color_factor, [0.2, 0.4, 0.6, 0.8]);
    assert_eq!(uniform.emissive_factor, [0.1, 0.2, 0.3, 0.0]);
    assert_eq!(uniform.metallic_factor, 0.7);
    assert_eq!(uniform.roughness_factor, 0.3);
    assert_eq!(uniform.normal_scale, 0.5);
    assert_eq!(uniform.occlusion_strength, 0.9);
    assert_eq!(uniform.alpha_mode, 1);
    assert_eq!(uniform.alpha_cutoff, 0.35);
    assert_eq!(uniform.double_sided, 1);
}

#[test]
fn mipmaps_downsample_linear_data() {
    let rgba = [
        255, 0, 0, 255, 0, 255, 0, 255,
        0, 0, 255, 255, 255, 255, 255, 255,
    ];
    let mips = generate_mipmaps(&rgba, 2, 2, false);
    assert_eq!(mips.len(), 1);
    assert_eq!((mips[0].0, mips[0].1), (1, 1));
    assert_eq!(mips[0].2, vec![128, 128, 128, 255]);
}

#[test]
fn mipmaps_average_srgb_in_linear_light() {
    let rgba = [
        0, 0, 0, 255, 255, 255, 255, 255,
        0, 0, 0, 255, 255, 255, 255, 255,
    ];
    let srgb = generate_mipmaps(&rgba, 2, 2, true);
    let linear = generate_mipmaps(&rgba, 2, 2, false);
    // Half black and half white: 0.5 linear encodes to 188 in sRGB, while a byte average gives 128.
    assert_eq!(srgb[0].2[0], 188);
    assert_eq!(linear[0].2[0], 128);
}

#[test]
fn mipmaps_build_full_chain_for_non_square() {
    let rgba = vec![255u8; 8 * 4 * 4];
    let mips = generate_mipmaps(&rgba, 8, 4, false);
    let sizes: Vec<(u32, u32)> = mips.iter().map(|m| (m.0, m.1)).collect();
    assert_eq!(sizes, vec![(4, 2), (2, 1), (1, 1)]);
}

#[test]
fn monument_material_factors_are_loaded() {
    let bytes = std::fs::read("assets/models/test_monument.gltf").expect("test model exists");
    let model = parse_gltf_bytes(&bytes).expect("glTF parses");
    let material = &model.materials[0];
    assert_eq!(material.name, "Monument Stone");
    assert!(approx(material.albedo_factor[0], 0.85));
    assert!(approx(material.albedo_factor[1], 0.78));
    assert!(approx(material.albedo_factor[2], 0.62));
    assert!(approx(material.albedo_factor[3], 1.0));
    assert!(approx(material.metallic_factor, 0.0));
    assert!(approx(material.roughness_factor, 0.8));
    assert_eq!(material.alpha_mode, AlphaMode::Opaque);
}

#[test]
fn material_panel_gltf_has_two_materials_and_primitives() {
    let bytes = std::fs::read("assets/models/test_material_panel.gltf").expect("test model exists");
    let model = parse_gltf_bytes(&bytes).expect("glTF parses");
    assert_eq!(model.meshes.len(), 2);
    assert_eq!(model.materials.len(), 2);
    assert_eq!(model.meshes[0].material_index, Some(0));
    assert_eq!(model.meshes[1].material_index, Some(1));
    assert_eq!(model.meshes[0].vertices.len(), 24);
    assert_eq!(model.meshes[0].indices.len(), 36);
    assert_eq!(model.meshes[1].vertices.len(), 4);
    assert_eq!(model.meshes[1].indices.len(), 6);

    let stone = &model.materials[0];
    assert_eq!(stone.name, "Showcase Stone");
    assert!(approx(stone.albedo_factor[0], 1.0));
    assert!(approx(stone.albedo_factor[1], 0.95));
    assert!(approx(stone.albedo_factor[2], 0.9));
    assert!(approx(stone.albedo_factor[3], 1.0));
    assert!(approx(stone.metallic_factor, 1.0));
    assert!(approx(stone.roughness_factor, 1.0));
    assert!(approx(stone.normal_scale, 1.0));
    assert!(approx(stone.occlusion_strength, 1.0));
    assert!(approx(stone.emissive_factor[0], 1.0));
    assert!(approx(stone.emissive_factor[1], 0.9));
    assert!(approx(stone.emissive_factor[2], 0.7));
    assert_eq!(stone.alpha_mode, AlphaMode::Opaque);
    // parse_gltf_bytes has no asset manager, so texture handles stay empty
    assert!(stone.albedo_texture.is_none());
    assert!(stone.normal_texture.is_none());
    assert!(stone.metallic_roughness_texture.is_none());
    assert!(stone.occlusion_texture.is_none());
    assert!(stone.emissive_texture.is_none());

    let glass = &model.materials[1];
    assert_eq!(glass.name, "Showcase Glass");
    assert_eq!(glass.alpha_mode, AlphaMode::Blend);
    assert!(approx(glass.albedo_factor[0], 0.35));
    assert!(approx(glass.albedo_factor[1], 0.7));
    assert!(approx(glass.albedo_factor[2], 1.0));
    assert!(approx(glass.albedo_factor[3], 0.4));
    assert!(approx(glass.metallic_factor, 0.0));
    assert!(approx(glass.roughness_factor, 0.15));

    // The asset supplies tangents: front face tangent is +X with handedness w = -1
    let v = &model.meshes[0].vertices[0];
    assert_eq!(v.tangent, [1.0, 0.0, 0.0, -1.0]);
}
