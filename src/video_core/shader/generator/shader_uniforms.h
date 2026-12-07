// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include "common/vector_math.h"
#include "video_core/pica/regs_lighting.h"

namespace Pica {
struct ShaderSetup;
} // namespace Pica

namespace Pica::Shader::Generator {

struct LightSrc {
    alignas(16) Common::Vec3f specular_0;
    alignas(16) Common::Vec3f specular_1;
    alignas(16) Common::Vec3f diffuse;
    alignas(16) Common::Vec3f ambient;
    /// Where the light is. For a directional light: the direction to it, of length one, with
    /// the length it had in position_length (the same for every fragment, so it is worked
    /// out when the light is set, not by the shader).
    alignas(16) Common::Vec3f position;
    f32 position_length;
    alignas(16) Common::Vec3f spot_direction; // negated
    f32 dist_atten_bias;
    f32 dist_atten_scale;
};

/**
 * Uniform structure for the Uniform Buffer Object, all vectors must be 16-byte aligned
 * NOTE: Always keep a vec4 at the end. The GL spec is not clear wether the alignment at
 *       the end of a uniform block is included in UNIFORM_BLOCK_DATA_SIZE or not.
 *       Not following that rule will cause problems on some AMD drivers.
 */
struct FSUniformData {
    int framebuffer_scale;
    int alphatest_ref;
    float depth_scale;
    float depth_offset;
    float shadow_bias_constant;
    float shadow_bias_linear;
    int scissor_x1;
    int scissor_y1;
    int scissor_x2;
    int scissor_y2;
    int fog_lut_offset;
    int proctex_noise_lut_offset;
    int proctex_color_map_offset;
    int proctex_alpha_map_offset;
    int proctex_lut_offset;
    int proctex_diff_lut_offset;
    float proctex_bias;
    int shadow_texture_bias;
    alignas(16) Common::Vec4i lighting_lut_offset[LightingRegs::NumLightingSampler / 4];
    alignas(16) Common::Vec3f fog_color;
    alignas(8) Common::Vec2f proctex_noise_f;
    alignas(8) Common::Vec2f proctex_noise_a;
    alignas(8) Common::Vec2f proctex_noise_p;
    alignas(16) Common::Vec3f lighting_global_ambient;
    LightSrc light_src[8];
    alignas(16) Common::Vec4f const_color[6]; // A vec4 color for each of the six tev stages
    alignas(16) Common::Vec4f tev_combiner_buffer_color;
    alignas(16) Common::Vec3f tex_lod_bias;
    alignas(16) Common::Vec4f tex_border_color[3];
    alignas(16) Common::Vec4f blend_color;
    /// Width and height of the host texture of each unit in x and y, for the level of detail
    /// and for looking up a shadow map, and one divided by them in z and w.
    /// Vulkan with generated SPIR-V only; the GLSL shaders ask the texture and do not declare it.
    alignas(16) Common::Vec4f tex_size[3];
};

static_assert(sizeof(FSUniformData) == 0x560,
              "The size of the UniformData does not match the structure in the shader");
static_assert(sizeof(FSUniformData) < 16384,
              "UniformData structure must be less than 16kb as per the OpenGL spec");

struct VSUniformData {
    u32 enable_clip1;
    u32 flip_viewport;
    /// The PICA's depth mapping, for the geometry shader of a draw with W-buffering (see
    /// ExtraFixedGSConfig). In what was padding before clip_coef: a shader that does not
    /// declare them finds everything else where it was.
    float depth_scale;
    float depth_offset;
    alignas(16) Common::Vec4f clip_coef;
#ifdef ENABLE_FREECAM
    alignas(16) std::array<Common::Vec4f, 4> freecam_matrix{
        Common::Vec4f{1.f, 0.f, 0.f, 0.f},
        Common::Vec4f{0.f, 1.f, 0.f, 0.f},
        Common::Vec4f{0.f, 0.f, 1.f, 0.f},
        Common::Vec4f{0.f, 0.f, 0.f, 1.f},
    };
    u32 freecam_skip_2d{1};
#endif
    /// For a top screen shown at another shape than the console's 5:3: what a vertex's clip
    /// coordinates are multiplied by, x and y for one with perspective, z (applied to y) and w
    /// (applied to x, for a bottom screen filling a display of another shape) for one without.
    /// All ones where nothing is to change. See Pica::PicaCore::DecideWideScales.
    /// Last, as only shaders made for that have it.
    alignas(16) Common::Vec4f wide{1.f, 1.f, 1.f, 1.f};
    /// Added to a flat vertex's clip x and y after: a bottom screen's flat drawing kept at its
    /// top or bottom (Pica::PicaCore::WideScales::offset_x, offset_y)
    alignas(16) Common::Vec4f wide_offset{0.f, 0.f, 0.f, 0.f};
};
#ifdef ENABLE_FREECAM
static_assert(sizeof(VSUniformData) == 144,
              "The size of the VSUniformData does not match the structure in the shader");
#else
static_assert(sizeof(VSUniformData) == 64,
              "The size of the VSUniformData does not match the structure in the shader");
#endif
static_assert(sizeof(VSUniformData) < 16384,
              "VSUniformData structure must be less than 16kb as per the OpenGL spec");

/**
 * Uniform struct for the Uniform Buffer Object that contains PICA vertex/geometry shader uniforms.
 * NOTE: the same rule from UniformData also applies here.
 */
struct VSPicaUniformData {
    void SetFromRegs(const ShaderSetup& setup);

    u32 b;
    alignas(16) std::array<Common::Vec4u, 4> i;
    /// The 96 float uniforms, and after them (1, 1, 1, 1): what a read relative to an address
    /// register gives where it comes to no uniform. A shader then takes the lower of the index
    /// and 96, where it would compare and pick each component.
    alignas(16) std::array<Common::Vec4f, 97> f;
};
static_assert(sizeof(VSPicaUniformData) == 1632,
              "The size of the VSPicaUniformData does not match the structure in the shader");
static_assert(sizeof(VSPicaUniformData) < 16384,
              "VSPicaUniformData structure must be less than 16kb as per the OpenGL spec");

} // namespace Pica::Shader::Generator
