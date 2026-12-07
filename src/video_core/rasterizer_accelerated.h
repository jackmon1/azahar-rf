// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include "common/vector_math.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/shader/generator/pica_fs_config.h"
#include "video_core/shader/generator/shader_uniforms.h"

namespace Memory {
class MemorySystem;
}

namespace Pica {
class PicaCore;
}

namespace VideoCore {

class RasterizerAccelerated : public RasterizerInterface {
public:
    explicit RasterizerAccelerated(Memory::MemorySystem& memory, Pica::PicaCore& pica);
    virtual ~RasterizerAccelerated() = default;

    void AddTriangle(const Pica::OutputVertex& v0, const Pica::OutputVertex& v1,
                     const Pica::OutputVertex& v2) override;

    /// The console's shape of the top screen over the shape it is shown at, see
    /// Pica::PicaCore::WideScales
    void SetWideFactor(f32 factor);
    /// What the bottom screen's picture is squeezed by across and up and down, see
    /// Pica::PicaCore::SetBottomShape
    void SetBottomShape(f32 across, f32 upright, f32 anchor);

#ifdef ENABLE_FREECAM
    void SetFreeCam(const std::array<f32, 16>& matrix, bool skip_2d) override;
#endif

protected:
    /// Sync vertex and framgent uniforms from PICA registers
    void SyncDrawUniforms();

protected:
    /// Structure that the hardware rendered vertices are composed of
    struct HardwareVertex {
        HardwareVertex() = default;
        HardwareVertex(const Pica::OutputVertex& v, bool flip_quaternion);

        Common::Vec4f position;
        Common::Vec4f color;
        Common::Vec2f tex_coord0;
        Common::Vec2f tex_coord1;
        Common::Vec2f tex_coord2;
        float tex_coord0_w;
        Common::Vec4f normquat;
        Common::Vec3f view;
    };

    struct VertexArrayInfo {
        u32 vs_input_index_min;
        u32 vs_input_index_max;
        u32 vs_input_size;

        bool Invalid() const {
            return vs_input_index_min == 0 && vs_input_index_max == 0 && vs_input_size == 0;
        }
    };

    /// Retrieve the range and the size of the input vertex
    VertexArrayInfo AnalyzeVertexArray(bool is_indexed, u32 stride_alignment = 1);

    /// What AnalyzeVertexArray gives for a draw whose lowest and highest vertex are known
    VertexArrayInfo MakeVertexArrayInfo(u32 vertex_min, u32 vertex_max, u32 stride_alignment) const;

    /**
     * A hash of all the registers that shape a draw, as they are now: two draws with the same
     * hash are set up the same way (they can still differ in what data only passes through
     * registers for: uniform values, shader code, tables, the values of the lights).
     *
     * The decoder notes every register it writes; this folds the ones written since it was
     * last asked into the hash, which makes it cost what was written, not the 768 registers.
     */
    [[nodiscard]] u64 ShapingHash();

private:
    void FoldWrittenRegisters();

    u64 shaping_hash{};
    /// The value of each register that is in shaping_hash
    std::array<u32, 0x300> hashed_registers{};

protected:
protected:
    Memory::MemorySystem& memory;
    Pica::PicaCore& pica;
    Pica::RegsInternal& regs;
    std::vector<HardwareVertex> vertex_batch;
    Pica::Shader::UserConfig user_config{};
    Pica::Shader::Generator::VSUniformData vs_data{};
    Pica::Shader::Generator::FSUniformData fs_data{};
    bool vs_data_dirty = true;
    bool fs_data_dirty = true;
};

} // namespace VideoCore
