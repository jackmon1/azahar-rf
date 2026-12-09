// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <nihstro/shader_bytecode.h>
#include "common/arch.h"
#include "common/archives.h"
#include "common/diagnostics.h"
#include "common/file_util.h"
#include "common/hash.h"
#include "common/hitch_tracker.h"
#include "common/math_util.h"
#include "common/microprofile.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/trace_markers.h"
#include "core/core.h"
#include "core/memory.h"
#include "video_core/debug_utils/debug_utils.h"
#include "video_core/frame_state_dump.h"
#include "video_core/pica/output_vertex.h"
#include "video_core/pica/pica_core.h"
#include "video_core/pica/used_of_light.h"
#include "video_core/pica/vertex_loader.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/shader/debug_data.h"
#include "video_core/shader/shader.h"
#include "video_core/shader/shader_interpreter.h"
#include "video_core/work_rules.h"

namespace Pica {

namespace {

/// For the hitch summary: how much of a list that a command list calls into is what was at
/// that address the last time it was called. Emulation thread only.
void MeasureCalledList(const u8* data, u32 size, PAddr address) {
    static std::unordered_map<PAddr, std::vector<u32>> last_lists;
    if (!data || size < 4) {
        return;
    }
    // A game that calls into ever new places is not to fill the memory with them
    if (last_lists.size() > 4096) {
        last_lists.clear();
    }
    std::vector<u32> list(size / 4);
    std::memcpy(list.data(), data, list.size() * 4);
    std::vector<u32>& previous = last_lists[address];
    const std::size_t common = std::min(list.size(), previous.size());
    u32 same = 0;
    for (std::size_t i = 0; i < common; i++) {
        same += list[i] == previous[i];
    }
    Common::Hitches::NoteCalledListWords(static_cast<u32>(list.size()), same,
                                         list.size() == previous.size() && same == list.size());
    previous = std::move(list);
}

/// For the hitch summary: whether a draw finds the registers as they were the last time a draw
/// was issued from the same place of the same command list, and if not, where they differ.
/// Left out of the comparison are the registers that data only passes through on its way
/// elsewhere (uniform values, shader code, lookup tables, fixed attributes), the ones that say
/// where the command list is, and the two a draw is started with. Emulation thread only.
void MeasureDrawSite(PAddr list, u32 index, const std::array<u32, 0x300>& now) {
    using Common::Hitches::DrawSite;
    static std::unordered_map<u64, std::array<u32, 0x300>> last_registers;
    static const std::array<bool, 0x300> passes_through = [] {
        std::array<bool, 0x300> flags{};
        const auto mark = [&flags](u32 first, u32 last) {
            for (u32 id = first; id <= last; id++) {
                flags[id] = true;
            }
        };
        mark(0x000, 0x03F); // Interrupts and the end of a list
        mark(0x0AF, 0x0B7); // Procedural texture tables
        mark(0x0E6, 0x0EF); // Fog table
        mark(0x1C5, 0x1CF); // Lighting tables
        mark(0x22E, 0x22F); // The two a draw is started with
        mark(0x232, 0x235); // Fixed attribute
        mark(0x238, 0x23D); // Where the command list is
        mark(0x25F, 0x25F); // Primitive restart
        mark(0x290, 0x298); // Geometry shader uniforms
        mark(0x29B, 0x2A3); // Geometry shader code
        mark(0x2A5, 0x2AD); // Geometry shader operand descriptors
        mark(0x2C0, 0x2C8); // Vertex shader uniforms
        mark(0x2CB, 0x2D3); // Vertex shader code
        mark(0x2D5, 0x2DD); // Vertex shader operand descriptors
        return flags;
    }();

    if (last_registers.size() > 20000) {
        last_registers.clear();
    }
    Common::Hitches::NoteDrawSite(DrawSite::Draws);
    const auto [it, fresh] = last_registers.try_emplace((static_cast<u64>(list) << 32) | index);
    if (fresh) {
        Common::Hitches::NoteDrawSite(DrawSite::Fresh);
    } else {
        const std::array<u32, 0x300>& before = it->second;
        std::array<bool, 0x300 / 0x40> differs{};
        bool any = false;
        for (u32 id = 0; id < 0x300; id++) {
            if (now[id] != before[id] && !passes_through[id]) {
                differs[id / 0x40] = true;
                any = true;
            }
        }
        if (!any) {
            Common::Hitches::NoteDrawSite(DrawSite::Same);
        } else {
            if (differs[1]) {
                Common::Hitches::NoteDrawSite(DrawSite::Rasterizer);
            }
            if (differs[2] || differs[3]) {
                Common::Hitches::NoteDrawSite(DrawSite::Texturing);
            }
            if (differs[4]) {
                Common::Hitches::NoteDrawSite(DrawSite::Framebuffer);
            }
            if (differs[5] || differs[6] || differs[7]) {
                Common::Hitches::NoteDrawSite(DrawSite::Lighting);
            }
            if (differs[8] || differs[9]) {
                Common::Hitches::NoteDrawSite(DrawSite::Geometry);
            }
            if (differs[10]) {
                Common::Hitches::NoteDrawSite(DrawSite::GeometryShader);
            }
            if (differs[11]) {
                Common::Hitches::NoteDrawSite(DrawSite::VertexShader);
            }
        }
    }
    it->second = now;
}

} // Anonymous namespace

MICROPROFILE_DEFINE(GPU_Drawing, "GPU", "Drawing", MP_RGB(50, 50, 240));

using namespace DebugUtils;

// Class representing implementation details of each internal register
// The set/get pattern is used instead of a bitfield union to allow
// constexpr evaluation.
class RegImplInfo {
private:
    using NeedsSpecialHandlingBF = BitField<0, 1, u16>;
    using SupportsBatchBF = BitField<1, 1, u16>;
    using RegsUntilSpecialBF = BitField<2, 14, u16>;

    u16 raw{};

public:
    constexpr bool NeedsSpecialHandling() const {
        return NeedsSpecialHandlingBF::ExtractValue(raw) != 0;
    }

    constexpr void SetNeedsSpecialHandling() {
        raw = (raw & ~NeedsSpecialHandlingBF::mask) | NeedsSpecialHandlingBF::FormatValue(1);
    }

    constexpr bool SupportsBatch() const {
        return SupportsBatchBF::ExtractValue(raw) != 0;
    }

    constexpr void SetSupportsBatch() {
        raw = (raw & ~SupportsBatchBF::mask) | SupportsBatchBF::FormatValue(1);
    }

    constexpr u16 RegsUntilSpecial() const {
        return RegsUntilSpecialBF::ExtractValue(raw);
    }

    constexpr void SetRegsUntilSpecial(u16 value) {
        raw = (raw & ~RegsUntilSpecialBF::mask) | RegsUntilSpecialBF::FormatValue(value);
    }
};

union CommandHeader {
    u32 hex;
    BitField<0, 16, u32> cmd_id;
    BitField<16, 4, u32> parameter_mask;
    BitField<20, 8, u32> extra_data_length;
    BitField<31, 1, u32> group_commands;
};
static_assert(sizeof(CommandHeader) == sizeof(u32), "CommandHeader has incorrect size!");

/**
 * Command lists a game sends again unchanged.
 *
 * A game redraws what has not changed, frame after frame. Monster Hunter 4 Ultimate makes its
 * touch screen anew with one list of some 214 draws every frame, in the buffer it draws the top
 * screen in next, though nothing on it moves: two lists take turns, each the same as the one
 * two frames before, draw for draw. On an Adreno 610 at 1.5x that is a fifth of the GPU's frame,
 * and the vertices of most of those draws are shaded on the processor.
 *
 * Such a list is recorded when it is carried out: a key for each of its draws over everything
 * the pixels it makes go by (RepeatDrawKey), and whether its result could be put back without
 * drawing: one colour and depth target, its first draw overwriting all of an area of it, every
 * later draw within that area, nothing read of the target that the list did not draw itself
 * first. When a run has the keys of the run before at its address, the colour and depth of the
 * area are kept (RasterizerInterface::CaptureListResult). The next time the list comes it is run
 * without drawing (RunListChecking): its registers are written as always, its draws are only
 * keyed and compared. If every one is the same, the area gets back what was kept
 * (RestoreListResult) and the draws are not made, nor their vertices shaded. If one is not, what
 * the run changed is put back as it was and the list is carried out as usual. The interrupts
 * the list raises are held while it is checked, and raised as they would have been.
 *
 * Off with Experiments4 LegacyListRepeat (the renderer says it keeps no results then).
 */
struct PicaCore::ListRepeat {
    /// A draw's key is made of these parts (see RepeatDrawKey): the registers in twelve blocks;
    /// the vertex shader's program, its bools and ints, its floats read; the same of the
    /// geometry shader; the default attributes; the tables; the vertex data; the textures
    static constexpr u32 KEY_PARTS = 26;
    using KeyParts = std::array<u64, KEY_PARTS>;
    struct Record {
        PAddr addr{};
        u32 size{};
        /// When it was last used (`clock`), for which record gives way to a new list
        u64 used{};
        /// The keys of the draws of its last run that was carried out, and their parts
        std::vector<u64> keys;
        std::vector<KeyParts> key_parts;
        /// Whether that run's result can be put back without drawing, and was kept
        bool repeatable{};
        bool kept{};
        /// The area of the target its first draw overwrote, in the viewport's terms; whether
        /// what depth and stencil held before was known (and so part of the first key), and
        /// whether they are kept with the colour: only where a draw of the image writes them,
        /// as otherwise they stay what they were
        Common::Rectangle<s32> area{};
        bool with_depth{};
        bool keep_depth{};
        /// The buffers of that target, and their sizes (as PriorRules looks at them)
        PAddr colour_addr{};
        PAddr depth_addr{};
        u32 colour_bytes{};
        u32 depth_bytes{};
        /// Where the list draws (ListRole) and how many lists that drew there had come since
        /// the last transfer when it came: a list sent from another place each time is found
        /// by these (Metal Gear Solid's touch screen comes from two buffers in turn, a little
        /// further on in them every frame)
        u64 role{};
        u32 ordinal{};
        /// Runs in a row that were not the run before, and the clock before which it is not
        /// recorded again: a list that changes every frame costs no keys for long
        u32 changed{};
        u64 record_after{};
        /// Checks in a row that found it different (put back resets it)
        u32 check_failures{};
        /// The draws of the run the kept image is of: all of them, or the first ones where the
        /// list's later draws change from run to run (Monster Hunter's map marker on a panel
        /// of 214 draws): those are checked, the image put back, and the rest drawn as usual
        u32 kept_draws{};
        /// The draws at the start found the same as the run before, the last time it differed:
        /// the next recorded run keeps its image there, if they are enough (MIN_PREFIX)
        u32 stable{};
        /// What the geometry shader's draws up to the kept image left that a draw carried out
        /// changes and the registers do not tell: b15, which the pipeline sets after every
        /// invocation, and the shader unit, whose registers last from one invocation to the
        /// next. Put back with the image, as the draws would have left them.
        bool kept_gs{};
        bool kept_gs_b15{};
        std::shared_ptr<GeometryShaderUnit> kept_gs_unit;
    };
    /// Games send ten or more lists between two runs of one (Monster Hunter 4 sends five a
    /// frame from two alternating places, Metal Gear Solid a dozen that draw): fewer records
    /// and each is given away before its list comes again. Few lists are kept, though, and
    /// their images can be large. (As many as the renderer has places for kept images.)
    static constexpr std::size_t RECORDS = 64;
    static constexpr std::size_t MOST_KEPT = 8;
    /// A kept result gives way to a new one only if its list has not come in this many runs of
    /// lists: otherwise lists that come in turn would push each other out before coming again
    static constexpr u64 RECENT = 2 * RECORDS;
    /// A kept result whose list came in this many runs of lists is in use: it does not give way
    /// to make memory for another
    static constexpr u64 IN_USE = 16;
    /// The fewest draws at the start of a list worth keeping an image of where later ones change
    static constexpr u32 MIN_PREFIX = 16;
    /// The fewest draws worth keeping an image of at all: putting the image back is a copy of
    /// the area, which costs about what a draw over all of it does
    static constexpr u32 MIN_KEPT_DRAWS = 4;
    /// How far a list found by where it draws may have moved since it came (Metal Gear Solid's
    /// move by a few hundred bytes a frame, its two buffers are 1.5 MiB apart)
    static constexpr u32 MOST_MOVED = 64 * 1024;
    /// Measuring: runs of long lists told where they differed; whether a lack of room was told;
    /// bottom-screen runs told where they differed, and when the last was
    u32 long_told{};
    bool no_room_told{};
    u32 bottom_told{};
    u64 bottom_told_clock{};
    /// Lists with more vertices or texture bytes than this are not followed: the key would cost
    /// more than drawing them, and screens that stay as they are are made of small draws
    static constexpr u32 MOST_VERTICES = 65536;
    static constexpr u32 MOST_TEXTURE_BYTES = 4 * 1024 * 1024;
    std::array<Record, RECORDS> records{};
    u64 clock{};

    /// The run under way: its record (none: the list is not followed), whether it is checked,
    /// the keys of its draws, whether it can still be put back, where it draws
    Record* record{};
    bool checking{};
    std::vector<u64> keys;
    std::vector<KeyParts> key_parts;
    KeyParts parts{};
    bool repeatable{};
    bool first{};
    bool used_gs{};
    /// The draws the image kept during this recorded run is of (0: none kept during it), and
    /// whether a checked run went over to drawing at the kept image's end
    u32 kept_during{};
    bool switched{};
    /// Whether a draw of the run so far went through the geometry shader (recorded or checked)
    bool gs_seen{};
    /// Where the run's first draw goes: its viewport and colour target. A viewport of 240x320
    /// is the bottom screen's (the top one's is 240x400): those runs are counted on their own.
    bool first_view{};
    Common::Rectangle<s32> view{};
    PAddr view_color{};
    /// What the renderer said it had not drawn when the run began (RasterizerInterface::
    /// DrawsNotDrawn): a run during which that counts up has not left what its draws tell
    u64 not_drawn_before{};
    std::array<std::atomic<u32>, ListRepeatEndCount> bottom_ends{};
    std::atomic<u32> bottom_repeated{};
    std::atomic<u32> bottom_draws_left_out{};
    /// The last memory fills carried out, and the emulated GPU's write count of what each filled
    /// right after it: a buffer whose count is still that holds the fill's value throughout
    struct Fill {
        PAddr start{};
        PAddr end{};
        u32 value{};
        u32 mode{};
        u32 count_after{};
    };
    std::array<Fill, 8> fills{};
    u32 next_fill{};
    /// The last runs whose draws were all keyed (recorded whole, or checked and put back):
    /// what they left in the area of their target is what their keys tell, for as long as the
    /// emulated GPU's write count of each buffer is what it was right after. (Captain Toad
    /// draws its touch screen with one list over what another drew.)
    struct Result {
        u64 key{};
        Common::Rectangle<s32> area{};
        PAddr colour{};
        u32 colour_bytes{};
        u32 colour_count{};
        /// Depth is known after the run where it was known before it (`with_depth`)
        bool depth_known{};
        PAddr depth{};
        u32 depth_bytes{};
        u32 depth_count{};
    };
    std::array<Result, 4> results{};
    u32 next_result{};
    /// Recorded runs whose colour and depth each of PriorRules told the prior content of
    std::array<std::atomic<u32>, PriorRuleCount> prior_colour{};
    std::array<std::atomic<u32>, PriorRuleCount> prior_depth{};
    static bool IsBottomScreen(const Common::Rectangle<s32>& view) {
        // (with a margin: Monster Hunter's panel is drawn with a viewport of 248x328)
        const s32 width = std::abs(view.GetWidth());
        const s32 height = std::abs(view.GetHeight());
        const auto near = [](s32 value, s32 size) { return value >= size && value <= size + 16; };
        return (near(width, 240) && near(height, 320)) || (near(width, 320) && near(height, 240));
    }

    Common::Rectangle<s32> area{};
    PAddr color{};
    PAddr depth{};
    u32 color_bytes{};
    u32 depth_bytes{};
    u32 color_format{};
    u32 depth_format{};
    u32 target_width{};
    u32 target_height{};
    bool with_depth{};
    /// Whether a draw of the run so far writes depth or stencil
    bool writes_depth{};
    u32 vertices{};
    u32 texture_bytes{};
    /// Lists come since the last transfer, for each place they draw to (ListRole), and the
    /// clock at that transfer: a record used after it is not taken for another list
    std::vector<std::pair<u64, u32>> role_counts;
    u64 transfer_clock{};
    std::atomic<u32> found_by_role{};
    std::atomic<u32> kept_colour_only{};
    /// Checking: the draws compared so far, and whether one was different
    std::size_t at{};
    bool different{};
    std::vector<std::pair<Service::GSP::InterruptId, u64>> held;
    /// Hashes of the textures already looked at in the run: address, size, GPU writes, hash
    struct TextureHash {
        PAddr addr;
        u32 size;
        u32 writes;
        u64 hash;
    };
    std::vector<TextureHash> textures;
    /// The hash of the lighting tables, and the count of their writes it was made at
    u32 lut_hash_writes{~0u};
    u64 lut_hash{};
    /// The float uniforms programs read, worked out once for each program and entry
    std::vector<std::pair<u64, std::array<u64, 2>>> uniforms_read;
    /// The temporaries geometry programs can read before writing them, likewise
    std::vector<std::pair<u64, u32>> temporaries_read_first;

    /// What a checked run changes, to be put back where it turns out different
    struct Snapshot {
        decltype(PicaCore::regs) regs;
        decltype(PicaCore::dirty_regs) dirty_regs;
        decltype(PicaCore::gs_unit) gs_unit;
        decltype(PicaCore::vs_setup) vs_setup;
        decltype(PicaCore::gs_setup) gs_setup;
        decltype(PicaCore::proctex) proctex;
        decltype(PicaCore::lighting) lighting;
        decltype(PicaCore::fog) fog;
        decltype(PicaCore::input_default_attributes) input_default_attributes;
        decltype(PicaCore::immediate) immediate;
        decltype(PicaCore::delay_generator) delay_generator;
        decltype(PicaCore::primitive_assembler) primitive_assembler;
        std::size_t called_next{};
        u32 lighting_lut_writes{};
    };
    std::unique_ptr<Snapshot> snapshot;

    std::atomic<u32> repeated{};
    std::atomic<u32> draws_left_out{};
    std::atomic<u32> different_runs{};
    std::atomic<u32> not_put_back{};
    std::atomic<u32> kept_results{};
    /// How the recorded runs ended (ListRepeatEnd), counted: why a list is not kept
    u32 why{};
    std::array<std::atomic<u32>, ListRepeatEndCount> ends{};
    /// What stopped the run, told in the log the first time for each list and reason
    std::string why_text;
    std::vector<std::pair<PAddr, u32>> told;
    /// Checking aid (VerifyListRepeat): a list found unchanged that is drawn after all, to
    /// compare; how many were, how many came out different, and the lists told of
    bool verify_pending{};
    u32 verify_turn{};
    std::atomic<u32> verified{};
    std::atomic<u32> verified_different{};
    std::vector<PAddr> verify_told;
};

PicaCore::PicaCore(Memory::MemorySystem& memory_, std::shared_ptr<DebugContext> debug_context_)
    : memory{memory_}, debug_context{std::move(debug_context_)},
      geometry_pipeline{regs.internal, gs_unit, gs_setup},
      shader_engine{CreateEngine(Settings::values.use_shader_jit.GetValue())},
      few_vertices_engine{CreateEngine(false)}, list_repeat{std::make_unique<ListRepeat>()} {
    InitializeRegs();
    dirty_regs.SetAllDirty();

    const auto submit_vertex = [this](const AttributeBuffer& buffer) {
        const auto add_triangle = [this](const OutputVertex& v0, const OutputVertex& v1,
                                         const OutputVertex& v2) {
            rasterizer->AddTriangle(v0, v1, v2);
        };
        const auto vertex = OutputVertex(regs.internal.rasterizer, buffer);
        primitive_assembler.SubmitVertex(vertex, add_triangle);
    };

    gs_unit.SetVertexHandlers(submit_vertex, [this]() { primitive_assembler.SetWinding(); });
    geometry_pipeline.SetVertexHandler(submit_vertex);

    primitive_assembler.Reconfigure(PipelineRegs::TriangleTopology::List);
}

PicaCore::~PicaCore() = default;

void PicaCore::InitializeRegs() {
    // Values initialized by GSP
    regs.internal.irq_autostop = 1;
    regs.internal.irq_mask = 0xFFFFFFF0;
    // Older versions of libctru didn't initialize this, initialize it here to avoid endless black
    // screen. Not needed on actual hardware due to previous software already having set it up
    regs.internal.irq_compare = 0x12345678;

    auto& framebuffer_top = regs.framebuffer_config[0];
    auto& framebuffer_sub = regs.framebuffer_config[1];

    // Set framebuffer defaults from nn::gx::Initialize
    framebuffer_top.address_left1 = 0x181E6000;
    framebuffer_top.address_left2 = 0x1822C800;
    framebuffer_top.address_right1 = 0x18273000;
    framebuffer_top.address_right2 = 0x182B9800;
    framebuffer_sub.address_left1 = 0x1848F000;
    framebuffer_sub.address_left2 = 0x184C7800;

    framebuffer_top.width.Assign(240);
    framebuffer_top.height.Assign(400);
    framebuffer_top.stride = 3 * 240;
    framebuffer_top.color_format.Assign(PixelFormat::RGB8);
    framebuffer_top.active_fb = 0;

    framebuffer_sub.width.Assign(240);
    framebuffer_sub.height.Assign(320);
    framebuffer_sub.stride = 3 * 240;
    framebuffer_sub.color_format.Assign(PixelFormat::RGB8);
    framebuffer_sub.active_fb = 0;

    // Tales of Abyss expects this register to have the following default values.
    auto& gs = regs.internal.gs;
    gs.max_input_attribute_index.Assign(1);
    gs.shader_mode.Assign(ShaderRegs::ShaderMode::VS);
}

void PicaCore::BindRasterizer(VideoCore::RasterizerInterface* rasterizer) {
    this->rasterizer = rasterizer;
}

void PicaCore::SetInterruptHandler(Service::GSP::InterruptHandler& signal_interrupt) {
    this->signal_interrupt = signal_interrupt;
}

static consteval std::array<RegImplInfo, RegsInternal::NUM_REGS> BuildRegImplFlagsLUT() {
    std::array<RegImplInfo, RegsInternal::NUM_REGS> table{};

    // Marks the register as needing special handling.
    const auto mark_special = [&table](u32 index) { table[index].SetNeedsSpecialHandling(); };

    // Marks the register as supporting batch writes.
    const auto mark_batch = [&table](u32 index) { table[index].SetSupportsBatch(); };

    // Single registers
    mark_special(PICA_REG_INDEX(irq_request));
    mark_special(PICA_REG_INDEX(pipeline.triangle_topology));
    mark_special(PICA_REG_INDEX(pipeline.restart_primitive));
    mark_special(PICA_REG_INDEX(pipeline.vs_default_attributes_setup.index));
    mark_special(PICA_REG_INDEX(pipeline.trigger_draw));
    mark_special(PICA_REG_INDEX(pipeline.trigger_draw_indexed));
    mark_special(PICA_REG_INDEX(gs.bool_uniforms));
    mark_special(PICA_REG_INDEX(vs.output_mask));
    mark_special(PICA_REG_INDEX(vs.bool_uniforms));

    // Array based registers
    for (u32 i = 0; i < 2; ++i) {
        mark_special(PICA_REG_INDEX(pipeline.command_buffer.trigger[0]) + i);
    }
    for (u32 i = 0; i < 3; ++i) {
        mark_special(PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[0]) + i);
        mark_batch(PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[0]) + i);
    }
    for (u32 i = 0; i < 4; ++i) {
        mark_special(PICA_REG_INDEX(vs.int_uniforms[0]) + i);
        mark_special(PICA_REG_INDEX(gs.int_uniforms[0]) + i);
    }
    for (u32 i = 0; i < 8; ++i) {
        mark_special(PICA_REG_INDEX(gs.uniform_setup.set_value[0]) + i);
        mark_batch(PICA_REG_INDEX(gs.uniform_setup.set_value[0]) + i);
        mark_special(PICA_REG_INDEX(vs.uniform_setup.set_value[0]) + i);
        mark_batch(PICA_REG_INDEX(vs.uniform_setup.set_value[0]) + i);
        mark_special(PICA_REG_INDEX(gs.program.set_word[0]) + i);
        mark_batch(PICA_REG_INDEX(gs.program.set_word[0]) + i);
        mark_special(PICA_REG_INDEX(vs.program.set_word[0]) + i);
        mark_batch(PICA_REG_INDEX(vs.program.set_word[0]) + i);
        mark_special(PICA_REG_INDEX(gs.swizzle_patterns.set_word[0]) + i);
        mark_batch(PICA_REG_INDEX(gs.swizzle_patterns.set_word[0]) + i);
        mark_special(PICA_REG_INDEX(vs.swizzle_patterns.set_word[0]) + i);
        mark_batch(PICA_REG_INDEX(vs.swizzle_patterns.set_word[0]) + i);
        mark_special(PICA_REG_INDEX(lighting.lut_data[0]) + i);
        mark_batch(PICA_REG_INDEX(lighting.lut_data[0]) + i);
        mark_special(PICA_REG_INDEX(texturing.fog_lut_data[0]) + i);
        mark_batch(PICA_REG_INDEX(texturing.fog_lut_data[0]) + i);
        mark_special(PICA_REG_INDEX(texturing.proctex_lut_data[0]) + i);
        mark_batch(PICA_REG_INDEX(texturing.proctex_lut_data[0]) + i);
    }

    // Build distances to next special register.
    u16 regs_since_special = std::numeric_limits<u16>::max();
    for (size_t i = RegsInternal::NUM_REGS; i-- > 0;) {
        if (table[i].NeedsSpecialHandling()) {
            regs_since_special = 0;
        }
        table[i].SetRegsUntilSpecial(regs_since_special);
        if (regs_since_special != std::numeric_limits<u16>::max()) {
            regs_since_special++;
        }
    }

    return table;
}

static constexpr std::array<RegImplInfo, RegsInternal::NUM_REGS> reg_impl_flags_lut =
    BuildRegImplFlagsLUT();

// Expand a 4-bit mask to 4-byte mask, e.g. 0b0101 -> 0x00FF00FF
static constexpr std::array<u32, 16> ExpandBitsToBytes = {
    0x00000000, 0x000000ff, 0x0000ff00, 0x0000ffff, 0x00ff0000, 0x00ff00ff, 0x00ffff00, 0x00ffffff,
    0xff000000, 0xff0000ff, 0xff00ff00, 0xff00ffff, 0xffff0000, 0xffff00ff, 0xffffff00, 0xffffffff,
};

/**
 * This is the main loop for processing GPU command lists. On Azahar, it's the most
 * CPU expensive function (excluding the inner Draw calls) due to applications submitting
 * 10-50 command lists per frame, each with hundreds of commands in them. For this reason,
 * it is important that this function is well optimized to reduce the load on the CPU.
 *
 * Each command in the list has the following properties:
 *  - Commands come in [value (32 bit), header (32 bit)] pairs, most of the time.
 *  - The register ID that the 32 bit value should be written to is stored in the header.
 *  - The mask of bits that should be written comes in the header
 *    (to be able to write individual bytes of the 4-byte register)
 *  - Commands can have an extra length N, which means that N extra words follow
 *    after the header word.
 *    - If group_command is set in the header, N sequential registers are
 *      written to starting from the ID + 1 specified in the header.
 *    - If group_command is not set, the same register is written
 *      to with the N extra words. This is used for things like shader uploads
 *      which has a single register ID.
 *
 * Regarding implementation details, we store all register values in an array,
 * as well as a dirty array to indicate which registers have changed since
 * the last draw. Some registers need special handling, as they are "trigger"
 * registers that start the draw, or store the data in the shader units.
 *
 * To be able to determine if a register is special, we use a lookup table
 * generated by BuildRegImplFlagsLUT(). This allows determining if a register
 * is special or not in O(1). This LUT also determines if a register has
 * support for batch handling (extra_data_length != 0 && group_command == 0)
 * and the amount of commands away from the next special register, useful for
 * sequential writes (extra_data_length != 0 && group_command == 1).
 *
 * As much as possible, we want to target the following optimizations:
 *  - We should prevent branches and jumps to functions if they are not needed.
 *  - We should clearly separate special command handling from normal commands
 *    that are much cheaper to handle.
 *  - Commands with extra length should be processed in batch if possible.
 *  - Vectorization should be used as much as possible.
 *
 * On the other hand, if PICA debugging is enabled we should avoid optimizations
 * that would make debugging more complicated.
 */
void PicaCore::ProcessCmdList(PAddr list, u32 size, bool ignore_list) [[hot]] {
    if (ignore_list) {
        list_copy = nullptr;
        signal_interrupt(Service::GSP::InterruptId::P3D, delay_generator.CalculateAndResetDelay());
        return;
    }

    const u8* head =
        list_copy ? std::exchange(list_copy, nullptr) : memory.GetPhysicalPointer(list);

    // A list sent again unchanged need not be drawn again: see ListRepeat
    ListRepeat& repeat = *list_repeat;
    repeat.record = nullptr;
    const bool followed = head != nullptr && !debug_context && rasterizer->KeepsListResults()
#ifdef CITRA_ENABLE_TRACE_MARKERS
                          && !VideoCore::FrameStateDump::IsActive()
#endif
        ;
    // Where it draws. A list that draws nothing has nothing to put back, and is given no record:
    // games send many (a dozen a frame and more), which would push out those of lists that do.
    const std::optional<u64> drawn_at = followed ? ListRole(head, size) : std::nullopt;
    if (followed && !drawn_at) {
        repeat.ends[NoDraws].fetch_add(1, std::memory_order_relaxed);
    } else if (followed) {
        repeat.clock++;
        // How many lists that draw there came before it since the last transfer
        const u64 role = *drawn_at;
        u32 ordinal = 0;
        if (role != 0) {
            auto count = std::ranges::find(repeat.role_counts, role, &std::pair<u64, u32>::first);
            if (count == repeat.role_counts.end()) {
                if (repeat.role_counts.size() >= 64) {
                    repeat.role_counts.clear();
                }
                repeat.role_counts.emplace_back(role, 0);
                count = std::prev(repeat.role_counts.end());
            }
            ordinal = count->second++;
        }
        // Its record: the one of its address, else the nearest one of a list that drew where it
        // draws, in its place, that has not come since the last transfer, a little before or
        // after it in memory and of about its size. (Its keys say whether it is the same.)
        // Games that send from two buffers in turn have a list of the other buffer come in
        // between, far off: that one is not taken (Monster Hunter 4's stay where they are).
        auto found = std::ranges::find_if(repeat.records, [&](const ListRepeat::Record& r) {
            return r.addr == list && r.size == size && r.used != 0;
        });
        if (found == repeat.records.end() && role != 0) {
            u32 nearest = ListRepeat::MOST_MOVED + 1;
            for (auto r = repeat.records.begin(); r != repeat.records.end(); ++r) {
                const u32 distance = r->addr > list ? r->addr - list : list - r->addr;
                const u32 size_change = r->size > size ? r->size - size : size - r->size;
                if (r->role == role && r->ordinal == ordinal && r->used != 0 &&
                    r->used <= repeat.transfer_clock && distance < nearest &&
                    size_change <= size / 4) {
                    nearest = distance;
                    found = r;
                }
            }
            if (found != repeat.records.end()) {
                found->addr = list;
                found->size = size;
                repeat.found_by_role.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (found == repeat.records.end()) {
            found = std::ranges::min_element(repeat.records, {}, &ListRepeat::Record::used);
            if (found->kept) {
                rasterizer->ReleaseListResult(static_cast<u32>(found - repeat.records.begin()));
            }
            *found = ListRepeat::Record{.addr = list, .size = size};
        }
        found->role = role;
        found->ordinal = ordinal;
        found->used = repeat.clock;
        repeat.record = &*found;
        if (found->kept && found->repeatable && RunListChecking(head, size)) {
            repeat.record = nullptr;
            return;
        }
        if (repeat.clock < found->record_after) {
            // It changes from one run to the next: not keyed for a while
            repeat.record = nullptr;
            repeat.ends[BackedOff].fetch_add(1, std::memory_order_relaxed);
        }
    } else {
        repeat.ends[NotFollowed].fetch_add(1, std::memory_order_relaxed);
    }
    if (repeat.record != nullptr) {
        repeat.checking = false;
        repeat.keys.clear();
        repeat.key_parts.clear();
        repeat.textures.clear();
        repeat.repeatable = true;
        repeat.why = Same;
        repeat.first = true;
        repeat.used_gs = false;
        repeat.gs_seen = false;
        repeat.kept_during = 0;
        repeat.not_drawn_before = rasterizer->DrawsNotDrawn();
        repeat.first_view = true;
        repeat.view = {};
        repeat.view_color = 0;
        repeat.writes_depth = false;
        repeat.vertices = 0;
        repeat.texture_bytes = 0;
    }
    cmd_list.Reset(list, head, size);
    RunCommands();

    if (repeat.verify_pending) {
        // The list found unchanged was drawn after all: what it drew against what was kept
        repeat.verify_pending = false;
        ListRepeat::Record* const record =
            &*std::ranges::find_if(repeat.records, [&](const ListRepeat::Record& r) {
                return r.addr == list && r.size == size && r.used == repeat.clock;
            });
        if (record->kept && record->kept_draws >= record->keys.size()) {
            VerifyKeptImage(list, static_cast<u32>(record - repeat.records.data()));
        }
    }

    if (ListRepeat::Record* const record = repeat.record) {
        // The run was recorded: kept if it was the run before as well
        repeat.record = nullptr;
        const bool repeatable = repeat.repeatable && !repeat.keys.empty() &&
                                primitive_assembler.IsEmpty() && geometry_pipeline.IsEmpty();
        const bool same = repeatable && record->repeatable && repeat.keys == record->keys;
        u32 end = repeat.why;
        if (repeat.repeatable) {
            end = repeat.keys.empty()              ? NoDraws
                  : !primitive_assembler.IsEmpty() ? AssemblerAtEnd
                  : !geometry_pipeline.IsEmpty()   ? GsBusyAtEnd
                  : !same && record->keys.empty()  ? FirstRun
                  : !same                          ? Differed
                                                   : Same;
        }
        const u32 slot = static_cast<u32>(record - repeat.records.data());
        // The draws at the start that are the same as the run before
        u32 leading = 0;
        if (repeatable && record->repeatable) {
            const std::size_t draws = std::min(repeat.keys.size(), record->keys.size());
            while (leading < draws && repeat.keys[leading] == record->keys[leading]) {
                leading++;
            }
        }
        if (same) {
            record->changed = 0;
            // All of it: an image of the whole run, in place of one of its first draws
            const u32 all = static_cast<u32>(repeat.keys.size());
            if (record->kept && record->kept_draws != all) {
                rasterizer->ReleaseListResult(slot);
                record->kept = false;
            }
            if (!record->kept) {
                end = KeepRunImage(slot, all);
            }
        } else {
            // The kept image stays good where it is of this run's first draws: kept during it,
            // or kept before of draws this run made the same (its keys replace those below)
            const bool image_of_this_run =
                record->kept &&
                (repeat.kept_during == record->kept_draws ||
                 (record->kept_draws < record->keys.size() && leading >= record->kept_draws));
            if (record->kept && !image_of_this_run) {
                rasterizer->ReleaseListResult(slot);
                record->kept = false;
            }
            if (repeat.keys.size() >= 64 && record->keys.size() >= 64 && repeat.long_told < 40 &&
                leading < repeat.keys.size()) {
                // Measuring: where long lists differ from run to run
                repeat.long_told++;
                std::string differ;
                if (leading < repeat.key_parts.size() && leading < record->key_parts.size()) {
                    for (u32 part = 0; part < ListRepeat::KEY_PARTS; part++) {
                        if (repeat.key_parts[leading][part] != record->key_parts[leading][part]) {
                            differ += fmt::format(" {}", part);
                        }
                    }
                }
                LOG_INFO(HW_GPU,
                         "List {:08X} of {} draws differed from its run before at draw {}"
                         " (parts{}), kept image of {} draws",
                         list, repeat.keys.size(), leading, differ,
                         record->kept ? record->kept_draws : 0u);
            }
            record->stable = leading >= ListRepeat::MIN_PREFIX ? leading : 0;
            if (record->stable == 0) {
                record->changed = std::min<u32>(record->changed + 1, 8);
                // Two runs that differed in a row: looked at again after a while, the longer the
                // more often that happened
                if (record->changed >= 2) {
                    record->record_after = repeat.clock + (u64{1} << record->changed);
                }
            } else {
                record->changed = 0;
            }
        }
        if (end == Differed) {
            // Where the run differs from the one before: the first draw, and its parts
            const std::size_t draws = std::min(repeat.keys.size(), record->keys.size());
            std::size_t at = 0;
            while (at < draws && repeat.keys[at] == record->keys[at]) {
                at++;
            }
            std::string differ;
            if (at < draws && at < repeat.key_parts.size() && at < record->key_parts.size()) {
                for (u32 part = 0; part < ListRepeat::KEY_PARTS; part++) {
                    if (repeat.key_parts[at][part] != record->key_parts[at][part]) {
                        differ += fmt::format(" {}", part);
                    }
                }
            }
            repeat.why_text += fmt::format("; {} draws against {}, first different draw {}, "
                                           "parts{}",
                                           repeat.keys.size(), record->keys.size(), at, differ);
        }
        record->repeatable = repeatable;
        record->keys = repeat.keys;
        record->key_parts = repeat.key_parts;
        if (repeatable && rasterizer->DrawsNotDrawn() == repeat.not_drawn_before) {
            // Every draw keyed, and drawn: what the run left is known, for the lists after it
            record->with_depth = repeat.with_depth;
            record->colour_addr = repeat.color;
            record->depth_addr = repeat.depth;
            record->colour_bytes = repeat.color_bytes;
            record->depth_bytes = repeat.depth_bytes;
            if (!record->kept) {
                record->area = repeat.area;
            }
            NoteListResult(slot);
        }
        repeat.ends[end].fetch_add(1, std::memory_order_relaxed);
        if (ListRepeat::IsBottomScreen(repeat.view)) {
            repeat.bottom_ends[end].fetch_add(1, std::memory_order_relaxed);
        }
        if (end == Differed && ListRepeat::IsBottomScreen(repeat.view) && repeat.bottom_told < 40 &&
            repeat.clock >= repeat.bottom_told_clock + 400) {
            // Measuring: where the bottom screen's lists differ while one plays, now and then
            repeat.bottom_told++;
            repeat.bottom_told_clock = repeat.clock;
            LOG_INFO(HW_GPU, "Bottom-screen list {:08X} ({} bytes, role {:016X}/{}) differed{}",
                     list, size, record->role, record->ordinal, repeat.why_text);
        }
        if (end != Same && (end != FirstRun || ListRepeat::IsBottomScreen(repeat.view)) &&
            repeat.told.size() < 96 &&
            std::ranges::find(repeat.told, std::pair{list, end}) == repeat.told.end()) {
            repeat.told.emplace_back(list, end);
            LOG_INFO(HW_GPU,
                     "List {:08X} ({} bytes) not kept: reason {} after {} draws{}; first draw into "
                     "{:08X}, viewport {}x{}{}",
                     list, size, end, repeat.keys.size(), repeat.why_text, repeat.view_color,
                     std::abs(repeat.view.GetWidth()), std::abs(repeat.view.GetHeight()),
                     ListRepeat::IsBottomScreen(repeat.view) ? " (bottom screen)" : "");
        }
        repeat.why_text.clear();
    }
}

void PicaCore::RunCommands() [[hot]] {
    bool stop_requested = false;
    bool skip_fast_path = false;
    const ListRepeat& repeat = *list_repeat;
    while (cmd_list.current_index < cmd_list.length) {
        if (stop_requested) [[unlikely]] {
            break;
        }
        if (repeat.checking && repeat.different) [[unlikely]] {
            // A list being checked turned out different: it is carried out anew
            break;
        }
        if (cmd_list.current_index % 2 != 0) {
            cmd_list.current_index++;
        }

        // Early path that processes commands in batches of 4. If any of the commands
        // needs special handling or has extra length it stops and falls back to the
        // slower path. This pattern allows the compiler to auto-vectorize the function
        // if the current ISA allows it (that's why we process in batches of 4
        // as most SIMD operations work with 128 bit registers). MSVC is not able to
        // auto-vectorize this part with SSE4.2, due to the LUT read, instead it just
        // unrolls the loop. Other ISAs and/or compilers may be able to do it,
        // that's why it was decided to keep the structure like this.
        if (!debug_context) [[likely]] {
            if (!skip_fast_path) {
                constexpr u32 batch_size = 4;
                u32 index = cmd_list.current_index;
                u32 ids[batch_size], values[batch_size], masks[batch_size];
                u32 run = 0;

                while (run < batch_size && index + 1 < cmd_list.length) {
                    const u32 value = cmd_list.head[index];
                    const CommandHeader header{cmd_list.head[index + 1]};

                    // If extra handling is needed stop and fallback to slower path.
                    if (header.extra_data_length != 0 || header.cmd_id >= RegsInternal::NUM_REGS ||
                        reg_impl_flags_lut[header.cmd_id].NeedsSpecialHandling()) {
                        skip_fast_path = true;
                        break;
                    }

                    ids[run] = header.cmd_id;
                    values[run] = value;
                    masks[run] = header.parameter_mask;
                    ++run;
                    index += 2;
                }

                // Process the commands that we have read so far (up to 4).
                if (run > 0) {
                    delay_generator.AddCommands(run);
                    for (u32 i = 0; i < run; ++i) {
                        const u32 id = ids[i];
                        const u32 write_mask = ExpandBitsToBytes[masks[i]];
                        const u32 old_value = regs.internal.reg_array[id];
                        const u32 new_value = (old_value & ~write_mask) | (values[i] & write_mask);
                        // Games set their materials anew before every draw, mostly to what
                        // they are: that is not a change
                        if (new_value == old_value) {
                            continue;
                        }
                        if (sw_batch_open && id < FIRST_VERTEX_REG) [[unlikely]] {
                            FlushSoftwareBatch();
                        }
                        regs.internal.reg_array[id] = new_value;
                        dirty_regs.Set(id);
                    }
                    cmd_list.current_index = index;

                    // Continue from the while loop in case we reached the end of the list.
                    continue;
                }
            }
        }
        // Slow path, command needs special handling.

        skip_fast_path = false;

        // Read the header and the value to write.
        const u32 value = cmd_list.head[cmd_list.current_index++];
        const CommandHeader header{cmd_list.head[cmd_list.current_index++]};

        // Write to the requested PICA register.
        WriteInternalReg(header.cmd_id, value, header.parameter_mask, stop_requested);

        // Write any extra paramters as well.
        const u32 count = header.extra_data_length;
        if (count == 0)
            continue;

        if (debug_context) [[unlikely]] {
            // Fallback to per word register writes if debugging is
            // enabled.
            for (u32 i = 0; i < count; ++i) {
                if (stop_requested) [[unlikely]] {
                    break;
                }
                const u32 cmd = header.cmd_id + (header.group_commands ? i + 1 : 0);
                const u32 extra_value = cmd_list.head[cmd_list.current_index++];
                WriteInternalReg(cmd, extra_value, header.parameter_mask, stop_requested);
            }
        } else {
            // Handle commands with extra length.
            const u32* extra = &cmd_list.head[cmd_list.current_index];
            cmd_list.current_index += count;

            if (!header.group_commands) {
                // Same register written count times in a row (program/swizzle upload, LUT, etc.).
                WriteInternalRegBatch(header.cmd_id, extra, count, header.parameter_mask,
                                      stop_requested);
            } else {
                // Sequential registers written from header.cmd_id+1 to header.cmd_id+count.
                WriteInternalRegSequential(header.cmd_id + 1, extra, count, header.parameter_mask,
                                           stop_requested);
            }
        }
    }
    FlushSoftwareBatch();
}

template <typename Func>
void PicaCore::ForTwinRegisters(bool clears, Func&& func, bool light_vectors) const {
    const auto& texturing = regs.internal.texturing;
    // What the fragments go by. Culling, viewport, depth range and scissor, and the output
    // map as far as it is used
    func(0x040, 0x050);
    func(0x050, 0x050 + std::min<u32>(regs.internal.rasterizer.vs_output_total, 7));
    func(0x057, 0x070);
    // The texture units that are on (what an idle one holds was left there by earlier draws
    // and differs between the two passes), and the combiner
    func(0x080, 0x081);
    if (texturing.main_config.texture0_enable) {
        func(0x081, 0x08F);
    }
    if (texturing.main_config.texture1_enable) {
        func(0x091, 0x097);
    }
    if (texturing.main_config.texture2_enable) {
        func(0x099, 0x09F);
    }
    if (texturing.main_config.texture3_enable) {
        func(0x0A8, 0x0AE);
    }
    // (The fog's colour and the gas where the draw has fog, and what is left there by other draws
    // where it has none. Not the fog table's port, which holds what was last put through it: that
    // was before the draw or after the one before it, as it comes, and what a draw goes by is the
    // table, see TwinState)
    func(0x0C0, PICA_REG_INDEX(texturing.fog_color));
    if (texturing.fog_mode != TexturingRegs::FogMode::None) {
        func(PICA_REG_INDEX(texturing.fog_color), PICA_REG_INDEX(texturing.fog_lut_offset));
    }
    func(PICA_REG_INDEX(texturing.fog_lut_data[0]) + 8, 0x100);
    // Blending, the tests and the masks; the target
    func(0x100, 0x108);
    func(0x116, 0x11F);
    // Whether the fragments are lit at all
    func(PICA_REG_INDEX(lighting.disable), PICA_REG_INDEX(lighting.disable) + 1);
    if (clears) {
        // A clear done with a quad: which program of the vertex shader's memory it runs does
        // not matter, and what else that memory holds changes between the two
        return;
    }
    // The lights; where the vertices and indices are and how many; the stages after the
    // vertex shader; the vertex shader's configuration
    if (const auto& lighting = regs.internal.lighting; !lighting.disable) {
        // The lights that are on, as with the texture units (Metal Gear Solid: Snake Eater 3D
        // draws most of a scene with the first of two, and the second holds what the frame
        // before or this frame last set)
        for (u32 index = 0; index <= lighting.max_light_index; index++) {
            // (Its colours say whether the rest of it is used)
            const u32 light = 0x140 + lighting.light_enable.GetNum(index) * 0x10;
            const UsedOfLight used = UsedOf(lighting, index);
            func(light, light + 0x04);
            if (used.vector) {
                if (light_vectors) {
                    func(light + 0x04, light + 0x06);
                }
                func(light + 0x09, light + 0x0A);
            }
            if (used.spot && light_vectors) {
                func(light + 0x06, light + 0x08);
            }
            if (used.distance) {
                func(light + 0x0A, light + 0x0C);
            }
        }
        func(0x1C0, 0x1C5);
        func(0x1D0, 0x1D3);
        func(0x1D9, 0x1DA);
    }
    func(0x200, 0x22B);
    func(0x242, 0x243);
    func(0x244, 0x245);
    func(0x24A, 0x24B);
    func(0x251, 0x254);
    func(0x25E, 0x25F);
    // The vertex shader's bool uniforms; its int uniforms as far as its program counts a loop
    // by them (see IntUniformsRead); the rest of its configuration
    func(0x2B0, 0x2B1);
    const u32 ints_read = const_cast<PicaCore*>(this)->IntUniformsRead();
    for (u32 index = 0; index < 4; index++) {
        if (((ints_read >> index) & 1) != 0) {
            func(0x2B1 + index, 0x2B2 + index);
        }
    }
    func(0x2B5, 0x2BE);
    if (regs.internal.pipeline.use_gs != PipelineRegs::UseGS::No) {
        func(0x280, 0x28E);
    }
}

u64 PicaCore::TwinState(bool clears, bool light_vectors) {
    const auto& array = regs.internal.reg_array;
    u64 state = clears ? 1 : light_vectors ? 2 : 3;
    ForTwinRegisters(
        clears,
        [&](u32 from, u32 to) {
            state = Common::HashCombine(
                state, Common::ComputeHash64(&array[from], (to - from) * sizeof(u32)));
        },
        light_vectors);
    if (regs.internal.texturing.fog_mode != TexturingRegs::FogMode::None) {
        state = Common::HashCombine(state, Common::ComputeHash64(fog.lut.data(), sizeof(fog.lut)));
    }
    if (clears) {
        return state;
    }
    state = Common::HashCombine(state, RunnableHash(vs_setup, regs.internal.vs.main_offset));
    if (regs.internal.pipeline.use_gs != PipelineRegs::UseGS::No) {
        state = Common::HashCombine(state, RunnableHash(gs_setup, regs.internal.gs.main_offset));
    }
    return state;
}

u64 PicaCore::RunnableHash(ShaderSetup& setup, u32 main) {
    const u64 key =
        Common::HashCombine(setup.GetProgramCodeHash(), setup.GetSwizzleDataHash(), u64{main});
    auto& [known, hash] = runnable_hashes[(key * 0x9E3779B97F4A7C15ull) >> 56];
    if (known == key) {
        return hash;
    }
    const auto& code = setup.GetProgramCode();
    const auto& swizzles = setup.GetSwizzleData();
    const u32 size = static_cast<u32>(code.size());
    // Everything that can be reached, whichever way the branches go
    std::vector<bool> seen(size);
    std::vector<std::pair<u32, u32>> stretches{{main, size}};
    while (!stretches.empty()) {
        auto [at, end] = stretches.back();
        stretches.pop_back();
        for (; at < end && at < size; at++) {
            const u32 word = code[at];
            const u32 opcode = word >> 26;
            const bool was_seen = seen[at];
            seen[at] = true;
            if (opcode == 0x22) {
                // END
                break;
            }
            if (was_seen) {
                continue;
            }
            const u32 dest = (word >> 10) & 0xFFF;
            const u32 count = word & 0xFF;
            switch (opcode) {
            case 0x24: // CALL
            case 0x25: // CALLC
            case 0x26: // CALLU
                stretches.emplace_back(dest, dest + count);
                break;
            case 0x27: // IFU
            case 0x28: // IFC
                // The part for the other case, and what follows both, which the part gone
                // through here may not come to
                stretches.emplace_back(dest, dest + count);
                stretches.emplace_back(dest + count, end);
                break;
            case 0x29: // LOOP
                stretches.emplace_back(dest + 1, end);
                break;
            case 0x2C: // JMPC
            case 0x2D: // JMPU
                stretches.emplace_back(dest, size);
                break;
            default:
                break;
            }
        }
    }
    u64 result = 0;
    for (u32 at = 0; at < size; at++) {
        if (!seen[at]) {
            continue;
        }
        const u32 word = code[at];
        const u32 opcode = word >> 26;
        result = Common::HashCombine(result, (u64{at} << 32) | word);
        if (opcode < 0x20 || opcode > 0x2D) {
            // Not one that only controls the flow: it has operands
            const u32 pattern = opcode >= 0x30 ? word & 0x1F : word & 0x7F;
            result = Common::HashCombine(result, u64{swizzles[pattern]});
        }
    }
    known = key;
    hash = result;
    return result;
}

namespace {

/// Nibbles a texel of a texture format takes in memory, the ETC ones included (4 and 8 bits)
u32 TextureNibbles(TexturingRegs::TextureFormat format) {
    switch (format) {
    case TexturingRegs::TextureFormat::ETC1:
        return 1;
    case TexturingRegs::TextureFormat::ETC1A4:
        return 2;
    default:
        return TexturingRegs::NibblesPerPixel(format);
    }
}

/// Goes through what a shader program can run from `main`, noting the float uniforms it reads,
/// a bit for each, and whether it reads any from a table by an index register. `by_bools`: a
/// branch on a bool uniform is followed the way it goes; otherwise both ways, as a branch on what
/// the program worked out always is. False if that did not come to an end in good time.
bool WalkUniformsRead(std::span<const u32> code, u32 main, u32 bools, bool by_bools,
                      std::array<u64, 2>& set, bool& indexed_read, u32& ints_read) {
    set = {};
    indexed_read = false;
    // (The int uniforms a loop that is reached counts by, a bit for each)
    ints_read = 0;
    const u32 size = static_cast<u32>(code.size());
    std::vector<bool> seen(size);
    u64 steps = 0;
    // Stretches of the program still to go through: from, up to
    std::vector<std::pair<u32, u32>> stretches{{main, size}};
    while (!stretches.empty()) {
        auto [at, end] = stretches.back();
        stretches.pop_back();
        for (; at < end && at < size; at++) {
            if (++steps > u64{size} * 64) {
                return false;
            }
            const u32 word = code[at];
            const u32 opcode = word >> 26;
            if (opcode == 0x22) {
                // END
                break;
            }
            const bool was_seen = seen[at];
            seen[at] = true;
            if (opcode >= 0x20 && opcode <= 0x2D) {
                // Flow. What a call or a jump leads to is gone through as well; what an IF or a
                // LOOP covers follows it and is gone through anyway, but for an IF on a bool
                // uniform, of which only one part runs.
                const u32 dest = (word >> 10) & 0xFFF;
                const u32 count = word & 0xFF;
                const bool on = ((bools >> ((word >> 22) & 0xF)) & 1) != 0;
                bool leaves = false;
                switch (opcode) {
                case 0x24: // CALL
                case 0x25: // CALLC
                    if (!was_seen) {
                        stretches.emplace_back(dest, dest + count);
                    }
                    break;
                case 0x26: // CALLU
                    if ((on || !by_bools) && !was_seen) {
                        stretches.emplace_back(dest, dest + count);
                    }
                    break;
                case 0x27: // IFU: from here to dest if it is on, the count from dest if not
                    if (by_bools && dest > at) {
                        if (on) {
                            stretches.emplace_back(dest + count, end);
                            end = dest;
                        } else {
                            at = dest - 1;
                        }
                    }
                    break;
                case 0x29: // LOOP: counts by an int uniform
                    ints_read |= 1u << ((word >> 22) & 3);
                    break;
                case 0x2C: // JMPC
                    if (!was_seen) {
                        stretches.emplace_back(dest, size);
                    }
                    break;
                case 0x2D: { // JMPU: taken if the bool is what the count's lowest bit asks
                    const bool taken = on == ((count & 1) == 0);
                    if ((taken || !by_bools) && !was_seen) {
                        stretches.emplace_back(dest, size);
                    }
                    leaves = by_bools && taken;
                    break;
                }
                default:
                    break;
                }
                if (leaves) {
                    break;
                }
                continue;
            }
            if (was_seen) {
                continue;
            }
            // The operand that can be a float uniform, and whether it is indexed
            u32 reg = 0;
            u32 indexed = 0;
            if (opcode >= 0x38) {
                // MAD
                reg = (word >> 10) & 0x7F;
                indexed = (word >> 22) & 3;
            } else if (opcode >= 0x30) {
                // MADI
                reg = (word >> 5) & 0x7F;
                indexed = (word >> 22) & 3;
            } else if (opcode >= 0x18 && opcode <= 0x1B) {
                // The instructions with the operands the other way round
                reg = (word >> 7) & 0x7F;
                indexed = (word >> 19) & 3;
            } else {
                reg = (word >> 12) & 0x7F;
                indexed = (word >> 19) & 3;
            }
            if (reg < 0x20) {
                continue;
            }
            if (indexed != 0) {
                indexed_read = true;
                continue;
            }
            const u32 i = reg - 0x20;
            set[i / 64] |= u64{1} << (i % 64);
        }
    }
    return true;
}

} // Anonymous namespace

const PicaCore::UniformSet& PicaCore::FloatUniformsRead() {
    const u32 main = regs.internal.vs.main_offset;
    // The shader's bool uniforms decide which of its branches run: a game has one program
    // serve many kinds of draw, and switches parts of it on and off with them. The part that
    // is off may read uniforms the game does not set for this kind of draw at all, which hold
    // what another draw left there (New Super Mario Bros. 2: the first draws of each eye's run
    // would read uniform 14 on a branch they do not take, and it is not the same before the
    // two runs). So what is read is found for the bool uniforms as they are.
    u32 bools = 0;
    for (u32 i = 0; i < vs_setup.uniforms.b.size(); i++) {
        bools |= (vs_setup.uniforms.b[i] ? 1u : 0u) << i;
    }
    const u64 key =
        Common::HashCombine(RunnableHash(vs_setup, main), u64{main} | (u64{bools} << 32));
    for (std::size_t i = 0; i < uniforms_read.size(); i++) {
        if (uniforms_read[i].first == key) {
            last_int_uniforms_read = int_uniforms_read[i];
            return uniforms_read[i].second;
        }
    }
    // An indexed read picks from a table (the bones of a skinned model). How far into it is
    // not known here, and what lies beyond a model's own bones is what other models left
    // there: tables are not compared.
    UniformSet set{};
    bool indexed = false;
    u32 ints = 0;
    if (!WalkUniformsRead(vs_setup.GetProgramCode(), main, bools, true, set, indexed, ints) &&
        !WalkUniformsRead(vs_setup.GetProgramCode(), main, bools, false, set, indexed, ints)) {
        // (Not gone through to the end: every int uniform may count a loop)
        ints = 0xF;
    }
    if (uniforms_read.size() >= 256) {
        uniforms_read.clear();
        int_uniforms_read.clear();
    }
    int_uniforms_read.push_back(static_cast<u8>(ints));
    last_int_uniforms_read = static_cast<u8>(ints);
    return uniforms_read.emplace_back(key, set).second;
}

u32 PicaCore::IntUniformsRead() {
    FloatUniformsRead();
    return last_int_uniforms_read;
}

namespace {

/// What a value in a shader register depends on: which float uniforms, and whether the
/// vertex's own data
struct Taint {
    static constexpr u64 VERTEX = u64{1} << 63;
    u64 low{};
    /// Uniforms 64 to 95 in the low bits, the vertex in the top one
    u64 high{};

    static Taint Uniform(u32 index) {
        Taint taint;
        (index < 64 ? taint.low : taint.high) = u64{1} << (index % 64);
        return taint;
    }
    static Taint Vertex() {
        Taint taint;
        taint.high = VERTEX;
        return taint;
    }
    bool OfVertex() const {
        return (high & VERTEX) != 0;
    }
    Taint& operator|=(const Taint& other) {
        low |= other.low;
        high |= other.high;
        return *this;
    }
    friend Taint operator|(Taint a, const Taint& b) {
        return a |= b;
    }
};
using Taint4 = std::array<Taint, 4>;

/// What every register of a vertex shader depends on at one point of its run
struct TaintState {
    std::array<Taint4, 16> temporary{};
    std::array<Taint4, 16> output{};
    std::array<Taint, 2> condition{};
    std::array<Taint, 2> address{};

    /// Either this or the other: a register depends on what it depends on in one of them
    void Join(const TaintState& other) {
        for (std::size_t reg = 0; reg < temporary.size(); reg++) {
            for (std::size_t i = 0; i < 4; i++) {
                temporary[reg][i] |= other.temporary[reg][i];
                output[reg][i] |= other.output[reg][i];
            }
        }
        for (std::size_t i = 0; i < 2; i++) {
            condition[i] |= other.condition[i];
            address[i] |= other.address[i];
        }
    }
};

} // Anonymous namespace

const PicaCore::UniformsThatMatter* PicaCore::FloatUniformsThatMatter() {
    using nihstro::Instruction;
    using nihstro::OpCode;
    using nihstro::RegisterType;
    using nihstro::SourceRegister;
    using nihstro::SwizzlePattern;
    using Record = Shader::DebugDataRecord;

    const u32 main = regs.internal.vs.main_offset;
    const auto& uniforms = vs_setup.uniforms;
    u32 bools = 0;
    for (u32 i = 0; i < uniforms.b.size(); i++) {
        bools |= (uniforms.b[i] ? 1u : 0u) << i;
    }
    // The program, where it begins, and what else decides its way besides float uniforms
    // (and what decides which of its outputs the fragments are made of, see the end)
    const u64 key = Common::HashCombine(
        RunnableHash(vs_setup, main), u64{main} | (u64{bools} << 32),
        Common::ComputeHash64(&uniforms.i, sizeof(uniforms.i)), u64{regs.internal.vs.output_mask},
        Common::ComputeHash64(&regs.internal.reg_array[0x4F], 8 * sizeof(u32)),
        u64{regs.internal.reg_array[0x80]} | (u64{regs.internal.lighting.disable} << 32));
    const auto values_of = [&](const UniformSet& set) {
        u64 hash = 0;
        for (u32 i = 0; i < uniforms.f.size(); i++) {
            if ((set[i / 64] >> (i % 64) & 1) != 0) {
                hash = Common::HashCombine(
                    hash, Common::ComputeHash64(&uniforms.f[i], sizeof(uniforms.f[i])));
            }
        }
        return hash;
    };
    // A program has a result for each set of values of the uniforms its way depends on (a
    // few: what a game has differ from model to model). Most results of one program go by
    // the same uniforms, so their values are hashed once.
    {
        const UniformSet* hashed = nullptr;
        u64 hash = 0;
        for (const UniformsThatMatter& entry : uniforms_that_matter) {
            if (entry.key != key) {
                continue;
            }
            if (hashed == nullptr || *hashed != entry.control) {
                hashed = &entry.control;
                hash = values_of(entry.control);
            }
            if (entry.control_values == hash) {
                return entry.known ? &entry : nullptr;
            }
        }
    }

    // One run of the program, on a vertex of nothing but zeroes, with every instruction it
    // came by noted. What each register depends on is then followed along that run.
    //
    // A branch that depends only on uniforms goes the same way for every vertex, and for
    // other values of the other uniforms: those it depends on are kept with what they held
    // and count among those that matter. A branch that depends on the vertex goes the other
    // way for other vertices: the side this run did not take is gone through as well, if it
    // is plain arithmetic, and where the two sides meet a register depends on what it
    // depends on in either. Anything else that depends on the vertex, and nothing is told.
    //
    // A product with a uniform that holds zero is zero whatever the other factor is (on the
    // console also for an infinite one; not for one that is not a number, which a shader
    // gets from nothing a game gives it), and so depends on that uniform being zero and on
    // nothing else. That is how a game switches a part of its shader off: New Super Mario
    // Bros. 2 moves every vertex sideways for its eye by a term that ends in a product with
    // the depth of the 3D effect, and with that at nothing the uniform the term begins with
    // is not even set for the left eye.
    //
    // A table read at a place the vertex picks (the bones of a skinned model) is not
    // followed into, as in FloatUniformsRead.
    few_vertices_engine->SetupBatch(vs_setup, main);
    AttributeBuffer nothing;
    nothing.fill(Common::Vec4<f24>::AssignToAll(f24::Zero()));
    const auto trace = static_cast<const Shader::InterpreterEngine&>(*few_vertices_engine)
                           .ProduceDebugInfo(vs_setup, nothing, regs.internal.vs);
    const auto& code = vs_setup.GetProgramCode();
    const auto& swizzles = vs_setup.GetSwizzleData();

    TaintState state;
    std::array<s32, 2> address_value{};
    Common::Vec4<u8> loop{};
    // The uniforms that pin the way this run went and what it found (the branches that depend
    // on uniforms alone, the factors that are zero, where tables are read): with other values
    // in them another run has to be followed. And those a branch depends on together with
    // the vertex: both of its sides are followed, so they pin nothing, but which side a
    // vertex takes depends on them.
    Taint control;
    Taint influence;
    // What a reciprocal is taken of: there the sign of a zero is the sign of an infinity
    Taint reciprocal;
    bool known = true;
    // While the side of a branch that the run did not take is gone through: an address
    // register that is set there holds a value this run does not have. That is no matter
    // where the vertex picks it (what is read through it is a table that is not followed
    // into); anything else read through it cannot be told.
    bool other_side = false;
    std::array<bool, 2> address_unknown{};

    struct Source {
        Taint4 taints{};
        /// A float uniform read at its own place, and which
        bool uniform{};
        u32 index{};
    };
    const auto is_zero = [&](const Source& from, u32 component) {
        return from.uniform && uniforms.f[from.index][component].ToFloat32() == 0.f;
    };
    // What one arithmetic instruction makes of what the registers depend on
    const auto apply = [&](const Instruction& instr, TaintState& on) {
        const auto source = [&](const SourceRegister& reg, u32 address_index) {
            Source from;
            const u32 index = static_cast<u32>(reg.GetIndex());
            switch (reg.GetRegisterType()) {
            case RegisterType::Input:
                from.taints.fill(Taint::Vertex());
                break;
            case RegisterType::Temporary:
                from.taints = on.temporary[index % on.temporary.size()];
                break;
            case RegisterType::FloatUniform: {
                Taint whole;
                if (address_index == 0) {
                    if (index < 96) {
                        whole = Taint::Uniform(index);
                        from.uniform = true;
                        from.index = index;
                    }
                } else if (address_index == 3) {
                    // By the loop's counter: one of the registers the loop goes through
                    for (u32 turn = 0; turn <= loop.x; turn++) {
                        s32 offset = static_cast<s32>(loop.y) + static_cast<s32>(turn * loop.z);
                        if (offset > 127) {
                            offset = 0;
                        }
                        const u32 at = (index + static_cast<u32>(offset)) & 0x7F;
                        if (at < 96) {
                            whole |= Taint::Uniform(at);
                        }
                    }
                } else if (!on.address[address_index - 1].OfVertex()) {
                    if (address_unknown[address_index - 1]) {
                        known = false;
                    }
                    s32 offset = address_value[address_index - 1];
                    if (offset < -128 || offset > 127) {
                        offset = 0;
                    }
                    const u32 at = (index + static_cast<u32>(offset)) & 0x7F;
                    if (at < 96) {
                        whole = Taint::Uniform(at);
                    }
                    // (Where it reads depends on what the address was worked out from)
                    whole |= on.address[address_index - 1];
                    control |= on.address[address_index - 1];
                }
                from.taints.fill(whole);
                break;
            }
            default:
                break;
            }
            return from;
        };
        const auto destination = [&](const nihstro::DestRegister& reg) -> Taint4* {
            if (reg < 0x10) {
                return &on.output[reg.GetIndex() % on.output.size()];
            }
            if (reg < 0x20) {
                return &on.temporary[reg.GetIndex() % on.temporary.size()];
            }
            return nullptr;
        };
        const OpCode opcode = instr.opcode.Value();
        if (opcode.GetInfo().type == OpCode::Type::MultiplyAdd) {
            const SwizzlePattern swizzle = {swizzles[instr.mad.operand_desc_id]};
            const bool inverted = opcode.EffectiveOpCode() == OpCode::Id::MADI;
            const Source s1 = source(instr.mad.GetSrc1(inverted), 0);
            const Source s2 = source(instr.mad.GetSrc2(inverted),
                                     inverted ? 0 : instr.mad.address_register_index);
            const Source s3 = source(instr.mad.GetSrc3(inverted),
                                     inverted ? instr.mad.address_register_index : 0);
            const std::array<u32, 4> pick1 = {static_cast<u32>(swizzle.src1_selector_0.Value()),
                                              static_cast<u32>(swizzle.src1_selector_1.Value()),
                                              static_cast<u32>(swizzle.src1_selector_2.Value()),
                                              static_cast<u32>(swizzle.src1_selector_3.Value())};
            const std::array<u32, 4> pick2 = {static_cast<u32>(swizzle.src2_selector_0.Value()),
                                              static_cast<u32>(swizzle.src2_selector_1.Value()),
                                              static_cast<u32>(swizzle.src2_selector_2.Value()),
                                              static_cast<u32>(swizzle.src2_selector_3.Value())};
            const std::array<u32, 4> pick3 = {static_cast<u32>(swizzle.src3_selector_0.Value()),
                                              static_cast<u32>(swizzle.src3_selector_1.Value()),
                                              static_cast<u32>(swizzle.src3_selector_2.Value()),
                                              static_cast<u32>(swizzle.src3_selector_3.Value())};
            if (Taint4* const into = destination(instr.mad.dest.Value())) {
                for (u32 i = 0; i < 4; i++) {
                    if (!swizzle.DestComponentEnabled(i)) {
                        continue;
                    }
                    Taint product = s1.taints[pick1[i]] | s2.taints[pick2[i]];
                    for (const auto& [factor, component] :
                         {std::pair{&s1, pick1[i]}, std::pair{&s2, pick2[i]}}) {
                        if (is_zero(*factor, component)) {
                            product = Taint::Uniform(factor->index);
                            control |= product;
                        }
                    }
                    (*into)[i] = product | s3.taints[pick3[i]];
                }
            }
            return;
        }
        const SwizzlePattern swizzle = {swizzles[instr.common.operand_desc_id]};
        const bool inverted = (opcode.GetInfo().subtype & OpCode::Info::SrcInversed) != 0;
        const Source s1 = source(instr.common.GetSrc1(inverted),
                                 inverted ? 0 : instr.common.address_register_index);
        const Source s2 = source(instr.common.GetSrc2(inverted),
                                 inverted ? instr.common.address_register_index : 0);
        const std::array<u32, 4> pick1 = {static_cast<u32>(swizzle.src1_selector_0.Value()),
                                          static_cast<u32>(swizzle.src1_selector_1.Value()),
                                          static_cast<u32>(swizzle.src1_selector_2.Value()),
                                          static_cast<u32>(swizzle.src1_selector_3.Value())};
        const std::array<u32, 4> pick2 = {static_cast<u32>(swizzle.src2_selector_0.Value()),
                                          static_cast<u32>(swizzle.src2_selector_1.Value()),
                                          static_cast<u32>(swizzle.src2_selector_2.Value()),
                                          static_cast<u32>(swizzle.src2_selector_3.Value())};
        Taint4 a{};
        Taint4 b{};
        for (u32 i = 0; i < 4; i++) {
            a[i] = s1.taints[pick1[i]];
            b[i] = s2.taints[pick2[i]];
        }
        Taint4 result{};
        switch (opcode.EffectiveOpCode()) {
        case OpCode::Id::CMP:
            on.condition[0] = a[0] | b[0];
            on.condition[1] = a[1] | b[1];
            return;
        case OpCode::Id::MOVA:
            for (u32 i = 0; i < 2; i++) {
                if (swizzle.DestComponentEnabled(i)) {
                    on.address[i] = a[i];
                    address_unknown[i] = other_side;
                }
            }
            return;
        case OpCode::Id::MUL:
            for (u32 i = 0; i < 4; i++) {
                result[i] = a[i] | b[i];
                for (const auto& [factor, component] :
                     {std::pair{&s1, pick1[i]}, std::pair{&s2, pick2[i]}}) {
                    if (is_zero(*factor, component)) {
                        result[i] = Taint::Uniform(factor->index);
                        control |= result[i];
                    }
                }
            }
            break;
        case OpCode::Id::ADD:
        case OpCode::Id::MAX:
        case OpCode::Id::MIN:
        case OpCode::Id::SGE:
        case OpCode::Id::SGEI:
        case OpCode::Id::SLT:
        case OpCode::Id::SLTI:
            for (u32 i = 0; i < 4; i++) {
                result[i] = a[i] | b[i];
            }
            break;
        case OpCode::Id::MOV:
        case OpCode::Id::FLR:
            result = a;
            break;
        case OpCode::Id::RCP:
        case OpCode::Id::RSQ:
            reciprocal |= a[0];
            result.fill(a[0]);
            break;
        case OpCode::Id::EX2:
        case OpCode::Id::LG2:
            result.fill(a[0]);
            break;
        case OpCode::Id::DP3:
            result.fill(a[0] | a[1] | a[2] | b[0] | b[1] | b[2]);
            break;
        default:
            // DP4, DPH and whatever else: by all of both
            result.fill(a[0] | a[1] | a[2] | a[3] | b[0] | b[1] | b[2] | b[3]);
            break;
        }
        if (Taint4* const into = destination(instr.common.dest.Value())) {
            for (u32 i = 0; i < 4; i++) {
                if (swizzle.DestComponentEnabled(i)) {
                    (*into)[i] = result[i];
                }
            }
        }
    };
    const auto is_arithmetic = [](const Instruction& instr) {
        const auto type = instr.opcode.Value().GetInfo().type;
        return type == OpCode::Type::Arithmetic || type == OpCode::Type::MultiplyAdd;
    };

    // Where the two sides of a branch that depends on the vertex meet again, and what the
    // registers depend on if the side this run did not take is taken
    struct Meeting {
        u32 at;
        TaintState other;
    };
    std::vector<Meeting> meetings;

    for (const Record& record : trace.records) {
        if (!known) {
            break;
        }
        if ((record.mask & Record::CUR_INSTR) == 0 || record.instruction_offset >= code.size()) {
            continue;
        }
        const u32 pc = record.instruction_offset;
        std::erase_if(meetings, [&](const Meeting& meeting) {
            if (meeting.at != pc) {
                return false;
            }
            state.Join(meeting.other);
            return true;
        });
        Instruction instr{};
        instr.hex = code[pc];
        const OpCode opcode = instr.opcode.Value();
        if (is_arithmetic(instr)) {
            apply(instr, state);
            if (opcode.EffectiveOpCode() == OpCode::Id::MOVA &&
                (record.mask & Record::ADDR_REG_OUT) != 0) {
                address_value = {record.address_registers[0], record.address_registers[1]};
            }
            continue;
        }
        switch (opcode.EffectiveOpCode()) {
        case OpCode::Id::IFC:
        case OpCode::Id::JMPC:
        case OpCode::Id::CALLC:
        case OpCode::Id::BREAKC: {
            using Op = Instruction::FlowControlType::Op;
            const auto& flow = instr.flow_control;
            const Taint by = flow.op == Op::JustX   ? state.condition[0]
                             : flow.op == Op::JustY ? state.condition[1]
                                                    : state.condition[0] | state.condition[1];
            if (!by.OfVertex()) {
                control |= by;
                break;
            }
            influence |= by;
            if ((record.mask & Record::COND_CMP_IN) == 0) {
                known = false;
                break;
            }
            const bool x = flow.refx.Value() == record.cond_cmp[0];
            const bool y = flow.refy.Value() == record.cond_cmp[1];
            const bool taken = flow.op == Op::Or      ? x || y
                               : flow.op == Op::And   ? x && y
                               : flow.op == Op::JustX ? x
                                                      : y;
            const u32 dest = flow.dest_offset;
            const u32 count = flow.num_instructions;
            // The side that was not run, from and up to, and where the run goes on after
            u32 from = 0;
            u32 to = 0;
            u32 meet = 0;
            switch (opcode.EffectiveOpCode()) {
            case OpCode::Id::IFC:
                meet = dest + count;
                from = taken ? dest : pc + 1;
                to = taken ? dest + count : dest;
                break;
            case OpCode::Id::JMPC:
                known = dest > pc;
                meet = dest;
                from = pc + 1;
                to = taken ? dest : pc + 1;
                break;
            case OpCode::Id::CALLC:
                meet = pc + 1;
                from = dest;
                to = taken ? dest : dest + count;
                break;
            default:
                known = false;
                break;
            }
            if (!known || to > code.size()) {
                known = false;
                break;
            }
            Meeting meeting{meet, state};
            other_side = true;
            for (u32 at = from; at < to && known; at++) {
                Instruction there{};
                there.hex = code[at];
                if (there.opcode.Value().EffectiveOpCode() == OpCode::Id::NOP) {
                    continue;
                }
                if (!is_arithmetic(there)) {
                    known = false;
                    break;
                }
                apply(there, meeting.other);
            }
            other_side = false;
            // (Where the sides meet the registers may hold either side's addresses: one that
            // was set on the other side stays unknown for what follows, unless the vertex
            // picks it)
            meetings.push_back(std::move(meeting));
            break;
        }
        case OpCode::Id::LOOP:
            if ((record.mask & Record::LOOP_INT_IN) != 0) {
                loop = record.loop_int;
            }
            break;
        default:
            break;
        }
    }
    // (The program ended before two sides met)
    for (const Meeting& meeting : meetings) {
        state.Join(meeting.other);
    }

    // What matters of what the program puts out is what the fragments are made of. A program
    // made for many kinds of draw puts out texture coordinates for three textures and what
    // lighting needs, from uniforms the game sets only for a draw that has those textures or
    // is lit: the output map says what each component is, and the registers which of them a
    // fragment of this draw is given.
    const auto& config = regs.internal.texturing.main_config;
    const bool lit = !regs.internal.lighting.disable;
    const bool procedural = config.texture3_enable != 0;
    const std::array<bool, 3> coordinates = {
        config.texture0_enable != 0 || (procedural && config.texture3_coordinates == 0),
        config.texture1_enable != 0 ||
            (config.texture2_enable != 0 && config.texture2_use_coord1 != 0) ||
            (procedural && config.texture3_coordinates == 1),
        (config.texture2_enable != 0 && config.texture2_use_coord1 == 0) ||
            (procedural && config.texture3_coordinates == 2),
    };
    const auto fragments_use = [&](u32 meaning) {
        using Semantic = RasterizerRegs::VSOutputAttributes::Semantic;
        switch (meaning) {
        case Semantic::QUATERNION_X:
        case Semantic::QUATERNION_Y:
        case Semantic::QUATERNION_Z:
        case Semantic::QUATERNION_W:
        case Semantic::VIEW_X:
        case Semantic::VIEW_Y:
        case Semantic::VIEW_Z:
            return lit;
        case Semantic::TEXCOORD0_U:
        case Semantic::TEXCOORD0_V:
        case Semantic::TEXCOORD0_W:
            return coordinates[0];
        case Semantic::TEXCOORD1_U:
        case Semantic::TEXCOORD1_V:
            return coordinates[1];
        case Semantic::TEXCOORD2_U:
        case Semantic::TEXCOORD2_V:
            return coordinates[2];
        default:
            // Position and colour, and whatever is not known here; a component that is
            // mapped to nothing goes nowhere
            return meaning <= Semantic::TEXCOORD2_V;
        }
    };
    Taint matter = control | influence;
    const u32 outputs_on = regs.internal.vs.output_mask;
    const u32 mapped = std::min<u32>(regs.internal.rasterizer.vs_output_total, 7);
    u32 slot = 0;
    for (u32 reg = 0; reg < state.output.size(); reg++) {
        if ((outputs_on >> reg & 1) == 0) {
            continue;
        }
        // (The outputs that are switched on are taken in their order by the map's entries)
        if (slot < mapped) {
            const auto& map = regs.internal.rasterizer.vs_output_attributes[slot];
            const std::array<u32, 4> meanings = {map.map_x, map.map_y, map.map_z, map.map_w};
            for (u32 i = 0; i < 4; i++) {
                if (fragments_use(meanings[i])) {
                    matter |= state.output[reg][i];
                }
            }
        }
        slot++;
    }
    if (uniforms_that_matter.size() >= 512) {
        uniforms_that_matter.clear();
    }
    UniformsThatMatter& entry = uniforms_that_matter.emplace_back();
    entry.key = key;
    entry.control = {control.low, control.high & ~Taint::VERTEX};
    entry.control_values = values_of(entry.control);
    entry.known = known;
    entry.matter = {matter.low, matter.high & ~Taint::VERTEX};
    entry.zero_sign = {reciprocal.low, reciprocal.high & ~Taint::VERTEX};

    // What was found, for whoever asks why two draws did not compare alike
    static std::atomic<u32> told{};
    if ((Common::TraceMarkers::Experiments3() & Common::TraceMarkers::ExplainScenePasses) != 0 &&
        told.fetch_add(1, std::memory_order_relaxed) < 40) {
        const auto list = [](Taint taint) {
            std::string text;
            for (u32 i = 0; i < 96; i++) {
                if (((i < 64 ? taint.low : taint.high) >> (i % 64) & 1) != 0) {
                    text += fmt::format("{}{}", text.empty() ? "" : " ", i);
                }
            }
            return (text.empty() ? std::string{"none"} : text) +
                   (taint.OfVertex() ? " and the vertex" : "");
        };
        std::string by_output;
        for (u32 reg = 0; reg < state.output.size(); reg++) {
            if ((outputs_on >> reg & 1) == 0) {
                continue;
            }
            Taint all;
            for (const Taint& taint : state.output[reg]) {
                all |= taint;
            }
            by_output += fmt::format("; o{} by {}", reg, list(all));
        }
        // The run itself, once for each program and set of bool uniforms: place, instruction
        // and operand pattern of each instruction it came by, to be read with a disassembler
        static std::array<u64, 8> runs_told{};
        static std::atomic<u32> runs{};
        const u64 run_key =
            Common::HashCombine(vs_setup.GetProgramCodeHash(), u64{main}, u64{bools});
        if (std::ranges::find(runs_told, run_key) == runs_told.end() && runs.load() < 8) {
            runs_told[runs.fetch_add(1) % runs_told.size()] = run_key;
            std::string words;
            for (const Record& record : trace.records) {
                if ((record.mask & Record::CUR_INSTR) == 0 ||
                    record.instruction_offset >= code.size()) {
                    continue;
                }
                const u32 word = code[record.instruction_offset];
                const u32 pattern = (word >> 26) >= 0x30 ? word & 0x1F : word & 0x7F;
                words += fmt::format(" {:03X}:{:08X}:{:08X}", record.instruction_offset, word,
                                     swizzles[pattern]);
            }
            LOG_INFO(HW_GPU, "Vertex shader {:016X} from {:X}, bool uniforms {:04X}, its run:{}",
                     vs_setup.GetProgramCodeHash(), main, bools, words);
        }
        const UniformSet& read = FloatUniformsRead();
        LOG_INFO(HW_GPU,
                 "Vertex shader {:016X} from {:X}, bool uniforms {:04X}, traced over {} "
                 "instructions: {}; its way and what it multiplies by nothing go by uniforms "
                 "{}{}; in all {} of the {} uniforms it reads matter",
                 vs_setup.GetProgramCodeHash(), main, bools, trace.records.size(),
                 known ? "followed to its end"
                       : "not followed, it depends on the vertex where "
                         "that cannot be gone into: nothing told",
                 list(control), by_output,
                 std::popcount(entry.matter[0]) + std::popcount(entry.matter[1]),
                 std::popcount(read[0]) + std::popcount(read[1]));
    }
    return known ? &entry : nullptr;
}

const PicaCore::UniformSet& PicaCore::FloatUniformsCompared() {
    if ((Common::TraceMarkers::Experiments3() & Common::TraceMarkers::AllUniformsRead) == 0) {
        if (const UniformsThatMatter* const found = FloatUniformsThatMatter()) {
            return found->matter;
        }
    }
    return FloatUniformsRead();
}

const PicaCore::UniformSet& PicaCore::FloatUniformsZeroSign() {
    static constexpr UniformSet ALL{~u64{0}, ~u64{0}};
    if ((Common::TraceMarkers::Experiments3() & Common::TraceMarkers::AllUniformsRead) == 0) {
        if (const UniformsThatMatter* const found = FloatUniformsThatMatter()) {
            return found->zero_sign;
        }
    }
    return ALL;
}

namespace {

/// The clip axis along which a perspective projection among the float uniforms squeezes the
/// picture for a wider screen, or -1 with none there. Looked for: four uniforms in a row, as
/// the rows of a matrix, of which the last is (0, 0, 1 or -1, 0) and the first two hold one
/// scale term each, on x and y, in the console's 5:3. The smaller term is the one for the
/// picture's horizontal; its row is the clip axis. (The top screen is turned by a quarter, so
/// that is mostly y; a target a game draws upright has it on x.) Projections for shadows and
/// the like are not 5:3 and are left alone by that.
s8 FindProjectionAxis(const Uniforms& uniforms, const std::array<f32, 4>& ratios) {
    for (std::size_t base = 0; base + 3 < uniforms.f.size(); base++) {
        const auto& last = uniforms.f[base + 3];
        if (last.x.ToFloat32() != 0.f || last.y.ToFloat32() != 0.f ||
            std::abs(std::abs(last.z.ToFloat32()) - 1.f) > 1e-3f || last.w.ToFloat32() != 0.f) {
            continue;
        }
        const f32 first_x = uniforms.f[base].x.ToFloat32();
        const f32 first_y = uniforms.f[base].y.ToFloat32();
        const f32 second_x = uniforms.f[base + 1].x.ToFloat32();
        const f32 second_y = uniforms.f[base + 1].y.ToFloat32();
        const bool turned = first_x == 0.f && first_y != 0.f && second_x != 0.f && second_y == 0.f;
        const bool upright = first_x != 0.f && first_y == 0.f && second_x == 0.f && second_y != 0.f;
        if (!turned && !upright) {
            continue;
        }
        const f32 one = std::abs(turned ? first_y : first_x);
        const f32 other = std::abs(turned ? second_x : second_y);
        const f32 ratio = std::max(one, other) / std::min(one, other);
        const bool known = std::ranges::any_of(ratios, [ratio](f32 wanted) {
            return wanted > 0.f && std::abs(ratio - wanted) <= 0.006f * wanted;
        });
        if (!known) {
            continue;
        }
        return one < other ? s8{0} : s8{1};
    }
    return -1;
}

/// The most vertices of a flat draw shaded here to find out whether it fills a screen
constexpr u32 FLAT_FILL_VERTICES = 64;
/// The most vertices of a flat draw onto a bottom screen as laid out shaded here to find out
/// where it is: a line of text, a button with its label
constexpr u32 FLAT_PLACE_VERTICES = 256;

/// What the host's vertex stage does to a vertex's clip coordinates (ApplyWide in the
/// generated shaders), for the tests made here of where a draw's vertices end up
void WidenShaded(const PicaCore::WideScales& scales, OutputVertex& vertex) {
    if (scales == PicaCore::WideScales{}) {
        return;
    }
    if (std::abs(vertex.pos.w.ToFloat32() - 1.f) < 0.0001f) {
        vertex.pos.x =
            f24::FromFloat32(vertex.pos.x.ToFloat32() * scales.flat_x + scales.offset_x);
        vertex.pos.y =
            f24::FromFloat32(vertex.pos.y.ToFloat32() * scales.flat + scales.offset_y);
    } else {
        vertex.pos.x = f24::FromFloat32(vertex.pos.x.ToFloat32() * scales.x);
        vertex.pos.y = f24::FromFloat32(vertex.pos.y.ToFloat32() * scales.y);
    }
}

} // Anonymous namespace

bool PicaCore::TakesGpuPicture() {
    const auto textures = regs.internal.texturing.GetTextures();
    return std::ranges::any_of(textures, [this](const auto& texture) {
        using Format = TexturingRegs::TextureFormat;
        if (!texture.enabled || texture.format >= Format::ETC1) {
            return false;
        }
        const u32 size = texture.config.width * texture.config.height *
                         TexturingRegs::NibblesPerPixel(texture.format) / 2;
        return size != 0 && this->rasterizer->HoldsNewer(texture.config.GetPhysicalAddress(), size);
    });
}

PicaCore::WideScales PicaCore::DecideBottomScales(bool is_indexed, bool turned, f32 across,
                                                  f32 upright) {
    WideScales scales;
    // With perspective: the bottom screen's own projection, the console's 4:3, squeezed along
    // the picture's horizontal by across and along its vertical by upright. On a display taller
    // than 4:3 the scene shows more above and below; on a wider one, more to the sides.
    if (bottom_epoch_seen != vs_setup.uniforms_epoch) {
        bottom_epoch_seen = vs_setup.uniforms_epoch;
        static constexpr std::array<f32, 4> BOTTOM_RATIOS{4.f / 3.f, 0.f, 0.f, 0.f};
        bottom_axis = FindProjectionAxis(vs_setup.uniforms, BOTTOM_RATIOS);
    }
    if (bottom_axis == 0) {
        scales.x = across;
        scales.y = upright;
    } else if (bottom_axis == 1) {
        scales.x = upright;
        scales.y = across;
    }

    // Without: what the game draws flat onto the whole screen (its map, buttons, menus) keeps
    // its proportions about the middle, as the top screen's HUD does for 16:9. The buffer lies on
    // its side as the console's do: the screen's vertical along x, its horizontal along y.
    const auto& rasterizer = regs.internal.rasterizer;
    if (!wide_keeps_flat_shape || rasterizer.viewport_corner.x != 0 ||
        rasterizer.viewport_corner.y != 0) {
        return scales;
    }
    // A small draw over the whole screen, both ways, is a background, a fade, an effect laid over
    // the picture, and goes on filling it. Not one that only reaches from edge to edge one way:
    // a column of a list (the places of a race, beside the racers' faces) is a part of the screen
    // like the rest, and left whole it no longer lined up with what is squeezed beside it. Nor,
    // unlike the top screen's, one only for taking a picture the GPU made: the racers' and Miis'
    // faces are drawn into pictures first, and left whole they sat apart from their names.
    const f32 anchor = bottom_anchor.load(std::memory_order_relaxed);
    const bool as_laid_out = anchor < 0.f;
    DrawBox box{};
    bool boxed = false;
    if (const u32 limit = as_laid_out ? FLAT_PLACE_VERTICES : FLAT_FILL_VERTICES;
        regs.internal.pipeline.num_vertices <= limit) {
        const WideScales before = std::exchange(wide_scales, WideScales{});
        boxed = SmallDrawBox(is_indexed, box, limit);
        wide_scales = before;
        if (boxed && box.left <= -0.98f && box.right >= 0.98f && box.bottom <= -0.98f &&
            box.top >= 0.98f) {
            return scales;
        }
    }
    // The screen's vertical is x in a turned buffer, y in an upright one; its top is +1 along
    // it (as the console's tilted projections have it: citro3d's Mtx_OrthoTilt)
    const f32 low = turned ? box.left : box.bottom;
    const f32 high = turned ? box.right : box.top;
    f32 vertical = upright;
    f32 offset = 0.f;
    if (as_laid_out) {
        // Each thing drawn keeps its place on the taller screen, its middle where the game put
        // it, and only its shape is kept from stretching: what is at the top stays at the top,
        // what is at the bottom (a back button) at the bottom, and a row of a list beside the
        // rest of it. A vertex goes to v * u + (1 - v) * c, c the middle of its draw. What
        // reaches from the top to the bottom (a column of a list) is stretched with the screen,
        // lining up with what is beside it; what is too large to be looked at, about the middle.
        // (EmuWindow::TouchPressed maps a touch straight through: everything is where it was.)
        if (boxed && high - low >= 1.9f) {
            vertical = 1.f;
        } else if (boxed && high > low) {
            offset = (1.f - upright) * 0.5f * (low + high);
        }
    } else {
        // Kept at the top or bottom instead of about the middle, all of it together so that it
        // still lines up: v * u + top * (1 - v), top +1 kept at the top, 0 about the middle, -1
        // at the bottom (EmuWindow::TouchPressed maps a touch back the same way)
        offset = (1.f - 2.f * anchor) * (1.f - upright);
    }
    scales.flat_x = turned ? vertical : across;
    scales.flat = turned ? across : vertical;
    if (turned) {
        scales.offset_x = offset;
    } else {
        scales.offset_y = offset;
    }
    return scales;
}

PicaCore::WideScales PicaCore::DecideWideScales(bool is_indexed) {
    WideScales scales;
    const f32 factor = wide_factor.load(std::memory_order_relaxed);
    const f32 across = bottom_across.load(std::memory_order_relaxed);
    const f32 upright = bottom_upright.load(std::memory_order_relaxed);
    const bool bottom_reshaped = across != 1.f || upright != 1.f;
    draws_wide = (factor != 1.f || bottom_reshaped) && wide_enabled;
    if (!draws_wide) {
        return scales;
    }

    // Nothing onto the bottom screen (a viewport of its size, either way round) from the top
    // screen's shape: it is shown in its own, only the top screen is wider. A game can leave its
    // scene's projection among the uniforms while it draws the bottom screen with a camera of its
    // own: The Legend of Zelda: A Link Between Worlds draws its bottom screen's menus with
    // perspective (4:3) while the scene's 5:3 stays where it was, and squeezed with it they lost
    // 10 pixels at each side. A bottom screen filling a display of another shape has its own.
    const auto& rasterizer = regs.internal.rasterizer;
    const f32 half_width = f24::FromRaw(rasterizer.viewport_size_x).ToFloat32();
    const f32 half_height = f24::FromRaw(rasterizer.viewport_size_y).ToFloat32();
    if ((half_width == 120.f && half_height == 160.f) ||
        (half_width == 160.f && half_height == 120.f)) {
        if (bottom_reshaped) {
            return DecideBottomScales(is_indexed, half_width == 120.f, across, upright);
        }
#ifdef CITRA_ENABLE_TRACE_MARKERS
        wide_counts[4]++;
#endif
        return scales;
    }
    if (factor == 1.f) {
        return scales;
    }

    if (wide_epoch_seen != vs_setup.uniforms_epoch) {
        wide_epoch_seen = vs_setup.uniforms_epoch;
        wide_axis = FindProjectionAxis(vs_setup.uniforms, wide_ratios);
    }
    if (wide_axis == 0) {
        scales.x = factor;
    } else if (wide_axis == 1) {
        scales.y = factor;
    }

    const bool whole_top_screen = half_width == 120.f && half_height == 200.f &&
                                  rasterizer.viewport_corner.x == 0 &&
                                  rasterizer.viewport_corner.y == 0;
    if (wide_hud_by_depth && wide_keeps_flat_shape && whole_top_screen) {
        const auto& merger = regs.internal.framebuffer.output_merger;
        const bool depth_tested = merger.depth_test_enable &&
                                  merger.depth_test_func != FramebufferRegs::CompareFunc::Always;
        if (!depth_tested) {
            // The HUD or a menu: squeezed across about the middle, with perspective or without
            // (across is y in the turned buffer), unless it fills the screen from side to side
            WideScales hud;
            hud.y = factor;
            hud.flat = factor;
            if (regs.internal.pipeline.num_vertices <= FLAT_FILL_VERTICES) {
                DrawBox box;
                const WideScales before = std::exchange(wide_scales, WideScales{});
                const bool boxed = SmallDrawBox(is_indexed, box, FLAT_FILL_VERTICES);
                wide_scales = before;
                if (boxed && box.bottom <= -0.98f && box.top >= 0.98f) {
                    return WideScales{};
                }
            }
            return hud;
        }
    }
    if (wide_keeps_flat_shape && whole_top_screen) {
        scales.flat = factor;
        // A draw that takes a picture the GPU made works on the screen's picture: a blur, a
        // glow, the scene laid over again with them. Its places are the picture's. Fire Emblem:
        // Awakening's cutscenes copy the scene out, draw smaller copies of it into a corner of
        // the screen's buffer, copy those out, and lay the scene and its blur over the whole
        // screen; squeezed, the copies were taken from the wrong places (the blur came in
        // bands) and the last draw left the screen's sides unblurred. The HUD's pictures are
        // the game's own.
        if (wide_gpu_pictures_whole && TakesGpuPicture()) {
            scales.flat = 1.f;
            wide_counts[5]++;
        }
        // A small draw may be the kind that fills the screen from side to side: a fade, a
        // flash, a film, a title's picture. (Also asked of one while the game's projection is
        // among the uniforms: games leave it there while they draw flat.) Up to FLAT_FILL_VERTICES:
        // a picture drawn in pieces (Mario Kart 7's title) is one too, and squeezed it left the
        // screen's sides showing what was drawn there before, the bottom screen's picture.
        else if (regs.internal.pipeline.num_vertices <= FLAT_FILL_VERTICES) {
            DrawBox box;
            const WideScales before = std::exchange(wide_scales, WideScales{});
            const bool boxed = SmallDrawBox(is_indexed, box, FLAT_FILL_VERTICES);
            wide_scales = before;
            if (boxed && box.bottom <= -0.98f && box.top >= 0.98f) {
                scales.flat = 1.f;
                wide_counts[3]++;
            }
        }
    }
#ifdef CITRA_ENABLE_TRACE_MARKERS
    wide_counts[1] += wide_axis >= 0;
    wide_counts[2] += scales.flat != 1.f;
    if (++wide_counts[0] == 16384) {
        LOG_INFO(HW_GPU,
                 "Top screen of another shape (factor {:.4f}): of the last {} draws {} carried "
                 "the game's projection and have their vertices with perspective squeezed, {} "
                 "onto the whole top screen have those without squeezed about the middle, {} "
                 "small ones are left to fill the screen from side to side, {} flat ones take a "
                 "picture the GPU made and are left as they are; besides those, {} onto the "
                 "bottom screen are left as they are",
                 factor, wide_counts[0], wide_counts[1], wide_counts[2], wide_counts[3],
                 wide_counts[5], wide_counts[4]);
        wide_counts = {};
    }
#endif
    return scales;
}

void PicaCore::LoadWidePatch(u64 program_id) {
    wide_enabled = true;
    wide_keeps_flat_shape = true;
    wide_gpu_pictures_whole = true;
    wide_hud_by_depth = false;
    wide_epoch_seen = 0;
    bottom_epoch_seen = 0;
    wide_ratios = {5.f / 3.f, 0.f, 0.f, 0.f};
    // Games whose projection is not in the console's plain 5:3
    struct KnownGame {
        u64 program_id;
        f32 ratio;
    };
    static constexpr std::array<KnownGame, 1> KNOWN_GAMES{{
        // Luigi's Mansion: Dark Moon (USA) draws its scene in two halves, one above the
        // other, each at twice the height
        {0x0004000000055F00ull, 10.f / 3.f},
    }};
    for (const KnownGame& game : KNOWN_GAMES) {
        if (game.program_id == program_id) {
            wide_ratios[1] = game.ratio;
        }
    }
    // Games that draw their menus and HUD with a perspective of their own, told from the scene
    // by its depth test (wide_hud_by_depth): Mario Kart 7 (Japan, Europe, America)
    static constexpr std::array<u64, 3> OWN_HUD_PERSPECTIVE{
        0x0004000000030600ull, 0x0004000000030700ull, 0x0004000000030800ull};
    if (std::ranges::find(OWN_HUD_PERSPECTIVE, program_id) != OWN_HUD_PERSPECTIVE.end()) {
        wide_hud_by_depth = true;
    }
    const std::string path =
        fmt::format("{}mods/{:016X}/widescreen.txt",
                    FileUtil::GetUserPath(FileUtil::UserPath::LoadDir), program_id);
    std::string text;
    if (FileUtil::ReadFileToString(true, path, text) == 0) {
        return;
    }
    // Lines of "key = value"; what follows a '#' is a comment
    std::size_t at = 0;
    while (at < text.size()) {
        std::size_t end = text.find('\n', at);
        if (end == std::string::npos) {
            end = text.size();
        }
        std::string line = text.substr(at, end - at);
        at = end + 1;
        if (const std::size_t comment = line.find('#'); comment != std::string::npos) {
            line.erase(comment);
        }
        std::string compact;
        for (const char c : line) {
            if (c != ' ' && c != '\t' && c != '\r') {
                compact += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
        }
        if (compact == "widen=off") {
            wide_enabled = false;
        } else if (compact == "hud=stretch") {
            wide_keeps_flat_shape = false;
        } else if (compact == "hud=by_depth") {
            wide_hud_by_depth = true;
        } else if (compact == "hud=by_shading") {
            wide_hud_by_depth = false;
        } else if (compact == "gpu_pictures=squeeze") {
            wide_gpu_pictures_whole = false;
        } else if (compact == "gpu_pictures=whole") {
            wide_gpu_pictures_whole = true;
        } else if (compact.starts_with("ratio=")) {
            const f32 ratio = std::strtof(compact.c_str() + 6, nullptr);
            // After the built-in ones, as many as there is room for
            for (f32& entry : wide_ratios) {
                if (ratio >= 1.f && entry == 0.f) {
                    entry = ratio;
                    break;
                }
            }
        }
    }
    LOG_INFO(HW_GPU, "{}: the scene is {}, what is drawn flat {}", path,
             wide_enabled ? "drawn for the shape the top screen is shown at" : "left as it is",
             wide_enabled && wide_keeps_flat_shape ? "keeps its proportions" : "is stretched");
}

void PicaCore::FlushSoftwareBatch() {
    if (!sw_batch_open) {
        return;
    }
    sw_batch_open = false;
    sw_batch_draws = 0;
    rasterizer->DrawTriangles();
    rasterizer->NoteDrawOverwrites(false, false);
}

static bool any_byte_match(u32 a, u32 b) {
    return ((a & 0xFF) == (b & 0xFF)) || (((a >> 8) & 0xFF) == ((b >> 8) & 0xFF)) ||
           (((a >> 16) & 0xFF) == ((b >> 16) & 0xFF)) || (((a >> 24) & 0xFF) == ((b >> 24) & 0xFF));
}

// Handle registers which our backend support batch writes.
void PicaCore::HandleSpecialRegBatch(u32 id, const u32* values, u32 count) {
    switch (id) {
    case PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[0]):
    case PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[1]):
    case PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[2]): {
        for (u32 i = 0; i < count; i++) {
            SubmitImmediate(values[i]);
        }
        break;
    }
    case PICA_REG_INDEX(gs.uniform_setup.set_value[0]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[1]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[2]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[3]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[4]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[5]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[6]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[7]): {
        gs_setup.WriteUniformFloatRegRange(regs.internal.gs, values, count);
        break;
    }
    case PICA_REG_INDEX(gs.program.set_word[0]):
    case PICA_REG_INDEX(gs.program.set_word[1]):
    case PICA_REG_INDEX(gs.program.set_word[2]):
    case PICA_REG_INDEX(gs.program.set_word[3]):
    case PICA_REG_INDEX(gs.program.set_word[4]):
    case PICA_REG_INDEX(gs.program.set_word[5]):
    case PICA_REG_INDEX(gs.program.set_word[6]):
    case PICA_REG_INDEX(gs.program.set_word[7]): {
        u32& offset = regs.internal.gs.program.offset;
        if (offset + count > 4096) {
            LOG_ERROR(HW_GPU, "Invalid GS program offset {} count {}", offset, count);
        } else {
            gs_setup.UpdateProgramCodeRange(offset, values, count);
            offset += count;
        }
        break;
    }
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[0]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[1]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[2]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[3]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[4]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[5]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[6]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[7]): {
        u32& offset = regs.internal.gs.swizzle_patterns.offset;
        if (offset + count > gs_setup.GetSwizzleData().size()) {
            LOG_ERROR(HW_GPU, "Invalid GS swizzle pattern offset {} count {}", offset, count);
        } else {
            gs_setup.UpdateSwizzleDataRange(offset, values, count);
            offset += count;
        }
        break;
    }
    case PICA_REG_INDEX(vs.uniform_setup.set_value[0]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[1]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[2]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[3]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[4]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[5]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[6]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[7]): {
#ifdef CITRA_ENABLE_TRACE_MARKERS
        // Profiling builds, in a frame dump: which constants the commands at which address set
        // (for finding the game's code that writes them)
        if (VideoCore::FrameStateDump::IsActive()) [[unlikely]] {
            VideoCore::FrameStateDump::Line(fmt::format(
                "  uniforms from c{} ({} words) set by the command at {:08X}",
                regs.internal.vs.uniform_setup.index.Value(), count,
                cmd_list.addr + cmd_list.current_index * 4));
        }
#endif
        const auto range = vs_setup.WriteUniformFloatRegRange(regs.internal.vs, values, count);
        if (range && !regs.internal.pipeline.gs_unit_exclusive_configuration &&
            regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
            for (u32 i = 0; i < range->count; ++i) {
                const u32 idx = range->first_index + i;
                gs_setup.uniforms.f[idx] = vs_setup.uniforms.f[idx];
            }
        }
        break;
    }
    case PICA_REG_INDEX(vs.program.set_word[0]):
    case PICA_REG_INDEX(vs.program.set_word[1]):
    case PICA_REG_INDEX(vs.program.set_word[2]):
    case PICA_REG_INDEX(vs.program.set_word[3]):
    case PICA_REG_INDEX(vs.program.set_word[4]):
    case PICA_REG_INDEX(vs.program.set_word[5]):
    case PICA_REG_INDEX(vs.program.set_word[6]):
    case PICA_REG_INDEX(vs.program.set_word[7]): {
        u32& offset = regs.internal.vs.program.offset;
        if (offset + count > 512) {
            LOG_ERROR(HW_GPU, "Invalid VS program offset {} count {}", offset, count);
        } else {
            vs_setup.UpdateProgramCodeRange(offset, values, count);
            if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
                regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
                gs_setup.UpdateProgramCodeRange(offset, values, count);
            }
            offset += count;
        }
        break;
    }
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[0]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[1]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[2]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[3]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[4]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[5]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[6]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[7]): {
        u32& offset = regs.internal.vs.swizzle_patterns.offset;
        if (offset + count > vs_setup.GetSwizzleData().size()) {
            LOG_ERROR(HW_GPU, "Invalid VS swizzle pattern offset {} count {}", offset, count);
        } else {
            vs_setup.UpdateSwizzleDataRange(offset, values, count);
            if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
                regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
                gs_setup.UpdateSwizzleDataRange(offset, values, count);
            }
            offset += count;
        }
        break;
    }
    case PICA_REG_INDEX(lighting.lut_data[0]):
    case PICA_REG_INDEX(lighting.lut_data[1]):
    case PICA_REG_INDEX(lighting.lut_data[2]):
    case PICA_REG_INDEX(lighting.lut_data[3]):
    case PICA_REG_INDEX(lighting.lut_data[4]):
    case PICA_REG_INDEX(lighting.lut_data[5]):
    case PICA_REG_INDEX(lighting.lut_data[6]):
    case PICA_REG_INDEX(lighting.lut_data[7]): {
        auto& lut_config = regs.internal.lighting.lut_config;
        lighting_lut_writes++;

        for (u32 i = 0; i < count; i++) {
            const u32 prev =
                std::exchange(lighting
                                  .luts[lut_config.type][(lut_config.index + i) %
                                                         lighting.luts[lut_config.type].size()]
                                  .raw,
                              values[i]);
            lighting.lut_dirty |= (prev != values[i]) << lut_config.type;
        }
        lut_config.index.Assign(lut_config.index + count);
        break;
    }
    case PICA_REG_INDEX(texturing.fog_lut_data[0]):
    case PICA_REG_INDEX(texturing.fog_lut_data[1]):
    case PICA_REG_INDEX(texturing.fog_lut_data[2]):
    case PICA_REG_INDEX(texturing.fog_lut_data[3]):
    case PICA_REG_INDEX(texturing.fog_lut_data[4]):
    case PICA_REG_INDEX(texturing.fog_lut_data[5]):
    case PICA_REG_INDEX(texturing.fog_lut_data[6]):
    case PICA_REG_INDEX(texturing.fog_lut_data[7]): {
        for (u32 i = 0; i < count; i++) {
            const u32 prev = std::exchange(
                fog.lut[(regs.internal.texturing.fog_lut_offset + i) % 128].raw, values[i]);
            fog.lut_dirty |= prev != values[i];
        }
        regs.internal.texturing.fog_lut_offset.Assign(regs.internal.texturing.fog_lut_offset +
                                                      count);
        break;
    }
    case PICA_REG_INDEX(texturing.proctex_lut_data[0]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[1]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[2]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[3]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[4]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[5]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[6]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[7]): {
        auto& index = regs.internal.texturing.proctex_lut_config.index;
        const auto lut_table = regs.internal.texturing.proctex_lut_config.ref_table.Value();

        for (u32 i = 0; i < count; i++) {

            const auto sync_lut = [&](auto& proctex_table) {
                const u32 prev =
                    std::exchange(proctex_table[(index + i) % proctex_table.size()].raw, values[i]);
                proctex.table_dirty |= (prev != values[i]) << u32(lut_table);
            };

            switch (lut_table) {
            case TexturingRegs::ProcTexLutTable::Noise:
                sync_lut(proctex.noise_table);
                break;
            case TexturingRegs::ProcTexLutTable::ColorMap:
                sync_lut(proctex.color_map_table);
                break;
            case TexturingRegs::ProcTexLutTable::AlphaMap:
                sync_lut(proctex.alpha_map_table);
                break;
            case TexturingRegs::ProcTexLutTable::Color:
                sync_lut(proctex.color_table);
                break;
            case TexturingRegs::ProcTexLutTable::ColorDiff:
                sync_lut(proctex.color_diff_table);
                break;
            }
        }
        index.Assign(index + count);
        break;
    }
    }
}

// Handle special registers. This function should also include the
// registers that support batch processing can be submitted
// individually.
void PicaCore::HandleSpecialReg(u32 id, u32 value, bool& stop_requested) {
    switch (id) {
    // Trigger IRQ
    case PICA_REG_INDEX(irq_request):
        // TODO(PabloMK7): This logic is not fully accurate, but close enough:
        // https://problemkaputt.de/gbatek-3ds-gpu-internal-registers-finalize-interrupt-registers.htm
        if (any_byte_match(regs.internal.reg_array[id], regs.internal.irq_compare)) [[likely]] {
            if (list_repeat->checking) {
                // Raised once the list turns out the same, see RunListChecking
                list_repeat->held.emplace_back(Service::GSP::InterruptId::P3D,
                                               delay_generator.CalculateAndResetDelay());
            } else {
                signal_interrupt(Service::GSP::InterruptId::P3D,
                                 delay_generator.CalculateAndResetDelay());
            }
            if (regs.internal.irq_autostop) [[likely]] {
                stop_requested = true;
            }
        }
        break;

    case PICA_REG_INDEX(pipeline.triangle_topology):
        primitive_assembler.Reconfigure(regs.internal.pipeline.triangle_topology);
        break;

    case PICA_REG_INDEX(pipeline.restart_primitive):
        primitive_assembler.Reset();
        break;

    case PICA_REG_INDEX(pipeline.vs_default_attributes_setup.index):
        immediate.Reset();
        break;

    // Load default vertex input attributes
    case PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[0]):
    case PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[1]):
    case PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[2]):
        SubmitImmediate(value);
        break;

    case PICA_REG_INDEX(pipeline.gpu_mode):
        // This register likely just enables vertex processing and doesn't need any special handling
        break;

    case PICA_REG_INDEX(pipeline.command_buffer.trigger[0]):
    case PICA_REG_INDEX(pipeline.command_buffer.trigger[1]): {
        // (A list that jumps to others is followed into them for repeating: their draws are
        // keyed as any are, and a check that finds the list different puts `called_next` back,
        // so that the run that follows takes the same copies of them again.)
        const u32 index = static_cast<u32>(id - PICA_REG_INDEX(pipeline.command_buffer.trigger[0]));
        const PAddr addr = regs.internal.pipeline.command_buffer.GetPhysicalAddress(index);
        u32 size = regs.internal.pipeline.command_buffer.GetSize(index);
        // The list as it was when the one that jumps to it was handed over, if it was taken
        // along then: the game may have been told since that all of this is done, and be
        // writing its next lists to the same place
        const u8* head = size != 0 ? TakenCalledList(addr, size) : nullptr;
        if (head == nullptr && size != 0) {
            if (memory.PhysicalBytesFrom(addr) >= size) {
                head = memory.GpuRead(addr, size);
                memory.NoteGpuReference(addr, size, Memory::GpuReference::CalledList);
            }
            if (head == nullptr) {
                static std::atomic<u32> told{};
                if (told.fetch_add(1, std::memory_order_relaxed) < 8) {
                    LOG_ERROR(HW_GPU,
                              "A command list jumps to {:08X} ({} bytes), which is not in the "
                              "emulated memory: the list ends there",
                              addr, size);
                }
            }
        }
        if (head == nullptr) {
            // Nothing to carry out. (What the command that jumped has left of parameters is
            // read from the beginning of the list jumped to: nothing but zeroes here.)
            static constexpr std::array<u32, LIST_SLACK / sizeof(u32)> NOTHING{};
            head = reinterpret_cast<const u8*>(NOTHING.data());
            size = 0;
        }
        if ((Common::TraceMarkers::Experiments2() & Common::TraceMarkers::MeasureCommandLists) != 0)
            [[unlikely]] {
            MeasureCalledList(head, size, addr);
        }
        cmd_list.Reset(addr, head, size);
        break;
    }

    // It seems like these trigger vertex rendering
    case PICA_REG_INDEX(pipeline.trigger_draw):
    case PICA_REG_INDEX(pipeline.trigger_draw_indexed): {
        const bool is_indexed = (id == PICA_REG_INDEX(pipeline.trigger_draw_indexed));
        DrawArrays(is_indexed);
        break;
    }

    case PICA_REG_INDEX(gs.bool_uniforms):
        gs_setup.WriteUniformBoolReg(regs.internal.gs.bool_uniforms.Value());
        break;

    case PICA_REG_INDEX(gs.int_uniforms[0]):
    case PICA_REG_INDEX(gs.int_uniforms[1]):
    case PICA_REG_INDEX(gs.int_uniforms[2]):
    case PICA_REG_INDEX(gs.int_uniforms[3]): {
        const u32 index = (id - PICA_REG_INDEX(gs.int_uniforms[0]));
        gs_setup.WriteUniformIntReg(index, regs.internal.gs.GetIntUniform(index));
        break;
    }

    case PICA_REG_INDEX(gs.uniform_setup.set_value[0]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[1]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[2]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[3]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[4]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[5]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[6]):
    case PICA_REG_INDEX(gs.uniform_setup.set_value[7]): {
        gs_setup.WriteUniformFloatReg(regs.internal.gs, value);
        break;
    }

    case PICA_REG_INDEX(gs.program.set_word[0]):
    case PICA_REG_INDEX(gs.program.set_word[1]):
    case PICA_REG_INDEX(gs.program.set_word[2]):
    case PICA_REG_INDEX(gs.program.set_word[3]):
    case PICA_REG_INDEX(gs.program.set_word[4]):
    case PICA_REG_INDEX(gs.program.set_word[5]):
    case PICA_REG_INDEX(gs.program.set_word[6]):
    case PICA_REG_INDEX(gs.program.set_word[7]): {
        u32& offset = regs.internal.gs.program.offset;
        if (offset >= 4096) {
            LOG_ERROR(HW_GPU, "Invalid GS program offset {}", offset);
        } else {
            gs_setup.UpdateProgramCode(offset, value);
            offset++;
        }
        break;
    }

    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[0]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[1]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[2]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[3]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[4]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[5]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[6]):
    case PICA_REG_INDEX(gs.swizzle_patterns.set_word[7]): {
        u32& offset = regs.internal.gs.swizzle_patterns.offset;
        if (offset >= gs_setup.GetSwizzleData().size()) {
            LOG_ERROR(HW_GPU, "Invalid GS swizzle pattern offset {}", offset);
        } else {
            gs_setup.UpdateSwizzleData(offset, value);
            offset++;
        }
        break;
    }

    case PICA_REG_INDEX(vs.output_mask):
        if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
            regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
            regs.internal.gs.output_mask.Assign(value);
        }
        break;

    case PICA_REG_INDEX(vs.bool_uniforms):
        vs_setup.WriteUniformBoolReg(regs.internal.vs.bool_uniforms.Value());
        if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
            regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
            gs_setup.WriteUniformBoolReg(regs.internal.vs.bool_uniforms.Value());
        }
        break;

    case PICA_REG_INDEX(vs.int_uniforms[0]):
    case PICA_REG_INDEX(vs.int_uniforms[1]):
    case PICA_REG_INDEX(vs.int_uniforms[2]):
    case PICA_REG_INDEX(vs.int_uniforms[3]): {
        const u32 index = (id - PICA_REG_INDEX(vs.int_uniforms[0]));
        vs_setup.WriteUniformIntReg(index, regs.internal.vs.GetIntUniform(index));
        if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
            regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
            gs_setup.WriteUniformIntReg(index, regs.internal.vs.GetIntUniform(index));
        }
        break;
    }

    case PICA_REG_INDEX(vs.uniform_setup.set_value[0]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[1]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[2]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[3]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[4]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[5]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[6]):
    case PICA_REG_INDEX(vs.uniform_setup.set_value[7]): {
#ifdef CITRA_ENABLE_TRACE_MARKERS
        if (VideoCore::FrameStateDump::IsActive()) [[unlikely]] {
            VideoCore::FrameStateDump::Line(fmt::format(
                "  uniforms from c{} (1 word) set by the command at {:08X}",
                regs.internal.vs.uniform_setup.index.Value(),
                cmd_list.addr + cmd_list.current_index * 4));
        }
#endif
        const auto index = vs_setup.WriteUniformFloatReg(regs.internal.vs, value);
        if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
            regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No && index) {
            gs_setup.uniforms.f[index.value()] = vs_setup.uniforms.f[index.value()];
        }
        break;
    }

    case PICA_REG_INDEX(vs.program.set_word[0]):
    case PICA_REG_INDEX(vs.program.set_word[1]):
    case PICA_REG_INDEX(vs.program.set_word[2]):
    case PICA_REG_INDEX(vs.program.set_word[3]):
    case PICA_REG_INDEX(vs.program.set_word[4]):
    case PICA_REG_INDEX(vs.program.set_word[5]):
    case PICA_REG_INDEX(vs.program.set_word[6]):
    case PICA_REG_INDEX(vs.program.set_word[7]): {
        u32& offset = regs.internal.vs.program.offset;
        if (offset >= 512) {
            LOG_ERROR(HW_GPU, "Invalid VS program offset {}", offset);
        } else {
            vs_setup.UpdateProgramCode(offset, value);
            if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
                regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
                gs_setup.UpdateProgramCode(offset, value);
            }
            offset++;
        }
        break;
    }

    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[0]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[1]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[2]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[3]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[4]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[5]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[6]):
    case PICA_REG_INDEX(vs.swizzle_patterns.set_word[7]): {
        u32& offset = regs.internal.vs.swizzle_patterns.offset;
        if (offset >= vs_setup.GetSwizzleData().size()) {
            LOG_ERROR(HW_GPU, "Invalid VS swizzle pattern offset {}", offset);
        } else {
            vs_setup.UpdateSwizzleData(offset, value);
            if (!regs.internal.pipeline.gs_unit_exclusive_configuration &&
                regs.internal.pipeline.use_gs == PipelineRegs::UseGS::No) {
                gs_setup.UpdateSwizzleData(offset, value);
            }
            offset++;
        }
        break;
    }

    case PICA_REG_INDEX(lighting.lut_data[0]):
    case PICA_REG_INDEX(lighting.lut_data[1]):
    case PICA_REG_INDEX(lighting.lut_data[2]):
    case PICA_REG_INDEX(lighting.lut_data[3]):
    case PICA_REG_INDEX(lighting.lut_data[4]):
    case PICA_REG_INDEX(lighting.lut_data[5]):
    case PICA_REG_INDEX(lighting.lut_data[6]):
    case PICA_REG_INDEX(lighting.lut_data[7]): {
        auto& lut_config = regs.internal.lighting.lut_config;
        lighting_lut_writes++;

        const u32 prev = std::exchange(lighting.luts[lut_config.type][lut_config.index].raw, value);
        lighting.lut_dirty |= (prev != value) << lut_config.type;
        lut_config.index.Assign(lut_config.index + 1);
        break;
    }

    case PICA_REG_INDEX(texturing.fog_lut_data[0]):
    case PICA_REG_INDEX(texturing.fog_lut_data[1]):
    case PICA_REG_INDEX(texturing.fog_lut_data[2]):
    case PICA_REG_INDEX(texturing.fog_lut_data[3]):
    case PICA_REG_INDEX(texturing.fog_lut_data[4]):
    case PICA_REG_INDEX(texturing.fog_lut_data[5]):
    case PICA_REG_INDEX(texturing.fog_lut_data[6]):
    case PICA_REG_INDEX(texturing.fog_lut_data[7]): {
        const u32 prev =
            std::exchange(fog.lut[regs.internal.texturing.fog_lut_offset % 128].raw, value);
        fog.lut_dirty |= prev != value;
        regs.internal.texturing.fog_lut_offset.Assign(regs.internal.texturing.fog_lut_offset + 1);
        break;
    }

    case PICA_REG_INDEX(texturing.proctex_lut_data[0]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[1]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[2]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[3]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[4]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[5]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[6]):
    case PICA_REG_INDEX(texturing.proctex_lut_data[7]): {
        auto& index = regs.internal.texturing.proctex_lut_config.index;
        const auto lut_table = regs.internal.texturing.proctex_lut_config.ref_table.Value();

        const auto sync_lut = [&](auto& proctex_table) {
            const u32 prev = std::exchange(proctex_table[index % proctex_table.size()].raw, value);
            proctex.table_dirty |= (prev != value) << u32(lut_table);
        };

        switch (lut_table) {
        case TexturingRegs::ProcTexLutTable::Noise:
            sync_lut(proctex.noise_table);
            break;
        case TexturingRegs::ProcTexLutTable::ColorMap:
            sync_lut(proctex.color_map_table);
            break;
        case TexturingRegs::ProcTexLutTable::AlphaMap:
            sync_lut(proctex.alpha_map_table);
            break;
        case TexturingRegs::ProcTexLutTable::Color:
            sync_lut(proctex.color_table);
            break;
        case TexturingRegs::ProcTexLutTable::ColorDiff:
            sync_lut(proctex.color_diff_table);
            break;
        }
        index.Assign(index + 1);
        break;
    }
    default:
        break;
    }
}

// Handle batch register writes
void PicaCore::WriteInternalRegBatch(u32 id, const u32* values, u32 count, u32 mask,
                                     bool& stop_requested) {
    if (id >= RegsInternal::NUM_REGS) [[unlikely]] {
        // Writes to OOB registers are no-op.
        LOG_DEBUG(HW_GPU,
                  "Commandlist tried to write to invalid register 0x{:03X} repeated 0x{:04X} times"
                  "(mask: {:X})",
                  id, count, mask);
        return;
    }

    if (sw_batch_open && id < FIRST_VERTEX_REG) [[unlikely]] {
        FlushSoftwareBatch();
    }
    delay_generator.AddCommands(count);
    const u32 write_mask = ExpandBitsToBytes[mask];
    // Only write the last value to the register array.
    // Batch handlers should take this in mind.
    regs.internal.reg_array[id] =
        (regs.internal.reg_array[id] & ~write_mask) | (values[count - 1] & write_mask);
    dirty_regs.Set(id);

    if (reg_impl_flags_lut[id].SupportsBatch()) {
        // If the register supports batch then call the handler.
        HandleSpecialRegBatch(id, values, count);
    } else if (reg_impl_flags_lut[id].NeedsSpecialHandling()) [[unlikely]] {
        // Unlikely as all special regs that make sense to use batch mode already
        // support batch handling.
        for (u32 i = 0; i < count && !stop_requested; ++i) {
            HandleSpecialReg(id, values[i], stop_requested);
        }
    }
}

// Handle sequential register writes.
void PicaCore::WriteInternalRegSequential(u32 id, const u32* __restrict values, u32 count, u32 mask,
                                          bool& stop_requested) {
    if (id + count > RegsInternal::NUM_REGS) [[unlikely]] {
        // Writes to OOB registers are no-op.
        LOG_DEBUG(
            HW_GPU,
            "Commandlist tried to write to invalid register range 0x{:03X}-0x{:03X} (mask: {:X})",
            id, id + count, mask);
        if (id >= RegsInternal::NUM_REGS) {
            return;
        } else {
            count = RegsInternal::NUM_REGS - id;
        }
    }
    const u32 write_mask = ExpandBitsToBytes[mask];
    u32* __restrict dst = &regs.internal.reg_array[id];
    u32 offset = 0;

    // This code is structured so that it uses the LUT to get the distance from the
    // register ID to the next special register. Then copies the range of normal registers
    // until it reaches the special register which is handled individually, and so on.
    while (offset < count) {
        if (stop_requested) [[unlikely]] {
            break;
        }
        const u32 reg = id + offset;
        // Distance to the next special register, capped by how many writes
        // are actually left in this write. If this register is special this is 0.
        const u32 batch_count =
            std::min<u32>(reg_impl_flags_lut[reg].RegsUntilSpecial(), count - offset);
        if (batch_count > 0) {
            delay_generator.AddCommands(batch_count);

            // Allows the compiler to auto-vectorize thanks to the __restrict keywords.
            // Verified in MSVC that vectorization is happening.
            u32* __restrict batch_dst = dst + offset;
            const u32* __restrict batch_src = values + offset;
            // Only if any of them changes (see the single writes above)
            u32 difference = 0;
            for (u32 i = 0; i < batch_count; ++i) {
                difference |= (batch_dst[i] ^ batch_src[i]) & write_mask;
            }
            if (difference != 0) {
                if (sw_batch_open && reg < FIRST_VERTEX_REG) [[unlikely]] {
                    FlushSoftwareBatch();
                }
                for (u32 i = 0; i < batch_count; ++i) {
                    batch_dst[i] = (batch_dst[i] & ~write_mask) | (batch_src[i] & write_mask);
                }
                dirty_regs.SetRange(reg, batch_count);
            }
            offset += batch_count;
        }
        // Whatever register stopped the batch (if we didn't reach the end)
        // needs individual handling, then resume batching after it.
        if (offset < count) {
            WriteInternalReg(id + offset, values[offset], mask, stop_requested);
            ++offset;
        }
    }
}

// Handle individual command write.
void PicaCore::WriteInternalReg(u32 id, u32 value, u32 mask, bool& stop_requested) {
    if (id >= RegsInternal::NUM_REGS) [[unlikely]] {
        // Writes to OOB registers are no-op.
        LOG_DEBUG(
            HW_GPU,
            "Commandlist tried to write to invalid register 0x{:03X} (value: {:08X}, mask: {:X})",
            id, value, mask);
        return;
    }

    delay_generator.AddCommands(1);

    // TODO: Figure out how register masking acts on e.g. vs.uniform_setup.set_value
    const u32 old_value = regs.internal.reg_array[id];
    const u32 write_mask = ExpandBitsToBytes[mask];
    const u32 new_value = (old_value & ~write_mask) | (value & write_mask);
    const bool special = reg_impl_flags_lut[id].NeedsSpecialHandling();
    if (!special && new_value == old_value && !debug_context) [[likely]] {
        // A plain register set to what it is: nothing changes
        return;
    }
    if (sw_batch_open && id < FIRST_VERTEX_REG) [[unlikely]] {
        FlushSoftwareBatch();
    }
    regs.internal.reg_array[id] = new_value;

    if (debug_context) [[unlikely]] {
        // Track register write.
        DebugUtils::OnPicaRegWrite(id, mask, regs.internal.reg_array[id]);
        // Track events.
        debug_context->OnEvent(DebugContext::Event::PicaCommandLoaded, &id);
    }

    if (special) {
        HandleSpecialReg(id, value, stop_requested);
    }

    dirty_regs.Set(id);

    if (debug_context) [[unlikely]] {
        debug_context->OnEvent(DebugContext::Event::PicaCommandProcessed, &id);
    }
}

void PicaCore::SubmitImmediate(u32 value) {
    // Push to word to the queue. This returns true when a full attribute is formed.
    if (!immediate.queue.Push(value)) {
        return;
    }

    constexpr std::size_t IMMEDIATE_MODE_INDEX = 0xF;

    auto& setup = regs.internal.pipeline.vs_default_attributes_setup;
    if (setup.index > IMMEDIATE_MODE_INDEX) {
        LOG_ERROR(HW_GPU, "Invalid VS default attribute index {}", setup.index);
        return;
    }

    // Retrieve the attribute and place it in the default attribute buffer.
    const auto attribute = immediate.queue.Get();
    if (setup.index < IMMEDIATE_MODE_INDEX) {
        input_default_attributes[setup.index] = attribute;
        setup.index++;
        return;
    }

    // When index is 0xF the attribute is used for immediate mode drawing.
    immediate.input_vertex[immediate.current_attribute] = attribute;
    if (immediate.current_attribute < regs.internal.pipeline.max_input_attrib_index) {
        immediate.current_attribute++;
        return;
    }

    // We formed a vertex, flush.
    DrawImmediate();
}

void PicaCore::DrawImmediate() {
    if (ListRepeat& repeat = *list_repeat; repeat.record != nullptr) [[unlikely]] {
        // Vertices given one at a time are not keyed: such a list is drawn as it comes
        if (repeat.repeatable && !repeat.checking) {
            repeat.why = Immediate;
        }
        repeat.repeatable = false;
        if (repeat.checking) {
            repeat.different = true;
            return;
        }
    }
    CITRA_TRACE_COUNT(SwVertices);

    // Vertices given one at a time are left as they are for a top screen of another shape
    if (wide_scales != WideScales{}) {
        FlushSoftwareBatch();
        wide_scales = WideScales{};
    }

    // Compile the vertex shader.
    shader_engine->SetupBatch(vs_setup, regs.internal.vs.main_offset);

    // Track vertex in the debug recorder.
    if (debug_context) {
        debug_context->OnEvent(DebugContext::Event::VertexShaderInvocation,
                               std::addressof(immediate.input_vertex));
    }

    ShaderUnit shader_unit;
    AttributeBuffer output{};

    // Invoke the vertex shader for the vertex.
    shader_unit.LoadInput(regs.internal.vs, immediate.input_vertex);
    shader_engine->Run(vs_setup, shader_unit);
    shader_unit.WriteOutput(regs.internal.vs, output);

    // Reconfigure geometry pipeline if needed.
    if (immediate.reset_geometry_pipeline) {
        geometry_pipeline.Reconfigure();
        immediate.reset_geometry_pipeline = false;
    }

    // Send to geometry pipeline.
    ASSERT(!geometry_pipeline.NeedIndexInput());
    geometry_pipeline.Setup(shader_engine.get());
    geometry_pipeline.SubmitVertex(output);

    // Flush the immediate triangle. Its vertices are with the rasterizer already, so it is
    // carried out in any case.
    TellRulesOfImmediateDraw();
    sw_batch_open = false;
    sw_batch_draws = 0;
    rasterizer->DrawTriangles();
    immediate.current_attribute = 0;

    if (debug_context) {
        debug_context->OnEvent(DebugContext::Event::FinishedPrimitiveBatch, nullptr);
    }
}

namespace {

/// What a draw overwrites if its triangles cover the viewport: every pixel of the colour
/// buffer in the area it is confined to, every pixel of depth and stencil there
struct Overwrites {
    bool color{};
    bool depth{};
    /// Every pixel's depth there, whatever becomes of its stencil
    bool depth_values{};
};

Overwrites MayOverwriteArea(const RegsInternal& regs) {
    using Func = FramebufferRegs::CompareFunc;
    const auto& framebuffer = regs.framebuffer.framebuffer;
    const auto& merger = regs.framebuffer.output_merger;
    const auto& rasterizer = regs.rasterizer;

    // Few triangles, and no fragment of them is dropped. Whether they cover the viewport and
    // face the way that is drawn is looked at with their vertices, in CoversViewport.
    if (regs.pipeline.num_vertices > PicaCore::MAX_COVER_VERTICES_LARGE ||
        merger.alpha_test.enable || rasterizer.clip_enable ||
        merger.fragment_operation_mode != FramebufferRegs::FragmentOperationMode::Default) {
        return {};
    }
    if (merger.depth_test_enable && merger.depth_test_func != Func::Always) {
        return {};
    }
    const bool has_stencil = regs.framebuffer.HasStencil();
    const bool tests_stencil = has_stencil && merger.stencil_test.enable;
    if (tests_stencil && merger.stencil_test.func != Func::Always) {
        return {};
    }
    // The scissor leaves all of the viewport
    const auto& scissor = rasterizer.scissor_test;
    if (scissor.mode == RasterizerRegs::ScissorMode::Exclude) {
        return {};
    }
    if (scissor.mode == RasterizerRegs::ScissorMode::Include) {
        const auto viewport = rasterizer.GetViewportRect();
        if (static_cast<s32>(scissor.x1) > viewport.left ||
            static_cast<s32>(scissor.y1) > viewport.bottom ||
            static_cast<s32>(scissor.x2) + 1 < viewport.right ||
            static_cast<s32>(scissor.y2) + 1 < viewport.top) {
            return {};
        }
    }

    Overwrites result;
    // All of each pixel is written, and nothing of what it held goes into the result
    if (framebuffer.allow_color_write != 0 && merger.red_enable && merger.green_enable &&
        merger.blue_enable && merger.alpha_enable) {
        if (merger.alphablend_enable) {
            const auto& blending = merger.alpha_blending;
            result.color = blending.factor_source_rgb == FramebufferRegs::BlendFactor::One &&
                           blending.factor_source_a == FramebufferRegs::BlendFactor::One &&
                           blending.factor_dest_rgb == FramebufferRegs::BlendFactor::Zero &&
                           blending.factor_dest_a == FramebufferRegs::BlendFactor::Zero &&
                           blending.blend_equation_rgb == FramebufferRegs::BlendEquation::Add &&
                           blending.blend_equation_a == FramebufferRegs::BlendEquation::Add;
        } else {
            result.color = merger.logic_op == FramebufferRegs::LogicOp::Copy;
        }
    }
    // Depth and stencil are one buffer, so both have to be all new
    const bool may_write = framebuffer.allow_depth_stencil_write != 0;
    bool new_stencil = true;
    if (has_stencil) {
        using Action = FramebufferRegs::StencilAction;
        const Action action = merger.stencil_test.action_depth_pass;
        new_stencil = tests_stencil && may_write && merger.stencil_test.write_mask == 0xFF &&
                      (action == Action::Replace || action == Action::Zero);
    }
    result.depth = may_write && merger.depth_write_enable && new_stencil;
    result.depth_values = may_write && merger.depth_write_enable;
    return result;
}

} // Anonymous namespace

/// The draw about to be made, as the rules that leave work out get to ask about it. What
/// costs something is worked out when first asked for and kept.
class PicaCore::Facts final : public VideoCore::DrawFacts {
public:
    Facts(PicaCore& pica_, bool is_indexed_, bool immediate_)
        : pica{pica_}, is_indexed{is_indexed_}, immediate{immediate_} {}

    const RegsInternal& Regs() const override {
        return pica.regs.internal;
    }
    bool IsImmediate() const override {
        return immediate;
    }
    bool MayOverwriteColour() override {
        return May().color;
    }
    bool MayOverwriteDepth() override {
        return May().depth;
    }
    bool MayOverwriteDepthValues() override {
        return May().depth_values;
    }
    bool CoversViewport() override {
        if (!IsLarge()) {
            Cover();
            return covers;
        }
        // A mesh: looked at only where it would reset the depth buffer (a backdrop drawn
        // with the depth test at always), which is what makes it worth shading hundreds
        // of vertices here
        if (!large_known) {
            large_covers = !immediate && May().depth_values &&
                           pica.LargeMeshCoversPixels(is_indexed, StateHash(false));
            large_known = true;
        }
        return large_covers;
    }
    bool CoversViewportExactly() override {
        if (IsLarge()) {
            return false;
        }
        Cover();
        return covers && exactly;
    }
    bool CoverTestIsCostly() const override {
        return !immediate && IsLarge();
    }
    bool ViewportSpansTarget() override {
        const auto& rasterizer = pica.regs.internal.rasterizer;
        return rasterizer.viewport_corner.x <= 0 &&
               static_cast<f32>(rasterizer.viewport_corner.x) +
                       f24::FromRaw(rasterizer.viewport_size_x).ToFloat32() * 2.f >=
                   static_cast<f32>(pica.regs.internal.framebuffer.framebuffer.GetWidth());
    }
    bool TextureRows(VideoCore::DrawTextureRows& rows) override {
        return !immediate && pica.TextureRowsOfDraw(is_indexed, rows);
    }
    bool CopiesPixels(VideoCore::DrawPixelCopy& copy) override {
        return !immediate && pica.PixelCopyOfDraw(is_indexed, copy);
    }
    u64 StateHash(bool as_clear) override {
        const std::size_t which = as_clear ? 1 : 0;
        if (!hash_known[which]) {
            hash[which] = pica.TwinState(as_clear);
            hash_known[which] = true;
        }
        return hash[which];
    }
    u64 StateHashButLightVectors() override {
        if (!hash_but_known) {
            hash_but = pica.TwinState(false, false);
            hash_but_known = true;
        }
        return hash_but;
    }
    void ForStateRegisters(bool as_clear,
                           const std::function<void(u32, u32)>& stretch) const override {
        pica.ForTwinRegisters(as_clear, stretch);
    }
    const FloatUniforms& Uniforms() const override {
        return pica.vs_setup.uniforms.f;
    }
    const UniformSet& UniformsRead() override {
        return pica.FloatUniformsCompared();
    }
    const UniformSet& UniformsZeroSign() override {
        return pica.FloatUniformsZeroSign();
    }
    bool OutputHash(u64& hash) override {
        if (!output_known) {
            output_ok = !immediate && pica.SmallDrawOutputHash(is_indexed, output_hash);
            output_known = true;
        }
        hash = output_hash;
        return output_ok;
    }

private:
    const Overwrites& May() {
        if (!may_known) {
            // (Nothing is known of the triangles of an immediate draw)
            may = immediate ? Overwrites{} : MayOverwriteArea(pica.regs.internal);
            may_known = true;
        }
        return may;
    }
    bool IsLarge() const {
        return pica.regs.internal.pipeline.num_vertices > MAX_COVER_VERTICES;
    }
    void Cover() {
        if (!cover_known) {
            covers = !immediate && pica.CoversViewport(is_indexed, &exactly);
            cover_known = true;
        }
    }

    PicaCore& pica;
    bool is_indexed;
    bool immediate;
    bool may_known{};
    bool cover_known{};
    bool covers{};
    bool exactly{};
    bool large_known{};
    bool large_covers{};
    bool output_known{};
    bool output_ok{};
    u64 output_hash{};
    Overwrites may;
    std::array<bool, 2> hash_known{};
    u64 hash_but{};
    bool hash_but_known{};
    std::array<u64, 2> hash{};
};

void PicaCore::TellRulesOfImmediateDraw() {
    if (work_rules != nullptr) {
        Facts facts{*this, false, true};
        work_rules->LeavesOutDraw(facts);
    }
}

void PicaCore::DrawArrays(bool is_indexed) {
    MICROPROFILE_SCOPE(GPU_Drawing);
    CITRA_TRACE_SCOPE_DETAIL("PICA::DrawArrays");
    if ((Common::TraceMarkers::Experiments2() & Common::TraceMarkers::MeasureCommandLists) != 0)
        [[unlikely]] {
        MeasureDrawSite(cmd_list.addr, cmd_list.current_index, regs.internal.reg_array);
    }

    // In a list that is followed for repeating: keyed, and nothing more where it is checked
    if (list_repeat->record != nullptr) {
        Facts repeat_facts{*this, is_indexed, false};
        if (RepeatOnDraw(is_indexed, repeat_facts)) {
            return;
        }
    }

    // The scales for a top screen shown at another shape than the console's. Draws shaded here
    // that wait to be drawn together go out with the scales they were given.
    if (const WideScales scales = DecideWideScales(is_indexed); scales != wide_scales) {
        FlushSoftwareBatch();
        wide_scales = scales;
    }

    // A draw that need not be made is left out: one whose result nobody sees, one that only
    // makes over again what is there (VideoCore::WorkRules). The registers were written as
    // usual.
    Facts facts{*this, is_indexed, false};
    if (work_rules != nullptr && work_rules->LeavesOutDraw(facts)) {
        CITRA_FRAME_DUMP("draw left out: {}", work_rules->LastWhy());
        return;
    }

    // Track vertex in the debug recorder.
    if (debug_context) {
        debug_context->OnEvent(DebugContext::Event::IncomingPrimitiveBatch, nullptr);
    }

#ifdef CITRA_ENABLE_TRACE_MARKERS
    // Measurement aids: drop whole classes of draws to see what they cost or hide.
    if (const u32 experiments = Common::TraceMarkers::Experiments(); experiments != 0)
        [[unlikely]] {
        const auto& output_merger = regs.internal.framebuffer.output_merger;
        const bool lit = !regs.internal.lighting.disable;
        const bool flat = !lit && !output_merger.depth_test_enable;
        const bool effect = !lit && !flat && !output_merger.depth_write_enable;
        const bool solid = !lit && !flat && !effect;
        if ((lit && (experiments & Common::TraceMarkers::SkipLitDraws)) ||
            (flat && (experiments & Common::TraceMarkers::SkipFlatDraws)) ||
            (effect && (experiments & Common::TraceMarkers::SkipEffectDraws)) ||
            (solid && (experiments & Common::TraceMarkers::SkipUnlitSolidDraws))) {
            return;
        }
    }
    if ((Common::TraceMarkers::Experiments4() & Common::TraceMarkers::OnlyOpaqueDraws) != 0)
        [[unlikely]] {
        using Factor = FramebufferRegs::BlendFactor;
        const auto& merger = regs.internal.framebuffer.output_merger;
        const bool blends =
            merger.alphablend_enable && (merger.alpha_blending.factor_source_rgb != Factor::One ||
                                         merger.alpha_blending.factor_dest_rgb != Factor::Zero);
        const bool opaque = merger.depth_test_enable && merger.depth_write_enable &&
                            regs.internal.framebuffer.framebuffer.allow_depth_stencil_write != 0 &&
                            !merger.alpha_test.enable && !blends;
        if (!opaque) {
            return;
        }
    }
#endif

    const bool accelerate_draw = [this] {
        // Geometry shaders cannot be accelerated due to register preservation.
        if (regs.internal.pipeline.use_gs == PipelineRegs::UseGS::Yes) {
            return false;
        }

        // TODO (wwylele): for Strip/Fan topology, if the primitive assember is not restarted
        // after this draw call, the buffered vertex from this draw should "leak" to the next
        // draw, in which case we should buffer the vertex into the software primitive assember,
        // or disable accelerate draw completely. However, there is not game found yet that does
        // this, so this is left unimplemented for now. Revisit this when an issue is found in
        // games.

        bool accelerate_draw =
            Settings::values.use_hw_shader && primitive_assembler.IsEmpty() &&
            (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::CpuVertexShading) == 0;
        const auto topology = primitive_assembler.GetTopology();
        if (topology == PipelineRegs::TriangleTopology::Shader ||
            topology == PipelineRegs::TriangleTopology::List) {
            accelerate_draw = accelerate_draw && (regs.internal.pipeline.num_vertices % 3) == 0;
        }
        return accelerate_draw;
    }();

    // Add vertices to the delay generator.
    delay_generator.AddVertices(regs.internal.pipeline.num_vertices,
                                regs.internal.pipeline.triangle_topology);

#ifdef CITRA_ENABLE_TRACE_MARKERS
    if (VideoCore::FrameStateDump::IsActive()) [[unlikely]] {
        VideoCore::FrameStateDump::Draw(regs.internal, accelerate_draw, is_indexed,
                                        vs_setup.GetProgramCodeHash());
        DumpSmallDraw(is_indexed);
        DumpGeometryProgram();
    }
#endif

    // A pixel of the target is several of the host's, which are all overwritten only by
    // triangles that reach the edges of the viewport, not just the middle of its last pixels
    const bool may_overwrite_color = facts.MayOverwriteColour();
    const bool may_overwrite_depth = facts.MayOverwriteDepth();
    const bool overwrites =
        (may_overwrite_color || may_overwrite_depth) && facts.CoversViewportExactly();
    // A backdrop: every pixel of the viewport gets a new depth from it, by the pixel's middle
    // (a mesh of hundreds of vertices drawn with the depth test at always), and with it a new
    // stencil, or the stencil is left as it was. Looked at only for a renderer that has a use
    // for it: a mesh's vertices are shaded here to find out.
    const bool resets_depth_values =
        !(overwrites && may_overwrite_depth) &&
        (may_overwrite_depth || facts.MayOverwriteDepthValues()) &&
        rasterizer->WantsDepthResets(may_overwrite_depth) && facts.CoversViewport();
    const bool tells_overwrite = overwrites || resets_depth_values;
    // A draw that takes the buffer it goes into as a texture, at the pixel each fragment is
    // written to (a filter over the picture done in place): the renderer is told which units
    const u32 own_pixel_units = OwnPixelUnitsOfDraw(is_indexed);
    // Draws shaded on the CPU that are waiting to be drawn together go first, before a draw
    // that is not added to them: one the host shades, or one the rasterizer is told about
    if (sw_batch_open && (accelerate_draw || tells_overwrite || own_pixel_units != 0)) {
        FlushSoftwareBatch();
    }
    rasterizer->NoteDrawOverwrites(overwrites && may_overwrite_color,
                                   overwrites && may_overwrite_depth, resets_depth_values);
    if (own_pixel_units != 0) {
        rasterizer->NoteDrawReadsOwnPixel(own_pixel_units);
    }
    // A draw that takes one texture at places a texel apart (a tap of a blur and the next): the
    // renderer is told which units, for what it makes of the pictures such a filter reads
    if (accelerate_draw) {
        if (const u32 step_units = TexelStepUnitsOfDraw(is_indexed); step_units != 0) {
            rasterizer->NoteDrawStepsByTexels(step_units);
        }
    }
    // A draw that samples a render target the renderer does not hold in one piece: it is told
    // where the draw's texels lie, and fetches no more of the target than that
    VideoCore::DrawTexelBounds texel_bounds;
    const bool texel_bounds_told = accelerate_draw && TexelBoundsOfDraw(is_indexed, texel_bounds);
    if (texel_bounds_told) {
        rasterizer->NoteDrawTexelBounds(&texel_bounds);
    }
    // A draw over all of its area whose colour comes from its vertices can be a clear in all but
    // name (a quad games clear a target with): the renderer is told the colour where every
    // vertex has the same one
    const bool reads_vertex_colour = [this] {
        using Source = TexturingRegs::TevStageConfig::Source;
        for (const auto& stage : regs.internal.texturing.GetTevStages()) {
            for (const Source source : {stage.color_source1.Value(), stage.color_source2.Value(),
                                        stage.color_source3.Value(), stage.alpha_source1.Value(),
                                        stage.alpha_source2.Value(), stage.alpha_source3.Value()}) {
                if (source == Source::PrimaryColor) {
                    return true;
                }
            }
        }
        return false;
    }();
    const bool vertex_colour_told =
        accelerate_draw && overwrites && may_overwrite_color && reads_vertex_colour &&
        (Common::TraceMarkers::Experiments4() & Common::TraceMarkers::LegacyQuadClears) == 0;
    if (vertex_colour_told) {
        rasterizer->NoteDrawVertexColour(VertexColourOfDraw(is_indexed));
    }
    // A draw over all of its area that leaves one depth there can be a clear of depth (the quad
    // a game begins a scene with): the renderer is told the depth where every vertex has it
    const bool vertex_depth_told =
        accelerate_draw && overwrites && may_overwrite_depth &&
        (Common::TraceMarkers::Experiments5() & Common::TraceMarkers::LegacyDepthQuadClears) == 0;
    if (vertex_depth_told) {
        rasterizer->NoteDrawVertexDepth(VertexDepthOfDraw(is_indexed));
    }

    // Attempt to use hardware vertex shaders if possible.
    if (accelerate_draw && rasterizer->AccelerateDrawBatch(is_indexed)) {
#ifdef CITRA_ENABLE_TRACE_MARKERS
        LogLeftOutDraw(is_indexed);
#endif
        rasterizer->NoteDrawOverwrites(false, false);
        if (vertex_colour_told) {
            rasterizer->NoteDrawVertexColour(std::nullopt);
        }
        if (vertex_depth_told) {
            rasterizer->NoteDrawVertexDepth(std::nullopt);
        }
        if (own_pixel_units != 0) {
            rasterizer->NoteDrawReadsOwnPixel(0);
        }
        if (texel_bounds_told) {
            rasterizer->NoteDrawTexelBounds(nullptr);
        }
        CITRA_TRACE_COUNT(HwDraws);
        return;
    }
    if (texel_bounds_told) {
        // (Shaded here it may be drawn together with others, see below)
        rasterizer->NoteDrawTexelBounds(nullptr);
    }
    if (vertex_colour_told) {
        rasterizer->NoteDrawVertexColour(std::nullopt);
    }
    if (vertex_depth_told) {
        rasterizer->NoteDrawVertexDepth(std::nullopt);
    }

    CITRA_FRAME_DUMP("  draw: vertex shading on the CPU");
    CITRA_TRACE_COUNT(SwDraws);
    CITRA_TRACE_COUNT_N(SwVertices, regs.internal.pipeline.num_vertices);

    // We cannot accelerate the draw, so load and execute the vertex shader for each vertex.
    {
        CITRA_TRACE_SCOPE_DETAIL("PICA::SoftwareVertexShading");
        LoadVertices(is_indexed);
    }

    // The triangles are with the rasterizer. Draws like this one come in runs (sprites, a
    // quad each): they are drawn together, see FlushSoftwareBatch, unless this one has to be
    // seen on its own.
    bool on_its_own = tells_overwrite || own_pixel_units != 0 || debug_context ||
                      ++sw_batch_draws >= MAX_BATCHED_DRAWS;
#ifdef CITRA_ENABLE_TRACE_MARKERS
    on_its_own |= VideoCore::FrameStateDump::IsActive();
#endif
    if (on_its_own) {
        sw_batch_open = false;
        sw_batch_draws = 0;
        rasterizer->DrawTriangles();
        rasterizer->NoteDrawOverwrites(false, false);
    } else {
        sw_batch_open = true;
    }
    if (own_pixel_units != 0) {
        rasterizer->NoteDrawReadsOwnPixel(0);
    }

    if (debug_context) {
        debug_context->OnEvent(DebugContext::Event::FinishedPrimitiveBatch, nullptr);
    }
}

PicaCore::ListRepeatFigures PicaCore::TakeListRepeatFigures() {
    ListRepeat& repeat = *list_repeat;
    ListRepeatFigures figures{repeat.repeated.exchange(0, std::memory_order_relaxed),
                              repeat.draws_left_out.exchange(0, std::memory_order_relaxed),
                              repeat.different_runs.exchange(0, std::memory_order_relaxed),
                              repeat.not_put_back.exchange(0, std::memory_order_relaxed),
                              repeat.kept_results.exchange(0, std::memory_order_relaxed),
                              {},
                              repeat.verified.exchange(0, std::memory_order_relaxed),
                              repeat.verified_different.exchange(0, std::memory_order_relaxed)};
    for (u32 i = 0; i < ListRepeatEndCount; i++) {
        figures.ends[i] = repeat.ends[i].exchange(0, std::memory_order_relaxed);
        figures.bottom_ends[i] = repeat.bottom_ends[i].exchange(0, std::memory_order_relaxed);
    }
    for (u32 i = 0; i < PriorRuleCount; i++) {
        figures.prior_colour[i] = repeat.prior_colour[i].exchange(0, std::memory_order_relaxed);
        figures.prior_depth[i] = repeat.prior_depth[i].exchange(0, std::memory_order_relaxed);
    }
    figures.bottom_repeated = repeat.bottom_repeated.exchange(0, std::memory_order_relaxed);
    figures.bottom_draws_left_out =
        repeat.bottom_draws_left_out.exchange(0, std::memory_order_relaxed);
    figures.found_by_role = repeat.found_by_role.exchange(0, std::memory_order_relaxed);
    figures.kept_colour_only = repeat.kept_colour_only.exchange(0, std::memory_order_relaxed);
    return figures;
}

void PicaCore::ForgetListRepeats() {
    for (ListRepeat::Record& record : list_repeat->records) {
        if (record.kept && rasterizer != nullptr) {
            rasterizer->ReleaseListResult(static_cast<u32>(&record - list_repeat->records.data()));
        }
        record = {};
    }
    list_repeat->role_counts.clear();
    list_repeat->transfer_clock = list_repeat->clock;
    // (What memory holds is new, and not by writes that were counted)
    list_repeat->fills = {};
    list_repeat->results = {};
}

void PicaCore::VerifyKeptImage(PAddr list, u32 slot) {
    ListRepeat& repeat = *list_repeat;
    const u32 differing = rasterizer->VerifyListResult(slot, repeat.records[slot].area);
    repeat.verified.fetch_add(1, std::memory_order_relaxed);
    if (differing != 0) {
        repeat.verified_different.fetch_add(1, std::memory_order_relaxed);
    }
    if (differing != 0 && repeat.verify_told.size() < 32 &&
        std::ranges::find(repeat.verify_told, list) == repeat.verify_told.end()) {
        repeat.verify_told.push_back(list);
        LOG_WARNING(HW_GPU,
                    "List {:08X} drawn again to compare: {} pixels differ from what would have "
                    "been put back (image of {} draws of {})",
                    list,
                    differing == ~0u ? std::string{"could not compare,"}
                                     : fmt::format("{}", differing),
                    repeat.records[slot].kept_draws, repeat.records[slot].keys.size());
    }
}

u32 PicaCore::KeepRunImage(u32 slot, u32 draws) {
    ListRepeat& repeat = *list_repeat;
    ListRepeat::Record& record = repeat.records[slot];
    if (draws < ListRepeat::MIN_KEPT_DRAWS) {
        return FewDraws;
    }
    // The target holds the run's picture only if every draw of it was drawn. One the renderer
    // left out, while its pipeline or the source of its vertex shader was made in the
    // background, is not in it, and would be missing from every frame the image is put back
    // in, for as long as the list comes unchanged: Luigi's Mansion 2 sends the list of its
    // touch screen unchanged on the screen a mission is chosen on, and started with shader
    // caches that did not have its 373 draws that screen stayed black until a button was
    // pressed (the image was kept in the third or fourth frame, of a run that had all of them
    // left out). The run after this one is the same and is asked again.
    if (rasterizer->DrawsNotDrawn() != repeat.not_drawn_before) {
        return DrawLeftOut;
    }
    // Depth and stencil only where a draw wrote them: else they hold what they held before,
    // which the first draw's key has (or no draw went by)
    const bool keep_depth = repeat.with_depth && repeat.writes_depth;
    // Room for one more kept image: one whose list has not come for a while gives way, if there
    // is one
    const auto kept_count =
        std::ranges::count_if(repeat.records, [](const ListRepeat::Record& r) { return r.kept; });
    if (kept_count >= static_cast<std::ptrdiff_t>(ListRepeat::MOST_KEPT)) {
        ListRepeat::Record* oldest = nullptr;
        for (ListRepeat::Record& r : repeat.records) {
            if (r.kept && (oldest == nullptr || r.used < oldest->used)) {
                oldest = &r;
            }
        }
        if (oldest->used + ListRepeat::RECENT >= repeat.clock) {
            if (!repeat.no_room_told) {
                repeat.no_room_told = true;
                LOG_INFO(HW_GPU,
                         "List {:08X}: no room to keep its result, {} kept of lists all "
                         "sent lately",
                         record.addr, kept_count);
            }
            return NoRoom;
        }
        oldest->kept = false;
        rasterizer->ReleaseListResult(static_cast<u32>(oldest - repeat.records.data()));
    }
    // Within the memory set aside: kept results of lists that have not come for a little while
    // give way, the oldest first, then those that leave out fewer draws than this one would
    while (!rasterizer->ListResultFits(slot, repeat.area, keep_depth)) {
        ListRepeat::Record* oldest = nullptr;
        ListRepeat::Record* smallest = nullptr;
        for (ListRepeat::Record& r : repeat.records) {
            if (!r.kept || &r == &record) {
                continue;
            }
            if (r.used + ListRepeat::IN_USE < repeat.clock &&
                (oldest == nullptr || r.used < oldest->used)) {
                oldest = &r;
            }
            if (r.kept_draws < draws &&
                (smallest == nullptr || r.kept_draws < smallest->kept_draws)) {
                smallest = &r;
            }
        }
        ListRepeat::Record* const giving_way = oldest != nullptr ? oldest : smallest;
        if (giving_way == nullptr) {
            return OverBudget;
        }
        giving_way->kept = false;
        rasterizer->ReleaseListResult(static_cast<u32>(giving_way - repeat.records.data()));
    }
    if (!rasterizer->CaptureListResult(slot, repeat.area, keep_depth)) {
        return CaptureFailed;
    }
    record.kept = true;
    record.kept_draws = draws;
    record.area = repeat.area;
    record.with_depth = repeat.with_depth;
    record.keep_depth = keep_depth;
    if (!keep_depth) {
        repeat.kept_colour_only.fetch_add(1, std::memory_order_relaxed);
    }
    // What the geometry shader's draws so far left, as they left it
    record.kept_gs = repeat.used_gs;
    if (repeat.used_gs) {
        record.kept_gs_b15 = gs_setup.uniforms.b[15];
        if (!record.kept_gs_unit) {
            record.kept_gs_unit = std::make_shared<GeometryShaderUnit>();
        }
        *record.kept_gs_unit = gs_unit;
    }
    repeat.kept_results.fetch_add(1, std::memory_order_relaxed);
    return Same;
}

void PicaCore::NoteTransfer() {
    ListRepeat& repeat = *list_repeat;
    repeat.role_counts.clear();
    repeat.transfer_clock = repeat.clock;
}

std::optional<u64> PicaCore::ListRole(const u8* head, u32 size) const {
    constexpr u32 depth_at = PICA_REG_INDEX(framebuffer.framebuffer.depth_buffer_address);
    constexpr u32 colour_at = PICA_REG_INDEX(framebuffer.framebuffer.color_buffer_address);
    constexpr u32 size_at = colour_at + 1;
    constexpr u32 view_x_at = PICA_REG_INDEX(rasterizer.viewport_size_x);
    constexpr u32 view_y_at = PICA_REG_INDEX(rasterizer.viewport_size_y);
    constexpr u32 draw_at = PICA_REG_INDEX(pipeline.trigger_draw);
    constexpr u32 draw_indexed_at = PICA_REG_INDEX(pipeline.trigger_draw_indexed);
    constexpr u32 jump_at = PICA_REG_INDEX(pipeline.command_buffer.trigger[0]);
    static_assert(colour_at == depth_at + 1);
    const auto& reg_array = regs.internal.reg_array;
    std::array<u32, 5> where{reg_array[depth_at], reg_array[colour_at], reg_array[size_at],
                             reg_array[view_x_at], reg_array[view_y_at]};
    const u32* const words = reinterpret_cast<const u32*>(head);
    const u32 length = size / sizeof(u32);
    u32 at = 0;
    while (at + 1 < length) {
        const u32 first = words[at];
        const CommandHeader header{words[at + 1]};
        at += 2;
        const u32 mask = ExpandBitsToBytes[header.parameter_mask];
        const u32 count = header.extra_data_length;
        for (u32 i = 0; i <= count; i++) {
            if (i > 0 && at >= length) {
                return 0;
            }
            const u32 id = header.cmd_id + (header.group_commands ? i : 0);
            const u32 value = i == 0 ? first : words[at++];
            switch (id) {
            case depth_at:
            case colour_at:
            case size_at:
                where[id - depth_at] = (where[id - depth_at] & ~mask) | (value & mask);
                break;
            case view_x_at:
                where[3] = (where[3] & ~mask) | (value & mask);
                break;
            case view_y_at:
                where[4] = (where[4] & ~mask) | (value & mask);
                break;
            case draw_at:
            case draw_indexed_at:
                return Common::HashCombine(u64{where[0]}, u64{where[1]}, u64{where[2]},
                                           u64{where[3]}, u64{where[4]}) |
                       1;
            case jump_at:
            case jump_at + 1:
                return 0;
            default:
                break;
            }
        }
        at += at % 2;
    }
    // (A list whose last command runs on past its end is followed as one that may draw)
    return at <= length ? std::nullopt : std::optional<u64>{0};
}

namespace {
/// What PriorRules go by: every write to a stretch, the emulated GPU's and the game's (both
/// counts only grow, so their sum is the same only where neither changed)
u32 ContentWrites(const Memory::MemorySystem& memory, PAddr addr, u32 size) {
    return memory.GpuWriteCount(addr, size) + memory.CpuWriteCount(addr, size);
}
} // namespace

void PicaCore::NoteMemoryFill(PAddr start, PAddr end, u32 value, u32 mode) {
    ListRepeat& repeat = *list_repeat;
    if (end <= start) {
        return;
    }
    repeat.fills[repeat.next_fill] = {start, end, value, mode,
                                      ContentWrites(memory, start, end - start)};
    repeat.next_fill = (repeat.next_fill + 1) % static_cast<u32>(repeat.fills.size());
}

/**
 * The rules that tell what the area of a list's target held before its first draw, so that a
 * run whose draws leave part of it as it was can still be put back: what it held is part of the
 * first draw's key. Colour and depth are told apart (games clear them with fills of their own).
 * Each rule gives a key for what was there, or does not apply; the first that applies is taken.
 * A rule for another case is added here and to PicaCore::PriorRule.
 */
struct PicaCore::PriorRules {
    /// The buffers of the target the registers name now, and the area of it the list's draws
    /// can reach (in the viewport's terms)
    struct Buffer {
        PAddr addr;
        u32 bytes;
        bool overwritten;
        Common::Rectangle<s32> area;
    };

    /// The first draw makes all of its area over: nothing of before is left to know
    static std::optional<u64> FirstDraw(PicaCore&, const Buffer& buffer) {
        return buffer.overwritten ? std::optional<u64>{0} : std::nullopt;
    }

    /// A memory fill made all of the buffer over, and the emulated GPU wrote nothing there
    /// since: it holds the fill's value throughout
    static std::optional<u64> Fill(PicaCore& pica, const Buffer& buffer) {
        if (buffer.addr == 0 || buffer.bytes == 0) {
            return std::nullopt;
        }
        for (const ListRepeat::Fill& fill : pica.list_repeat->fills) {
            if (fill.end > fill.start && fill.start <= buffer.addr &&
                u64{buffer.addr} + buffer.bytes <= fill.end &&
                ContentWrites(pica.memory, fill.start, fill.end - fill.start) == fill.count_after) {
                return Common::HashCombine(u64{fill.start}, u64{fill.end}, u64{fill.value},
                                           u64{fill.mode});
            }
        }
        return std::nullopt;
    }

    /// A run of a list whose draws were all keyed drew in the buffer last, over all of the area
    /// (outside its own area it left what was there, which is not known), and the emulated GPU
    /// wrote nothing there since: the area holds what those keys tell
    static std::optional<u64> ListResult(PicaCore& pica, const Buffer& buffer) {
        if (buffer.addr == 0 || buffer.bytes == 0) {
            return std::nullopt;
        }
        for (const ListRepeat::Result& result : pica.list_repeat->results) {
            const bool colour = result.colour == buffer.addr && result.colour_bytes == buffer.bytes;
            const bool depth = result.depth_known && result.depth == buffer.addr &&
                               result.depth_bytes == buffer.bytes;
            if (result.key == 0 || (!colour && !depth) || buffer.area.left < result.area.left ||
                buffer.area.right > result.area.right || buffer.area.bottom < result.area.bottom ||
                buffer.area.top > result.area.top ||
                ContentWrites(pica.memory, buffer.addr, buffer.bytes) !=
                    (colour ? result.colour_count : result.depth_count)) {
                continue;
            }
            return Common::HashCombine(result.key, u64{colour ? 1u : 2u});
        }
        return std::nullopt;
    }

    /// The first rule that tells what the buffer held, and which (PicaCore::PriorRule)
    static std::optional<std::pair<u64, u32>> Known(PicaCore& pica, const Buffer& buffer) {
        using Rule = std::optional<u64> (*)(PicaCore&, const Buffer&);
        static constexpr std::array<Rule, PriorRuleCount> rules{&FirstDraw, &Fill, &ListResult};
        for (u32 rule = 0; rule < rules.size(); rule++) {
            if (const auto key = rules[rule](pica, buffer)) {
                return std::pair{Common::HashCombine(*key, u64{rule}), rule};
            }
        }
        return std::nullopt;
    }
};

Common::Rectangle<s32> PicaCore::RepeatDrawArea() const {
    const auto& rasterizer_regs = regs.internal.rasterizer;
    Common::Rectangle<s32> area = rasterizer_regs.GetViewportRect();
    if (rasterizer_regs.scissor_test.mode == RasterizerRegs::ScissorMode::Include) {
        const auto& scissor = rasterizer_regs.scissor_test;
        area.left = std::max<s32>(area.left, static_cast<s32>(scissor.x1.Value()));
        area.bottom = std::max<s32>(area.bottom, static_cast<s32>(scissor.y1.Value()));
        area.right = std::min<s32>(area.right, static_cast<s32>(scissor.x2.Value()) + 1);
        area.top = std::min<s32>(area.top, static_cast<s32>(scissor.y2.Value()) + 1);
    }
    return area;
}

void PicaCore::NoteListResult(u32 slot) {
    ListRepeat& repeat = *list_repeat;
    const ListRepeat::Record& record = repeat.records[slot];
    if (record.keys.empty() || record.colour_addr == 0 || record.colour_bytes == 0) {
        return;
    }
    u64 key = Common::HashCombine(u64{record.colour_addr}, u64{record.depth_addr});
    for (const u64 draw : record.keys) {
        key = Common::HashCombine(key, draw);
    }
    ListRepeat::Result& result = repeat.results[repeat.next_result];
    repeat.next_result = (repeat.next_result + 1) % static_cast<u32>(repeat.results.size());
    result = {
        .key = key | 1,
        .area = record.area,
        .colour = record.colour_addr,
        .colour_bytes = record.colour_bytes,
        .colour_count = ContentWrites(memory, record.colour_addr, record.colour_bytes),
        .depth_known = record.with_depth && record.depth_addr != 0 && record.depth_bytes != 0,
        .depth = record.depth_addr,
        .depth_bytes = record.depth_bytes,
        .depth_count = ContentWrites(memory, record.depth_addr, record.depth_bytes),
    };
}

std::optional<u64> PicaCore::PriorContentKey(Facts& facts, const Common::Rectangle<s32>& area,
                                             bool& with_depth) {
    ListRepeat& repeat = *list_repeat;
    const auto& framebuffer = regs.internal.framebuffer.framebuffer;
    const u32 pixels = framebuffer.GetWidth() * framebuffer.GetHeight();
    const bool covers = facts.CoversViewportExactly();
    const PriorRules::Buffer colour{
        framebuffer.GetColorBufferPhysicalAddress(),
        pixels * FramebufferRegs::BytesPerColorPixel(framebuffer.color_format),
        facts.MayOverwriteColour() && covers, area};
    const PriorRules::Buffer depth{
        framebuffer.GetDepthBufferPhysicalAddress(),
        pixels * FramebufferRegs::BytesPerDepthPixel(framebuffer.depth_format),
        facts.MayOverwriteDepth() && covers, area};
    const auto colour_known = PriorRules::Known(*this, colour);
    if (!colour_known) {
        return std::nullopt;
    }
    u64 key = colour_known->first;
    const auto depth_known = PriorRules::Known(*this, depth);
    with_depth = depth_known.has_value();
    if (depth_known) {
        key = Common::HashCombine(key, depth_known->first, u64{0x6470});
    }
    if (!repeat.checking) {
        repeat.prior_colour[colour_known->second].fetch_add(1, std::memory_order_relaxed);
        if (depth_known) {
            repeat.prior_depth[depth_known->second].fetch_add(1, std::memory_order_relaxed);
        }
    }
    return key;
}
bool PicaCore::RunListChecking(const u8* head, u32 size) {
    ListRepeat& repeat = *list_repeat;
    ListRepeat::Record& record = *repeat.record;
    if (!repeat.snapshot) {
        repeat.snapshot = std::make_unique<ListRepeat::Snapshot>();
    }
    // What the run changes of the state, to put it back should the list be different
    ListRepeat::Snapshot& state = *repeat.snapshot;
    state.regs = regs;
    state.dirty_regs = dirty_regs;
    state.gs_unit = gs_unit;
    state.vs_setup = vs_setup;
    state.gs_setup = gs_setup;
    state.proctex = proctex;
    state.lighting = lighting;
    state.fog = fog;
    state.input_default_attributes = input_default_attributes;
    state.immediate = immediate;
    state.delay_generator = delay_generator;
    state.primitive_assembler = primitive_assembler;
    state.called_next = called_next;
    state.lighting_lut_writes = lighting_lut_writes;

    repeat.checking = true;
    repeat.at = 0;
    repeat.gs_seen = false;
    repeat.different = false;
    repeat.held.clear();
    repeat.textures.clear();
    repeat.vertices = 0;
    repeat.texture_bytes = 0;
    cmd_list.Reset(record.addr, head, size);
    RunCommands();
    repeat.checking = false;
    if (repeat.switched) {
        // Put back up to where the list goes on changing, and drawn from there
        repeat.switched = false;
        record.check_failures = 0;
        return true;
    }

    bool same =
        !repeat.different && repeat.at == record.keys.size() && primitive_assembler.IsEmpty();
    if (same &&
        (Common::TraceMarkers::Experiments4() & Common::TraceMarkers::VerifyListRepeat) != 0 &&
        (repeat.verify_turn++ % 4) == 0) {
        // Drawn after all, and compared with what would have been put back (ProcessCmdList)
        repeat.verify_pending = true;
        same = false;
    }
    if (same) {
        if (work_rules != nullptr) {
            work_rules->OtherWork();
        }
        same = rasterizer->RestoreListResult(static_cast<u32>(&record - repeat.records.data()),
                                             record.area, record.keep_depth);
        if (!same) {
            repeat.not_put_back.fetch_add(1, std::memory_order_relaxed);
            rasterizer->ReleaseListResult(static_cast<u32>(&record - repeat.records.data()));
            record.kept = false;
        }
    }
    if (same) {
        for (const auto& [id, delay] : repeat.held) {
            signal_interrupt(id, delay);
        }
        repeat.held.clear();
        record.check_failures = 0;
        if (record.kept_gs && record.kept_gs_unit) {
            gs_setup.uniforms.b[15] = record.kept_gs_b15;
            gs_setup.uniforms_dirty = true;
            gs_unit = *record.kept_gs_unit;
        }
        NoteListResult(static_cast<u32>(&record - repeat.records.data()));
        repeat.repeated.fetch_add(1, std::memory_order_relaxed);
        repeat.draws_left_out.fetch_add(static_cast<u32>(repeat.at), std::memory_order_relaxed);
        if (ListRepeat::IsBottomScreen(record.area)) {
            repeat.bottom_repeated.fetch_add(1, std::memory_order_relaxed);
            repeat.bottom_draws_left_out.fetch_add(static_cast<u32>(repeat.at),
                                                   std::memory_order_relaxed);
        }
        CITRA_FRAME_DUMP("list repeated: {} draws not made", repeat.at);
        return true;
    }

    // Different: the state goes back to what it was, and the list is carried out as usual
    regs = state.regs;
    dirty_regs = state.dirty_regs;
    gs_unit = state.gs_unit;
    vs_setup = state.vs_setup;
    gs_setup = state.gs_setup;
    proctex = state.proctex;
    lighting = state.lighting;
    fog = state.fog;
    input_default_attributes = state.input_default_attributes;
    immediate = state.immediate;
    delay_generator = state.delay_generator;
    primitive_assembler = state.primitive_assembler;
    called_next = state.called_next;
    lighting_lut_writes = state.lighting_lut_writes;
    // (Uniforms the rasterizer saw before the list are what is back: told to look again)
    vs_setup.uniforms_dirty = true;
    vs_setup.uniforms_epoch++;
    gs_setup.uniforms_dirty = true;
    gs_setup.uniforms_epoch++;
    repeat.held.clear();
    if (repeat.verify_pending) {
        return false;
    }
    repeat.different_runs.fetch_add(1, std::memory_order_relaxed);
    rasterizer->ReleaseListResult(static_cast<u32>(&record - repeat.records.data()));
    record.kept = false;
    // A list found different when checked is not kept again at once, and the longer the more
    // often that happened: keeping it costs a copy each time
    record.check_failures = std::min<u32>(record.check_failures + 1, 5);
    record.record_after = repeat.clock + (u64{4} << (2 * record.check_failures));
    return false;
}

bool PicaCore::RepeatOnDraw(bool is_indexed, Facts& facts) {
    ListRepeat& repeat = *list_repeat;
    const auto& r = regs.internal;
    if (repeat.checking) {
        ListRepeat::Record& record = *repeat.record;
        if (!repeat.different && repeat.at == record.kept_draws &&
            record.kept_draws < record.keys.size()) {
            // The draws so far are those the kept image is of: it is put back, and this draw
            // and the rest of the list are drawn as usual. (To check: drawn from the start,
            // and compared with the image at this draw.)
            if ((Common::TraceMarkers::Experiments4() & Common::TraceMarkers::VerifyListRepeat) !=
                    0 &&
                (repeat.verify_turn++ % 4) == 0) {
                repeat.verify_pending = true;
                repeat.different = true;
                return true;
            }
            const u32 slot = static_cast<u32>(&record - repeat.records.data());
            if (work_rules != nullptr) {
                work_rules->OtherWork();
            }
            if (!rasterizer->RestoreListResult(slot, record.area, record.keep_depth)) {
                repeat.not_put_back.fetch_add(1, std::memory_order_relaxed);
                repeat.different = true;
                return true;
            }
            if (record.kept_gs && record.kept_gs_unit) {
                gs_setup.uniforms.b[15] = record.kept_gs_b15;
                gs_setup.uniforms_dirty = true;
                gs_unit = *record.kept_gs_unit;
            }
            for (const auto& [id, delay] : repeat.held) {
                signal_interrupt(id, delay);
            }
            repeat.held.clear();
            repeat.repeated.fetch_add(1, std::memory_order_relaxed);
            repeat.draws_left_out.fetch_add(record.kept_draws, std::memory_order_relaxed);
            if (ListRepeat::IsBottomScreen(record.area)) {
                repeat.bottom_repeated.fetch_add(1, std::memory_order_relaxed);
                repeat.bottom_draws_left_out.fetch_add(record.kept_draws,
                                                       std::memory_order_relaxed);
            }
            CITRA_FRAME_DUMP("list repeated: {} draws not made, the rest drawn", record.kept_draws);
            repeat.switched = true;
            repeat.checking = false;
            repeat.record = nullptr;
            return false;
        }
        // As a draw carried out would
        delay_generator.AddVertices(r.pipeline.num_vertices, r.pipeline.triangle_topology);
        if (repeat.different) {
            return true;
        }
        u64 key{};
        bool made = repeat.at < repeat.record->keys.size() && primitive_assembler.IsEmpty() &&
                    RepeatDrawKey(is_indexed, key);
        if (made && repeat.at == 0) {
            bool with_depth = false;
            const std::optional<u64> before = PriorContentKey(facts, RepeatDrawArea(), with_depth);
            made = before.has_value() && with_depth == repeat.record->with_depth;
            key = Common::HashCombine(key, before.value_or(0));
        }
        if (!made || key != repeat.record->keys[repeat.at]) {
            repeat.different = true;
            // Where the check found the run different, told the first time for each list
            const PAddr list = repeat.record->addr;
            if (repeat.told.size() < 64 &&
                std::ranges::find(repeat.told, std::pair{list, u32{Differed}}) ==
                    repeat.told.end()) {
                repeat.told.emplace_back(list, u32{Differed});
                std::string differ;
                if (repeat.at < repeat.record->key_parts.size() && key != 0) {
                    for (u32 part = 0; part < ListRepeat::KEY_PARTS; part++) {
                        if (repeat.parts[part] != repeat.record->key_parts[repeat.at][part]) {
                            differ += fmt::format(" {}", part);
                        }
                    }
                }
                LOG_INFO(HW_GPU,
                         "List {:08X} checked and different at draw {} of {}: assembler {}, "
                         "key {}, parts{}",
                         list, repeat.at, repeat.record->keys.size(),
                         primitive_assembler.IsEmpty() ? "empty" : "busy",
                         key == 0 ? "not made" : "made", differ);
            }
            return true;
        }
        repeat.at++;
        return true;
    }
    if (repeat.first_view) {
        // Where the list draws first, kept whatever becomes of the run: what screen it is for
        repeat.first_view = false;
        repeat.view = r.rasterizer.GetViewportRect();
        repeat.view_color = r.framebuffer.framebuffer.GetColorBufferPhysicalAddress();
    }
    if (!repeat.repeatable) {
        return false;
    }
    const auto stop = [&repeat](u32 why) {
        repeat.why_text += fmt::format(" (stopped at draw {})", repeat.keys.size());
        repeat.repeatable = false;
        repeat.keys.clear();
        repeat.key_parts.clear();
        repeat.why = why;
        return false;
    };
    // One target, an area of it that the first draw overwrites, and every draw within it
    const auto& framebuffer = r.framebuffer.framebuffer;
    const auto& merger = r.framebuffer.output_merger;
    if (r.framebuffer.IsShadowRendering() || framebuffer.IsFlipped()) {
        return stop(ShadowOrFlipped);
    }
    if (!primitive_assembler.IsEmpty()) {
        return stop(AssemblerBusy);
    }
    const auto scissor_mode = r.rasterizer.scissor_test.mode.Value();
    if (scissor_mode != RasterizerRegs::ScissorMode::Include &&
        scissor_mode != RasterizerRegs::ScissorMode::Disabled) {
        return stop(ScissorExcluding);
    }
    const Common::Rectangle<s32> area = RepeatDrawArea();
    const bool uses_depth =
        merger.depth_test_enable || merger.depth_write_enable || merger.stencil_test.enable;
    u64 prior = 0;
    if (repeat.first) {
        // What the draws do not make over of the area has to be known: what a fill left there
        bool with_depth = false;
        const std::optional<u64> before = PriorContentKey(facts, area, with_depth);
        if (!before) {
            return stop(!facts.MayOverwriteColour() ? FirstNotOverwriting : FirstNotCovering);
        }
        prior = *before;
        repeat.first = false;
        repeat.area = area;
        repeat.color = framebuffer.GetColorBufferPhysicalAddress();
        repeat.depth = framebuffer.GetDepthBufferPhysicalAddress();
        repeat.color_bytes = framebuffer.GetWidth() * framebuffer.GetHeight() *
                             FramebufferRegs::BytesPerColorPixel(framebuffer.color_format);
        repeat.depth_bytes = framebuffer.GetWidth() * framebuffer.GetHeight() *
                             FramebufferRegs::BytesPerDepthPixel(framebuffer.depth_format);
        repeat.color_format = static_cast<u32>(framebuffer.color_format.Value());
        repeat.depth_format = static_cast<u32>(framebuffer.depth_format.Value());
        repeat.target_width = framebuffer.GetWidth();
        repeat.target_height = framebuffer.GetHeight();
        // Depth and stencil are kept too where the first draw makes all of them over or a fill
        // did; where neither, no draw of the list may go by them
        repeat.with_depth = with_depth;
    } else {
        if (framebuffer.GetColorBufferPhysicalAddress() != repeat.color ||
            framebuffer.GetDepthBufferPhysicalAddress() != repeat.depth ||
            static_cast<u32>(framebuffer.color_format.Value()) != repeat.color_format ||
            static_cast<u32>(framebuffer.depth_format.Value()) != repeat.depth_format ||
            framebuffer.GetWidth() != repeat.target_width ||
            framebuffer.GetHeight() != repeat.target_height) {
            return stop(OtherTarget);
        }
        if (area.left < repeat.area.left || area.right > repeat.area.right ||
            area.bottom < repeat.area.bottom || area.top > repeat.area.top) {
            return stop(OutsideArea);
        }
    }
    if (uses_depth && !repeat.with_depth) {
        return stop(DepthNotKept);
    }
    // At the end of the draws that stayed the same the last time: their image is kept (or, to
    // check, compared with the one kept), the draws shaded here so far drawn first
    ListRepeat::Record& record = *repeat.record;
    const u32 index = static_cast<u32>(repeat.keys.size());
    const u32 slot = static_cast<u32>(&record - repeat.records.data());
    if (index > 0 && repeat.verify_pending && record.kept && index == record.kept_draws &&
        record.kept_draws < record.keys.size()) {
        FlushSoftwareBatch();
        repeat.verify_pending = false;
        VerifyKeptImage(record.addr, slot);
    } else if (index > 0 && !record.kept && repeat.kept_during == 0 && index == record.stable) {
        FlushSoftwareBatch();
        if (KeepRunImage(slot, index) == Same) {
            repeat.kept_during = index;
        }
    }
    u64 key{};
    if (!RepeatDrawKey(is_indexed, key)) {
        return stop(repeat.why);
    }
    if (repeat.keys.empty()) {
        key = Common::HashCombine(key, prior);
    }
    repeat.keys.push_back(key);
    repeat.key_parts.push_back(repeat.parts);
    // (as the software rasterizer writes them: depth where its write is on, stencil where the
    // test is, both only where the target lets them be written)
    repeat.writes_depth =
        repeat.writes_depth || (framebuffer.allow_depth_stencil_write != 0 &&
                                (merger.depth_write_enable || merger.stencil_test.enable));
    return false;
}

bool PicaCore::RepeatDrawKey(bool is_indexed, u64& key) {
    ListRepeat& repeat = *list_repeat;
    const auto fail = [&repeat](u32 why) {
        repeat.why = why;
        return false;
    };
    const auto& r = regs.internal;
    const auto& pipeline = r.pipeline;
    const u32 count = pipeline.num_vertices;
    repeat.vertices += count;
    if (count == 0 || repeat.vertices > ListRepeat::MOST_VERTICES) {
        return fail(TooManyVertices);
    }
    // Every register: what the draw goes by is somewhere in them. The key is made of parts, so
    // that where two runs differ can be told: the registers in twelve blocks, the programs and
    // their uniforms, the tables, the vertex data and the textures.
    std::array<u64, ListRepeat::KEY_PARTS>& parts = repeat.parts;
    // Left out of them: what only uploads data that is keyed on its own (programs, uniforms,
    // tables, default attributes), the interrupt and command buffer registers, and what a part
    // that is switched off would go by (the lights of a draw without lighting, a texture unit
    // that is off, the procedural texture). What a list draws after the scene then does not
    // change with the lights the scene left set (Monster Hunter's panel, while one plays).
    std::array<u32, RegsInternal::NUM_REGS> masked = r.reg_array;
    const auto clear = [&masked](std::size_t first, std::size_t bytes) {
        std::fill_n(masked.begin() + first, bytes / sizeof(u32), 0u);
    };
    clear(0, PICA_REG_INDEX(rasterizer) * sizeof(u32));
    clear(PICA_REG_INDEX(pipeline.command_buffer), sizeof(r.pipeline.command_buffer));
    clear(PICA_REG_INDEX(pipeline.vs_default_attributes_setup),
          sizeof(r.pipeline.vs_default_attributes_setup));
    for (const std::size_t unit : {PICA_REG_INDEX(gs), PICA_REG_INDEX(vs)}) {
        const std::size_t base = unit - PICA_REG_INDEX(vs);
        clear(base + PICA_REG_INDEX(vs.uniform_setup), sizeof(r.vs.uniform_setup));
        clear(base + PICA_REG_INDEX(vs.program), sizeof(r.vs.program));
        clear(base + PICA_REG_INDEX(vs.swizzle_patterns), sizeof(r.vs.swizzle_patterns));
    }
    clear(PICA_REG_INDEX(lighting.lut_config), sizeof(r.lighting.lut_config));
    clear(PICA_REG_INDEX(lighting.lut_data), sizeof(r.lighting.lut_data));
    clear(PICA_REG_INDEX(texturing.fog_lut_offset), sizeof(u32));
    clear(PICA_REG_INDEX(texturing.fog_lut_data), sizeof(r.texturing.fog_lut_data));
    clear(PICA_REG_INDEX(texturing.proctex_lut_config), sizeof(r.texturing.proctex_lut_config));
    clear(PICA_REG_INDEX(texturing.proctex_lut_data), sizeof(r.texturing.proctex_lut_data));
    if (r.lighting.disable) {
        const u32 disable = masked[PICA_REG_INDEX(lighting.disable)];
        clear(PICA_REG_INDEX(lighting), sizeof(r.lighting));
        masked[PICA_REG_INDEX(lighting.disable)] = disable;
    }
    if (!r.texturing.main_config.texture3_enable) {
        clear(PICA_REG_INDEX(texturing.proctex),
              (PICA_REG_INDEX(texturing.proctex_lut_data) - PICA_REG_INDEX(texturing.proctex)) *
                      sizeof(u32) +
                  sizeof(r.texturing.proctex_lut_data));
    }
    if (!r.texturing.main_config.texture0_enable) {
        clear(PICA_REG_INDEX(texturing.texture0), sizeof(r.texturing.texture0));
        clear(PICA_REG_INDEX(texturing.texture0_format), sizeof(u32));
    }
    if (!r.texturing.main_config.texture1_enable) {
        clear(PICA_REG_INDEX(texturing.texture1), sizeof(r.texturing.texture1));
        clear(PICA_REG_INDEX(texturing.texture1_format), sizeof(u32));
    }
    if (!r.texturing.main_config.texture2_enable) {
        clear(PICA_REG_INDEX(texturing.texture2), sizeof(r.texturing.texture2));
        clear(PICA_REG_INDEX(texturing.texture2_format), sizeof(u32));
    }
    // Where the vertex and index data are: what the draw reads there is keyed below, byte for
    // byte, so that a list whose data moves along with it in memory (Metal Gear Solid writes
    // its touch screen's lists a little further on every frame) is still the same
    clear(PICA_REG_INDEX(pipeline.vertex_attributes.base_address), sizeof(u32));
    constexpr u32 loader_words =
        sizeof(r.pipeline.vertex_attributes.attribute_loaders[0]) / sizeof(u32);
    for (u32 loader = 0; loader < 12; loader++) {
        clear(PICA_REG_INDEX(pipeline.vertex_attributes.attribute_loaders[0].data_offset) +
                  loader * loader_words,
              sizeof(u32));
    }
    masked[PICA_REG_INDEX(pipeline.index_array)] &= 0xF0000000u; // (the format stays)
    constexpr u32 BLOCK = RegsInternal::NUM_REGS / 12;
    for (u32 block = 0; block < 12; block++) {
        parts[block] = Common::ComputeHash64(&masked[block * BLOCK], BLOCK * sizeof(u32));
    }
    u64 h = 0;
    // The programs, and what they read of their uniforms: program, bools and ints, floats
    const auto shader = [&](ShaderSetup& setup, u32 main, bool mask_b15, u32 part) {
        auto bools = setup.uniforms.b;
        if (mask_b15) {
            bools[15] = false;
        }
        parts[part] = Common::HashCombine(setup.GetProgramCodeHash(), setup.GetSwizzleDataHash());
        parts[part + 1] =
            Common::HashCombine(Common::ComputeHash64(&bools, sizeof(bools)),
                                Common::ComputeHash64(&setup.uniforms.i, sizeof(setup.uniforms.i)));
        const std::array<u64, 2> read = ProgramUniformsRead(setup, main);
        u64 floats = 0;
        for (u32 i = 0; i < setup.uniforms.f.size(); i++) {
            if (((read[i / 64] >> (i % 64)) & 1) != 0) {
                floats =
                    Common::HashCombine(floats, Common::ComputeHash64(&setup.uniforms.f[i],
                                                                      sizeof(setup.uniforms.f[i])));
            }
        }
        parts[part + 2] = floats;
    };
    parts[15] = parts[16] = parts[17] = 0;
    parts[22] = parts[23] = parts[24] = parts[25] = 0;
    // A small draw the host shades: what its vertex shader gives, worked out here, rather than
    // the program and what it reads (a quad that clears the screen whose shader also reads the
    // scene's uniforms, of no effect on its corners, would otherwise change with the camera)
    const bool by_outputs =
        pipeline.use_gs == PipelineRegs::UseGS::No && count <= 16 && primitive_assembler.IsEmpty();
    std::optional<u64> outputs;
    if (by_outputs) {
        outputs = SmallDrawOutputs(is_indexed);
    }
    if (outputs) {
        parts[12] = *outputs;
        parts[13] = parts[14] = 0;
    } else {
        shader(vs_setup, r.vs.main_offset, false, 12);
    }
    if (pipeline.use_gs != PipelineRegs::UseGS::No) {
        // Only the mode that hands vertices to the shader's inputs: the others put them in its
        // float uniforms, which then hold what the draws carried out before left there
        if (pipeline.gs_config.mode != PipelineRegs::GSMode::Point) {
            return fail(GsUniformInput);
        }
        if (!geometry_pipeline.IsEmpty()) {
            return fail(GsBusyAtEnd);
        }
        repeat.used_gs = true;
        // The pipeline sets b15 after every invocation and the shader unit keeps its registers
        // from one to the next: what the draws before in the list left there is told by their
        // keys. Before the first such draw they are what the list began with, keyed here.
        const bool first_gs = !repeat.gs_seen;
        repeat.gs_seen = true;
        shader(gs_setup, r.gs.main_offset, !first_gs, 15);
        if (first_gs) {
            // What the shader unit holds as the list begins: its temporaries, its outputs, its
            // address registers, conditions and inputs, its emitter
            const GeometryShaderUnit& unit = gs_unit;
            // (of its temporaries only those the program can read before it writes them: what
            // other lists' geometry left in the rest is of no matter)
            const u32 read_first = GsTemporariesReadFirst();
            for (u32 reg = 0; reg < unit.temporary.size(); reg++) {
                if (((read_first >> reg) & 1) != 0) {
                    parts[22] = Common::HashCombine(
                        parts[22],
                        Common::ComputeHash64(&unit.temporary[reg], sizeof(unit.temporary[reg])));
                }
            }
            parts[23] =
                Common::HashCombine(Common::ComputeHash64(unit.output.data(), sizeof(unit.output)),
                                    u64{unit.output_bank});
            parts[24] = Common::HashCombine(
                Common::ComputeHash64(unit.address_registers, sizeof(unit.address_registers)),
                Common::ComputeHash64(unit.conditional_code, sizeof(unit.conditional_code)),
                Common::ComputeHash64(unit.input.data(), sizeof(unit.input)));
            parts[25] = Common::HashCombine(
                u64{unit.emitter.emit_state.raw}, u64{unit.emitter.output_mask},
                Common::ComputeHash64(unit.emitter.buffer.data(), sizeof(unit.emitter.buffer)));
        }
    }
    parts[18] = Common::ComputeHash64(&input_default_attributes, sizeof(input_default_attributes));
    // The tables
    if (!r.lighting.disable) {
        if (repeat.lut_hash_writes != lighting_lut_writes) {
            repeat.lut_hash = Common::ComputeHash64(&lighting.luts, sizeof(lighting.luts));
            repeat.lut_hash_writes = lighting_lut_writes;
        }
        h = Common::HashCombine(h, repeat.lut_hash);
    }
    if (r.texturing.fog_mode != TexturingRegs::FogMode::None) {
        h = Common::HashCombine(h, Common::ComputeHash64(&fog.lut, sizeof(fog.lut)));
    }
    if (r.texturing.main_config.texture3_enable) {
        const auto* first = reinterpret_cast<const u8*>(&proctex.noise_table);
        const auto* end = reinterpret_cast<const u8*>(&proctex.color_diff_table) +
                          sizeof(proctex.color_diff_table);
        h = Common::HashCombine(h, Common::ComputeHash64(first, end - first));
    }
    parts[19] = std::exchange(h, 0);

    // The vertex and index data, as the draw reads them
    const auto& attributes = pipeline.vertex_attributes;
    const PAddr base = attributes.GetPhysicalBaseAddress();
    u32 lowest = pipeline.vertex_offset;
    u32 highest = pipeline.vertex_offset + count - 1;
    if (is_indexed) {
        const bool index_u16 = static_cast<u32>(pipeline.index_array.format.Value()) != 0;
        const PAddr index_addr = base + pipeline.index_array.offset;
        const u32 index_bytes = count * (index_u16 ? 2 : 1);
        if (memory.PhysicalBytesFrom(index_addr) < index_bytes) {
            return fail(IndexData);
        }
        const u8* indices = memory.GpuRead(index_addr, index_bytes);
        if (indices == nullptr) {
            return fail(IndexData);
        }
        memory.NoteGpuReference(index_addr, index_bytes, Memory::GpuReference::IndexData);
        h = Common::HashCombine(h, Common::ComputeHash64(indices, index_bytes));
        if (index_u16) {
            const auto [least, most] = Common::FindMinMax(
                std::span<const u16>{reinterpret_cast<const u16*>(indices), count});
            lowest = least;
            highest = most;
        } else {
            const auto [least, most] = Common::FindMinMax(std::span<const u8>{indices, count});
            lowest = least;
            highest = most;
        }
    }
    for (const auto& loader : attributes.attribute_loaders) {
        if (loader.component_count == 0 || loader.byte_count == 0) {
            continue;
        }
        const PAddr addr = base + loader.data_offset + lowest * loader.byte_count;
        const u32 bytes = (highest - lowest + 1) * loader.byte_count;
        if (memory.PhysicalBytesFrom(addr) < bytes) {
            return fail(VertexData);
        }
        const u8* data = memory.GpuRead(addr, bytes);
        if (data == nullptr) {
            return fail(VertexData);
        }
        memory.NoteGpuReference(addr, bytes, Memory::GpuReference::VertexData);
        h = Common::HashCombine(h, Common::ComputeHash64(data, bytes));
    }
    parts[20] = std::exchange(h, 0);

    // The textures: what is in memory, and how often the GPU wrote there (what it renders is
    // newer than memory). The list's own target only where the draw reads what the list drew
    // itself before, inside the area the first draw overwrote.
    const auto& framebuffer = r.framebuffer.framebuffer;
    const PAddr own_color = framebuffer.GetColorBufferPhysicalAddress();
    const PAddr own_depth = framebuffer.GetDepthBufferPhysicalAddress();
    const u32 fb_width = framebuffer.GetWidth();
    const u32 fb_height = framebuffer.GetHeight();
    const u32 color_bytes =
        fb_width * fb_height * FramebufferRegs::BytesPerColorPixel(framebuffer.color_format);
    const u32 depth_bytes =
        fb_width * fb_height * FramebufferRegs::BytesPerDepthPixel(framebuffer.depth_format);
    const auto overlaps = [](PAddr a, u32 a_size, PAddr b, u32 b_size) {
        return a_size != 0 && b_size != 0 && u64{a} < u64{b} + b_size && u64{b} < u64{a} + a_size;
    };
    const bool first_draw = repeat.checking ? repeat.at == 0 : repeat.keys.empty();
    const Common::Rectangle<s32>& area = repeat.checking ? repeat.record->area : repeat.area;
    using TextureType = TexturingRegs::TextureConfig::TextureType;
    const auto textures = r.texturing.GetTextures();
    for (u32 unit = 0; unit < textures.size(); unit++) {
        const auto& texture = textures[unit];
        if (!texture.enabled) {
            continue;
        }
        const TextureType type = unit == 0 ? texture.config.type.Value() : TextureType::Texture2D;
        if (type == TextureType::Shadow2D || type == TextureType::ShadowCube) {
            return fail(ShadowTexture);
        }
        const u32 width = texture.config.width;
        const u32 height = texture.config.height;
        const u32 nibbles = TextureNibbles(texture.format);
        const u32 bytes = width * height * nibbles / 2;
        std::array<PAddr, 6> faces{texture.config.GetPhysicalAddress()};
        u32 face_count = 1;
        if (type == TextureType::TextureCube) {
            using Face = TexturingRegs::CubeFace;
            face_count = 6;
            for (u32 face = 0; face < 6; face++) {
                faces[face] = r.texturing.GetCubePhysicalAddress(static_cast<Face>(face));
            }
        }
        for (u32 face = 0; face < face_count; face++) {
            const PAddr addr = faces[face];
            if (overlaps(addr, bytes, own_depth, depth_bytes)) {
                return fail(OwnDepthRead);
            }
            if (overlaps(addr, bytes, own_color, color_bytes)) {
                // The target itself, the way the draw reads it (texture coordinate set)
                const u32 set = unit == 2 && r.texturing.main_config.texture2_use_coord1 ? 1 : unit;
                Common::Vec2<f32> low{};
                Common::Vec2<f32> high{};
                if (first_draw || type != TextureType::Texture2D || addr != own_color ||
                    width != fb_width || height != fb_height ||
                    nibbles * 4 !=
                        FramebufferRegs::BytesPerColorPixel(framebuffer.color_format) * 8 ||
                    !SmallDrawTextureSpan(is_indexed, set, low, high) || low.x < 0.f ||
                    low.y < 0.f || high.x > 1.f || high.y > 1.f) {
                    if (!repeat.checking) {
                        repeat.why_text += fmt::format(
                            "; unit {} reads the target {:08X} ({:08X} {}x{} format {}): first "
                            "{}, type {}, span {},{}-{},{}, {} vertices, gs {}",
                            unit, addr, own_color, width, height, static_cast<u32>(texture.format),
                            first_draw, static_cast<u32>(type), low.x, low.y, high.x, high.y,
                            regs.internal.pipeline.num_vertices,
                            static_cast<u32>(regs.internal.pipeline.use_gs.Value()));
                    }
                    return fail(OwnColourRead);
                }
                // A filtered read takes in the texel beside as well
                const bool linear =
                    texture.config.mag_filter == TexturingRegs::TextureConfig::Linear ||
                    texture.config.min_filter == TexturingRegs::TextureConfig::Linear;
                const f32 margin = linear ? 1.f : 0.f;
                if (low.x * width - margin < static_cast<f32>(area.left) ||
                    high.x * width + margin > static_cast<f32>(area.right) ||
                    low.y * height - margin < static_cast<f32>(area.bottom) ||
                    high.y * height + margin > static_cast<f32>(area.top)) {
                    return fail(OwnColourOutside);
                }
                h = Common::HashCombine(h, u64{0x6F776E}); // "own"
                continue;
            }
            const u32 writes = memory.GpuWriteCount(addr, bytes);
            u64 content{};
            const auto known = std::ranges::find_if(repeat.textures, [&](const auto& t) {
                return t.addr == addr && t.size == bytes && t.writes == writes;
            });
            if (known != repeat.textures.end()) {
                content = known->hash;
            } else {
                repeat.texture_bytes += bytes;
                if (bytes == 0 || repeat.texture_bytes > ListRepeat::MOST_TEXTURE_BYTES ||
                    memory.PhysicalBytesFrom(addr) < bytes) {
                    if (!repeat.checking) {
                        repeat.why_text += fmt::format(
                            "; unit {} texture {:08X} {}x{} format {} type {}: {} bytes, {} in "
                            "all, {} textures before, {} bytes in its memory",
                            unit, addr, width, height, static_cast<u32>(texture.format),
                            static_cast<u32>(type), bytes, repeat.texture_bytes,
                            repeat.textures.size(), memory.PhysicalBytesFrom(addr));
                    }
                    return fail(TooManyTextureBytes);
                }
                const u8* data = memory.GpuRead(addr, bytes);
                if (data == nullptr) {
                    return fail(TextureData);
                }
                memory.NoteGpuReference(addr, bytes, Memory::GpuReference::Texture);
                content = Common::HashCombine(Common::ComputeHash64(data, bytes), u64{writes});
                repeat.textures.push_back({addr, bytes, writes, content});
            }
            h = Common::HashCombine(h, content);
        }
    }
    parts[21] = h;
    key = Common::ComputeHash64(parts.data(), sizeof(parts));
    return true;
}

namespace {

/**
 * The temporaries a shader program can read before it has written all four of their components:
 * what the shader unit held in them before can make a difference to it. A bit for each of r0 to
 * r15. Arithmetic, multiply-add and comparisons are followed, IF (both parts), LOOP (its body,
 * which runs at least once) and CALL; a program that jumps or breaks out of a loop counts as
 * reading all of them.
 */
class TemporariesReadFirst {
public:
    TemporariesReadFirst(std::span<const u32> code_, std::span<const u32> swizzles_)
        : code{code_}, swizzles{swizzles_} {}

    u32 From(u32 main) {
        Walk(main, static_cast<u32>(code.size()), 0, 0);
        return gave_up ? 0xFFFF : read_first;
    }

private:
    /// Goes from `at` up to `end`, with the temporaries in `written` written in full; gives
    /// those written in full after it
    u32 Walk(u32 at, u32 end, u32 written, u32 depth) {
        using nihstro::OpCode;
        if (depth > 8) {
            gave_up = true;
            return written;
        }
        for (; at < end && at < code.size() && !gave_up; at++) {
            const nihstro::Instruction instr = {code[at]};
            const OpCode opcode = instr.opcode.Value();
            const u32 id = static_cast<u32>(opcode.EffectiveOpCode());
            const u32 dest = (code[at] >> 10) & 0xFFF;
            const u32 count = code[at] & 0xFF;
            switch (id) {
            case 0x21: // NOP
            case 0x2A: // EMIT
            case 0x2B: // SETEMIT
                continue;
            case 0x22: // END
                ended = true;
                return written;
            case 0x24: // CALL
                written = Walk(dest, dest + count, written, depth + 1);
                ended = false;
                continue;
            case 0x25: // CALLC
            case 0x26: // CALLU
                Walk(dest, dest + count, written, depth + 1);
                ended = false;
                continue;
            case 0x27:   // IFU
            case 0x28: { // IFC: up to dest if it holds, the count from dest if not
                if (dest <= at) {
                    gave_up = true;
                    return written;
                }
                const u32 when = Walk(at + 1, dest, written, depth + 1);
                const u32 otherwise = Walk(dest, dest + count, written, depth + 1);
                ended = false;
                written = when & otherwise;
                at = dest + count - 1;
                continue;
            }
            case 0x29: // LOOP: the instructions after it up to dest, at least once
                if (dest < at) {
                    gave_up = true;
                    return written;
                }
                written = Walk(at + 1, dest + 1, written, depth + 1);
                ended = false;
                at = dest;
                continue;
            default:
                break;
            }
            if (opcode.GetInfo().type == OpCode::Type::Arithmetic) {
                const u32 subtype = opcode.GetInfo().subtype;
                const bool inverted = (subtype & OpCode::Info::SrcInversed) != 0;
                if ((subtype & OpCode::Info::Src1) != 0) {
                    Read(instr.common.GetSrc1(inverted), written);
                }
                if ((subtype & OpCode::Info::Src2) != 0) {
                    Read(instr.common.GetSrc2(inverted), written);
                }
                if ((subtype & OpCode::Info::Dest) != 0) {
                    written |= Written(instr.common.dest.Value(), instr.common.operand_desc_id);
                }
                continue;
            }
            if (opcode.GetInfo().type == OpCode::Type::MultiplyAdd) {
                const bool inverted = opcode.EffectiveOpCode() == OpCode::Id::MADI;
                Read(instr.mad.GetSrc1(inverted), written);
                Read(instr.mad.GetSrc2(inverted), written);
                Read(instr.mad.GetSrc3(inverted), written);
                written |= Written(instr.mad.dest.Value(), instr.mad.operand_desc_id);
                continue;
            }
            // A jump, a break, or what is not known
            gave_up = true;
            return written;
        }
        return written;
    }

    void Read(const nihstro::SourceRegister& reg, u32 written) {
        if (reg.GetRegisterType() == nihstro::RegisterType::Temporary) {
            const u32 bit = 1u << (reg.GetIndex() & 0xF);
            if ((written & bit) == 0) {
                read_first |= bit;
            }
        }
    }

    u32 Written(const nihstro::DestRegister& reg, u32 operand_desc_id) const {
        if (reg < 0x10 || reg >= 0x20) {
            return 0;
        }
        const nihstro::SwizzlePattern swizzle = {swizzles[operand_desc_id & 0x7F]};
        for (u32 i = 0; i < 4; i++) {
            if (!swizzle.DestComponentEnabled(i)) {
                return 0;
            }
        }
        return 1u << (reg.GetIndex() & 0xF);
    }

    std::span<const u32> code;
    std::span<const u32> swizzles;
    u32 read_first{};
    bool gave_up{};
    bool ended{};
};

} // Anonymous namespace

u32 PicaCore::GsTemporariesReadFirst() {
    const u32 main = regs.internal.gs.main_offset;
    const u64 key = Common::HashCombine(RunnableHash(gs_setup, main), u64{main});
    auto& known = list_repeat->temporaries_read_first;
    for (const auto& [program, read_first] : known) {
        if (program == key) {
            return read_first;
        }
    }
    const u32 read_first =
        TemporariesReadFirst{gs_setup.GetProgramCode(), gs_setup.GetSwizzleData()}.From(main);
    LOG_INFO(HW_GPU, "Geometry program {:016X} at {}: temporaries read before written {:04X}", key,
             main, read_first);
    if (known.size() >= 64) {
        known.clear();
    }
    known.emplace_back(key, read_first);
    return read_first;
}

std::optional<u64> PicaCore::SmallDrawOutputs(bool is_indexed) {
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 =
        memory.GpuRead(base_address + index_info.offset, count * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return std::nullopt;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;
    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    u64 hash = 0;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        // What the rasterizer is given of it, as the output map takes it
        const OutputVertex shaded{regs.internal.rasterizer, output};
        hash = Common::HashCombine(hash, Common::ComputeHash64(&shaded, sizeof(shaded)));
    }
    return hash;
}

std::array<u64, 2> PicaCore::ProgramUniformsRead(ShaderSetup& setup, u32 main) {
    u32 bools = 0;
    for (u32 i = 0; i < setup.uniforms.b.size(); i++) {
        bools |= (setup.uniforms.b[i] ? 1u : 0u) << i;
    }
    const u64 key = Common::HashCombine(RunnableHash(setup, main), u64{main} | (u64{bools} << 32));
    auto& known = list_repeat->uniforms_read;
    for (const auto& [program, set] : known) {
        if (program == key) {
            return set;
        }
    }
    std::array<u64, 2> set{};
    bool indexed = false;
    const auto& code = setup.GetProgramCode();
    // (Which int uniforms its loops count by is not asked here)
    u32 ints = 0;
    if (!WalkUniformsRead(code, main, bools, true, set, indexed, ints)) {
        WalkUniformsRead(code, main, bools, false, set, indexed, ints);
    }
    if (indexed) {
        // Which of a table it reads is not known here: all of them
        set = {~u64{0}, ~u64{0}};
    }
    if (known.size() >= 256) {
        known.clear();
    }
    known.emplace_back(key, set);
    return set;
}

bool PicaCore::SmallDrawTextureSpan(bool is_indexed, u32 which, Common::Vec2<f32>& low,
                                    Common::Vec2<f32>& high) {
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() ||
        count == 0 || count > 6 || which > 2) {
        return false;
    }
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    low = {std::numeric_limits<f32>::max(), std::numeric_limits<f32>::max()};
    high = {std::numeric_limits<f32>::lowest(), std::numeric_limits<f32>::lowest()};
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{regs.internal.rasterizer, output};
        const auto& tc = which == 0 ? shaded.tc0 : which == 1 ? shaded.tc1 : shaded.tc2;
        const f32 u = tc.x.ToFloat32();
        const f32 v = tc.y.ToFloat32();
        if (!std::isfinite(u) || !std::isfinite(v)) {
            return false;
        }
        low = {std::min(low.x, u), std::min(low.y, v)};
        high = {std::max(high.x, u), std::max(high.y, v)};
    }
    return true;
}

ShaderEngine& PicaCore::EngineForFewVertices() {
    if (shader_engine->SetupBatchIfReady(vs_setup, regs.internal.vs.main_offset)) {
        return *shader_engine;
    }
    few_vertices_engine->SetupBatch(vs_setup, regs.internal.vs.main_offset);
    return *few_vertices_engine;
}

float PicaCore::SmallDrawViewportShare(bool is_indexed) {
    DrawBox box;
    if (!SmallDrawBox(is_indexed, box)) {
        return 1.f;
    }
    if (!(box.right > box.left && box.top > box.bottom)) {
        return 0.f;
    }
    return (box.right - box.left) * (box.top - box.bottom) / 4.f;
}

bool PicaCore::SmallDrawBox(bool is_indexed, DrawBox& box, u32 max_vertices) {
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() ||
        count == 0 || count > max_vertices) {
        return false;
    }

    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();

    // The box around the vertices, cut to the viewport, which goes from -1 to 1 both ways
    f32 left = 1.f;
    f32 right = -1.f;
    f32 bottom = 1.f;
    f32 top = -1.f;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        OutputVertex shaded{regs.internal.rasterizer, output};
        WidenShaded(wide_scales, shaded);

        // A triangle with a vertex behind the eye can reach anywhere
        const f32 w = shaded.pos.w.ToFloat32();
        const f32 x = shaded.pos.x.ToFloat32() / w;
        const f32 y = shaded.pos.y.ToFloat32() / w;
        if (!(w > 0.f) || !std::isfinite(x) || !std::isfinite(y)) {
            return false;
        }
        left = std::min(left, std::clamp(x, -1.f, 1.f));
        right = std::max(right, std::clamp(x, -1.f, 1.f));
        bottom = std::min(bottom, std::clamp(y, -1.f, 1.f));
        top = std::max(top, std::clamp(y, -1.f, 1.f));
    }
    box = DrawBox{left, right, bottom, top};
    return true;
}

bool PicaCore::CoversViewport(bool is_indexed, bool* exactly) {
    using Topology = PipelineRegs::TriangleTopology;
    const auto& pipeline = regs.internal.pipeline;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty()) {
        return false;
    }
    const Topology topology = pipeline.triangle_topology;
    const u32 count = pipeline.num_vertices;
    const bool is_list = topology == Topology::List || topology == Topology::Shader;
    if (count != (is_list ? 6u : 4u)) {
        return MeshCoversViewport(is_indexed, exactly);
    }

    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();

    // A full-screen pass is often drawn a fraction of a pixel off the viewport. It replaces
    // what the target holds as long as its triangles cover the centre of every pixel, which
    // they do with each vertex less than half a pixel inside of its corner. A pixel is one
    // of the console's here: that is where the game means the triangles to end.
    const f32 width = f24::FromRaw(regs.internal.rasterizer.viewport_size_x).ToFloat32() * 2.f;
    const f32 height = f24::FromRaw(regs.internal.rasterizer.viewport_size_y).ToFloat32() * 2.f;
    if (!(width >= 1.f && height >= 1.f)) {
        return false;
    }
    constexpr f32 MAX_INSIDE = 0.45f;
    constexpr f32 MAX_OUTSIDE = 1.f;
    constexpr f32 DEPTH_TOLERANCE = 1e-4f;
    // How far inside still counts as at the corner itself
    constexpr f32 MAX_INSIDE_EXACTLY = 0.01f;
    bool at_corners = true;

    // Where each vertex ends up, in pixels from the corner it is at (positive to the outside),
    // and that corner: bit 0 for the right, bit 1 for the top
    std::array<Common::Vec2<f32>, 6> offsets{};
    std::array<Common::Vec2<f32>, 6> positions{};
    std::array<u32, 6> corners{};
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        OutputVertex shaded{regs.internal.rasterizer, output};
        WidenShaded(wide_scales, shaded);

        // What follows is the quick way, for two triangles with their corners at those of
        // the viewport, which is how nearly every full-screen pass is drawn. Two triangles
        // that are not that may cover the viewport all the same (New Super Mario Bros. 2
        // clears with a quad many times its size): the way for any small mesh finds out,
        // which cuts triangles at the depth range and at the viewport as the GPU does.
        const f32 w = shaded.pos.w.ToFloat32();
        if (!(w > 0.f)) {
            return MeshCoversViewport(is_indexed, exactly);
        }
        // A vertex in front of or behind the depth range has its triangle cut
        const f32 z = shaded.pos.z.ToFloat32() / w;
        if (!(z <= DEPTH_TOLERANCE && z >= -1.f - DEPTH_TOLERANCE)) {
            return MeshCoversViewport(is_indexed, exactly);
        }
        const f32 x = shaded.pos.x.ToFloat32() / w;
        const f32 y = shaded.pos.y.ToFloat32() / w;
        const Common::Vec2<f32> offset{(std::abs(x) - 1.f) * width / 2.f,
                                       (std::abs(y) - 1.f) * height / 2.f};
        if (!(offset.x >= -MAX_INSIDE && offset.y >= -MAX_INSIDE)) {
            // Inside the viewport: with a corner of theirs in it two triangles leave a part of
            // it uncovered (but for one of them covering it alone, which no game was seen to
            // draw). This is where every sprite ends, without more being asked of it.
            CITRA_FRAME_DUMP("  draw: vertex {} at {},{} is {},{} pixels off a corner of the "
                             "viewport",
                             index, x, y, offset.x, offset.y);
            return false;
        }
        if (!(offset.x <= MAX_OUTSIDE && offset.y <= MAX_OUTSIDE)) {
            CITRA_FRAME_DUMP("  draw: vertex {} at {},{} is {},{} pixels outside of the "
                             "viewport: looked at as a mesh",
                             index, x, y, offset.x, offset.y);
            return MeshCoversViewport(is_indexed, exactly);
        }
        offsets[index] = offset;
        positions[index] = {x, y};
        corners[index] = (x > 0.f ? 1u : 0u) | (y > 0.f ? 2u : 0u);
        at_corners =
            at_corners && offset.x >= -MAX_INSIDE_EXACTLY && offset.y >= -MAX_INSIDE_EXACTLY;
    }

    const std::array<u32, 3> first{0, 1, 2};
    const std::array<u32, 3> second = is_list                       ? std::array<u32, 3>{3, 4, 5}
                                      : topology == Topology::Strip ? std::array<u32, 3>{1, 2, 3}
                                                                    : std::array<u32, 3>{0, 2, 3};
    // The corner a triangle lacks, if its vertices are at three different ones
    const auto lacking = [&corners](const std::array<u32, 3>& triangle) -> s32 {
        const u32 present = (1u << corners[triangle[0]]) | (1u << corners[triangle[1]]) |
                            (1u << corners[triangle[2]]);
        return std::popcount(present) == 3 ? std::countr_zero(~present & 0xFu) : -1;
    };
    // Two halves of the viewport along a diagonal lack corners opposite each other
    const s32 first_lacks = lacking(first);
    const s32 second_lacks = lacking(second);
    if (first_lacks < 0 || second_lacks < 0 || (first_lacks ^ second_lacks) != 3) {
        return MeshCoversViewport(is_indexed, exactly);
    }
    // No gap along that diagonal: the two triangles end in the same places
    for (const u32 a : first) {
        for (const u32 b : second) {
            if (corners[a] == corners[b] && offsets[a] != offsets[b]) {
                return MeshCoversViewport(is_indexed, exactly);
            }
        }
    }
    // A triangle that faces away from what is kept is not drawn at all. Which way it faces is
    // what the software rasterizer goes by: the sign of its area on the screen, with the
    // vertices in the order the triangle is put together in (a strip takes those of every
    // other triangle the other way round).
    using CullMode = RasterizerRegs::CullMode;
    const CullMode cull_mode = regs.internal.rasterizer.cull_mode;
    if (cull_mode == CullMode::KeepClockWise || cull_mode == CullMode::KeepCounterClockWise) {
        const std::array<u32, 3> second_as_drawn =
            topology == Topology::Strip ? std::array<u32, 3>{2, 1, 3} : second;
        const auto area = [&positions](const std::array<u32, 3>& triangle) {
            const auto ab = positions[triangle[1]] - positions[triangle[0]];
            const auto ac = positions[triangle[2]] - positions[triangle[0]];
            return ab.x * ac.y - ab.y * ac.x;
        };
        const f32 kept = cull_mode == CullMode::KeepCounterClockWise ? 1.f : -1.f;
        if (!(area(first) * kept > 0.f && area(second_as_drawn) * kept > 0.f)) {
            CITRA_FRAME_DUMP("  draw: covers the viewport but faces away, cull mode {}",
                             static_cast<u32>(cull_mode));
            return false;
        }
    }
    if (exactly != nullptr) {
        *exactly = at_corners;
    }
    return true;
}

namespace {

using Point = Common::Vec2<f32>;
/// A convex polygon
using Polygon = boost::container::small_vector<Point, 10>;

f32 Cross(const Point& a, const Point& b, const Point& c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

/// The part of the polygon to the left of the line from a to b, or to its right
Polygon SideOf(const Polygon& polygon, const Point& a, const Point& b, bool left) {
    Polygon part;
    const auto side = [&](const Point& point) {
        const f32 cross = Cross(a, b, point);
        return left ? cross : -cross;
    };
    for (std::size_t i = 0; i < polygon.size(); i++) {
        const Point& from = polygon[i];
        const Point& to = polygon[(i + 1) % polygon.size()];
        const f32 from_side = side(from);
        const f32 to_side = side(to);
        if (from_side >= 0.f) {
            part.push_back(from);
        }
        if ((from_side > 0.f && to_side < 0.f) || (from_side < 0.f && to_side > 0.f)) {
            const f32 along = from_side / (from_side - to_side);
            part.push_back(
                Point{from.x + (to.x - from.x) * along, from.y + (to.y - from.y) * along});
        }
    }
    return part;
}

f32 AreaOf(const Polygon& polygon) {
    f32 twice = 0.f;
    for (std::size_t i = 0; i < polygon.size(); i++) {
        const Point& from = polygon[i];
        const Point& to = polygon[(i + 1) % polygon.size()];
        twice += from.x * to.y - to.x * from.y;
    }
    return std::abs(twice) / 2.f;
}

/// Pieces smaller than this, in pixels of the console, are what rounding leaves along the
/// edges two triangles share
constexpr f32 SLIVER = 1e-3f;

f32 SignedAreaOf(const Polygon& polygon) {
    f32 twice = 0.f;
    for (std::size_t i = 0; i < polygon.size(); i++) {
        const Point& from = polygon[i];
        const Point& to = polygon[(i + 1) % polygon.size()];
        twice += from.x * to.y - to.x * from.y;
    }
    return twice / 2.f;
}

/// Takes the convex shape away from the pieces
void TakeAway(std::vector<Polygon>& pieces, Polygon shape) {
    // Counter-clockwise, so that its inside is to the left of each of its edges
    if (SignedAreaOf(shape) < 0.f) {
        std::reverse(shape.begin(), shape.end());
    }
    std::vector<Polygon> left_over;
    for (Polygon& piece : pieces) {
        Polygon inside = std::move(piece);
        for (std::size_t i = 0; i < shape.size() && inside.size() >= 3; i++) {
            const Point& from = shape[i];
            const Point& to = shape[(i + 1) % shape.size()];
            // (Cutting leaves corners that fall together: no edge between those)
            if (std::abs(to.x - from.x) + std::abs(to.y - from.y) < 1e-6f) {
                continue;
            }
            Polygon outside = SideOf(inside, from, to, false);
            if (outside.size() >= 3 && AreaOf(outside) > SLIVER) {
                left_over.push_back(std::move(outside));
            }
            inside = SideOf(inside, from, to, true);
        }
    }
    pieces = std::move(left_over);
}

/// A vertex as the vertex shader puts it out, and a convex polygon of such
using ClipPoint = Common::Vec4<f32>;
using ClipPolygon = boost::container::small_vector<ClipPoint, 8>;

/// The part of the polygon where the value is not negative
template <typename Value>
ClipPolygon KeepWhere(const ClipPolygon& polygon, Value&& value) {
    ClipPolygon part;
    for (std::size_t i = 0; i < polygon.size(); i++) {
        const ClipPoint& from = polygon[i];
        const ClipPoint& to = polygon[(i + 1) % polygon.size()];
        const f32 from_value = value(from);
        const f32 to_value = value(to);
        if (from_value >= 0.f) {
            part.push_back(from);
        }
        if ((from_value > 0.f && to_value < 0.f) || (from_value < 0.f && to_value > 0.f)) {
            const f32 along = from_value / (from_value - to_value);
            part.push_back(
                ClipPoint{from.x + (to.x - from.x) * along, from.y + (to.y - from.y) * along,
                          from.z + (to.z - from.z) * along, from.w + (to.w - from.w) * along});
        }
    }
    return part;
}

} // Anonymous namespace

template <typename Sink>
bool PicaCore::ForDrawnTriangles(bool is_indexed, u32 most_vertices, f32& width, f32& height,
                                 Sink&& sink) {
    using Topology = PipelineRegs::TriangleTopology;
    const auto& pipeline = regs.internal.pipeline;
    const Topology topology = pipeline.triangle_topology;
    const u32 count = pipeline.num_vertices;
    const bool is_list = topology == Topology::List || topology == Topology::Shader;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() || count < 3 ||
        count > most_vertices || (is_list && count % 3 != 0)) {
        return false;
    }

    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    // A mesh is shaded with the vertex shader made into host code, which is made for it here
    // once if the host has not been shading on the CPU with it: hundreds of vertices with
    // every frame are too many for the interpreter that a few vertices are given to
    const bool mesh = count > MAX_COVER_VERTICES;
    if (mesh) {
        shader_engine->SetupBatch(vs_setup, regs.internal.vs.main_offset);
    }
    ShaderEngine& engine = mesh ? *shader_engine : EngineForFewVertices();

    // In pixels of the console, from the corner of the viewport
    width = f24::FromRaw(regs.internal.rasterizer.viewport_size_x).ToFloat32() * 2.f;
    height = f24::FromRaw(regs.internal.rasterizer.viewport_size_y).ToFloat32() * 2.f;
    if (!(width >= 1.f && height >= 1.f)) {
        return false;
    }
    constexpr f32 DEPTH_TOLERANCE = 1e-4f;

    boost::container::small_vector<ClipPoint, MAX_COVER_VERTICES> at(count);
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        OutputVertex shaded{regs.internal.rasterizer, output};
        WidenShaded(wide_scales, shaded);
        at[index] = ClipPoint{shaded.pos.x.ToFloat32(), shaded.pos.y.ToFloat32(),
                              shaded.pos.z.ToFloat32(), shaded.pos.w.ToFloat32()};
        if (!std::isfinite(at[index].x) || !std::isfinite(at[index].y) ||
            !std::isfinite(at[index].z) || !std::isfinite(at[index].w)) {
            return false;
        }
    }

    using CullMode = RasterizerRegs::CullMode;
    const CullMode cull_mode = regs.internal.rasterizer.cull_mode;
    const bool culls =
        cull_mode == CullMode::KeepClockWise || cull_mode == CullMode::KeepCounterClockWise;
    const f32 kept = cull_mode == CullMode::KeepCounterClockWise ? 1.f : -1.f;
    const u32 triangles = is_list ? count / 3 : count - 2;
    for (u32 triangle = 0; triangle < triangles; triangle++) {
        std::array<u32, 3> corner;
        if (is_list) {
            corner = {triangle * 3, triangle * 3 + 1, triangle * 3 + 2};
        } else if (topology == Topology::Strip) {
            // A strip takes the vertices of every other triangle the other way round
            corner = triangle % 2 == 0 ? std::array<u32, 3>{triangle, triangle + 1, triangle + 2}
                                       : std::array<u32, 3>{triangle + 1, triangle, triangle + 2};
        } else {
            corner = {0, triangle + 1, triangle + 2};
        }
        // A triangle that is wholly beyond one side of the viewport covers nothing of it, and
        // neither does what the cuts below leave of it: no more is done with it. Of a backdrop
        // around the camera most triangles are such. (That this changes no pixel was checked
        // against the path without it on two million triangles: cover_test.cpp, kept with the
        // notes of 2026-11-22.)
        {
            const ClipPoint& a = at[corner[0]];
            const ClipPoint& b = at[corner[1]];
            const ClipPoint& c = at[corner[2]];
            if ((a.x > a.w && b.x > b.w && c.x > c.w) || (a.x < -a.w && b.x < -b.w && c.x < -c.w) ||
                (a.y > a.w && b.y > b.w && c.y > c.w) || (a.y < -a.w && b.y < -b.w && c.y < -c.w)) {
                continue;
            }
        }
        // What is in front of the depth range, behind it or behind the eye is cut off, as the
        // console and the host do (a box around the scene, as a game may clear with, has faces
        // that reach behind the range). As far outside of it as CoversViewport lets a vertex
        // be still counts as inside.
        ClipPolygon drawn{at[corner[0]], at[corner[1]], at[corner[2]]};
        drawn = KeepWhere(drawn, [](const ClipPoint& p) { return p.w - 1e-6f; });
        drawn = KeepWhere(drawn, [](const ClipPoint& p) { return p.w * DEPTH_TOLERANCE - p.z; });
        drawn = KeepWhere(drawn,
                          [](const ClipPoint& p) { return p.z + p.w * (1.f + DEPTH_TOLERANCE); });
        // And what lies far beside the viewport, a band of a quarter of it left around: a
        // corner close to the plane of the eye lands millions of pixels out, too far to say
        // where its edges pass a pixel (FAR_OUT below), and its triangle was then not counted
        // on, though what it covers of the viewport is plain. A backdrop around the camera has
        // such triangles whenever the camera turns one of them edge on.
        constexpr f32 BAND = 1.5f;
        drawn = KeepWhere(drawn, [](const ClipPoint& p) { return p.w * BAND - p.x; });
        drawn = KeepWhere(drawn, [](const ClipPoint& p) { return p.w * BAND + p.x; });
        drawn = KeepWhere(drawn, [](const ClipPoint& p) { return p.w * BAND - p.y; });
        drawn = KeepWhere(drawn, [](const ClipPoint& p) { return p.w * BAND + p.y; });
        if (drawn.size() < 3) {
            continue;
        }
        Polygon shape;
        // (A corner too far out to say where its edges pass to a part of a pixel: such a
        // triangle is not counted on)
        constexpr f32 FAR_OUT = 1e5f;
        for (const ClipPoint& p : drawn) {
            const Point point{(p.x / p.w + 1.f) * width / 2.f, (p.y / p.w + 1.f) * height / 2.f};
            if (!(std::abs(point.x) < FAR_OUT && std::abs(point.y) < FAR_OUT)) {
                shape.clear();
                break;
            }
            shape.push_back(point);
        }
        if (shape.size() < 3) {
            continue;
        }
        // Which way it faces, as in CoversViewport
        const f32 area = SignedAreaOf(shape);
        if (culls && !(area * kept > 0.f)) {
            continue;
        }
        if (!(std::abs(area) > SLIVER)) {
            continue;
        }
        if (!sink(std::move(shape))) {
            break;
        }
    }
    return true;
}

#ifdef CITRA_ENABLE_TRACE_MARKERS
void PicaCore::LogLeftOutDraw(bool is_indexed) {
    VideoCore::RasterizerInterface::LeftOutDraw left;
    if (!rasterizer->TakeLeftOutDraw(left)) {
        return;
    }
    static const bool wanted = [] {
        const auto value = Common::Diagnostics::Property("debug.azahar.left_out");
        return value && !value->empty() && *value != "0";
    }();
    if (!wanted) {
        return;
    }
    // What the draw would have covered: its triangles as far as they face the viewer and lie
    // within the viewport and the depth range. What other draws hide of them counts: a shader
    // that discards or writes depth is run for those pixels too.
    f32 width = 0.f;
    f32 height = 0.f;
    f64 area = 0.0;
    u32 triangles = 0;
    const bool shaded = ForDrawnTriangles(is_indexed, 0x10000, width, height, [&](Polygon&& shape) {
        Polygon inside = SideOf(shape, Point{0.f, 0.f}, Point{width, 0.f}, true);
        inside = SideOf(inside, Point{width, 0.f}, Point{width, height}, true);
        inside = SideOf(inside, Point{width, height}, Point{0.f, height}, true);
        inside = SideOf(inside, Point{0.f, height}, Point{0.f, 0.f}, true);
        if (inside.size() >= 3) {
            area += AreaOf(inside);
            triangles++;
        }
        return true;
    });
    const auto& r = regs.internal;
    if (!shaded) {
        width = f24::FromRaw(r.rasterizer.viewport_size_x).ToFloat32() * 2.f;
        height = f24::FromRaw(r.rasterizer.viewport_size_y).ToFloat32() * 2.f;
    }
    using Stage = TexturingRegs::TevStageConfig;
    u32 stages = 0;
    for (const auto& stage : r.texturing.GetTevStages()) {
        const bool passes_on = stage.color_op == Stage::Operation::Replace &&
                               stage.alpha_op == Stage::Operation::Replace &&
                               stage.color_source1 == Stage::Source::Previous &&
                               stage.alpha_source1 == Stage::Source::Previous &&
                               stage.color_modifier1 == Stage::ColorModifier::SourceColor &&
                               stage.alpha_modifier1 == Stage::AlphaModifier::SourceAlpha &&
                               stage.GetColorMultiplier() == 1 && stage.GetAlphaMultiplier() == 1;
        stages += passes_on ? 0 : 1;
    }
    u32 units = 0;
    const auto textures = r.texturing.GetTextures();
    for (u32 unit = 0; unit < textures.size(); unit++) {
        units |= textures[unit].enabled ? 1u << unit : 0;
    }
    const auto& merger = r.framebuffer.output_merger;
    const bool lit = !r.lighting.disable;
    LOG_INFO(HW_GPU,
             "Left out: frame {} pipeline {:016X} why {} target {:08X} viewport {:.0f}x{:.0f} "
             "vertices {} triangles {} area {:.0f} share {:.2f} known {} | lit {} lights {} "
             "lconfig {} bump {} | stages {} units {} t0type {} proctex {} fog {} atest {} "
             "blend {} dtest {} dwrite {} shadow {} gs {}",
             left.frame, left.pipeline, left.why,
             r.framebuffer.framebuffer.GetColorBufferPhysicalAddress(), width, height,
             static_cast<u32>(r.pipeline.num_vertices), triangles, area,
             width * height > 0.f ? area / (static_cast<f64>(width) * height) * 100.0 : 0.0,
             shaded ? 1 : 0, lit ? 1 : 0,
             lit ? static_cast<u32>(r.lighting.max_light_index.Value()) + 1 : 0,
             lit ? static_cast<u32>(r.lighting.config0.config.Value()) : 0,
             lit ? static_cast<u32>(r.lighting.config0.bump_mode.Value()) : 0, stages, units,
             static_cast<u32>(textures[0].config.type.Value()),
             r.texturing.main_config.texture3_enable.Value() != 0 ? 1 : 0,
             static_cast<u32>(r.texturing.fog_mode.Value()),
             merger.alpha_test.enable != 0 ? static_cast<u32>(merger.alpha_test.func.Value()) + 1
                                           : 0,
             merger.alphablend_enable != 0 ? 1 : 0, merger.depth_test_enable != 0 ? 1 : 0,
             merger.depth_write_enable != 0 ? 1 : 0, r.framebuffer.IsShadowRendering() ? 1 : 0,
             r.pipeline.use_gs == PipelineRegs::UseGS::No ? 0 : 1);
}
#endif

bool PicaCore::MeshCoversViewport(bool is_indexed, bool* exactly) {
    // As in CoversViewport: every pixel is covered whose middle is, so the triangles may end
    // up to nearly half a pixel inside of the viewport
    constexpr f32 MAX_INSIDE = 0.45f;
    constexpr f32 MAX_INSIDE_EXACTLY = 0.01f;
    // What may be left uncovered in all, as rounding leaves it
    constexpr f32 LEFT_BY_ROUNDING = 1e-2f;
    constexpr std::size_t MOST_PIECES = 256;

    // What of the viewport is not covered yet: all of it but a hair at its edges, from which
    // what is drawn of each triangle is taken away
    f32 width = 0.f;
    f32 height = 0.f;
    std::vector<Polygon> pieces;
    bool begun = false;
    bool too_many = false;
    u32 triangles = 0;
    const bool shaded =
        ForDrawnTriangles(is_indexed, MAX_COVER_VERTICES, width, height, [&](Polygon&& shape) {
            if (!begun) {
                begun = true;
                pieces.push_back(
                    Polygon{Point{MAX_INSIDE_EXACTLY, MAX_INSIDE_EXACTLY},
                            Point{width - MAX_INSIDE_EXACTLY, MAX_INSIDE_EXACTLY},
                            Point{width - MAX_INSIDE_EXACTLY, height - MAX_INSIDE_EXACTLY},
                            Point{MAX_INSIDE_EXACTLY, height - MAX_INSIDE_EXACTLY}});
            }
            triangles++;
            TakeAway(pieces, std::move(shape));
            too_many = pieces.size() > MOST_PIECES;
            return !too_many && !pieces.empty();
        });
#ifdef CITRA_ENABLE_TRACE_MARKERS
    // For the log of builds that say more: a backdrop (a mesh drawn with the depth test at
    // always that writes depth) found not to cover its viewport, and by what
    static u32 backdrops_told = 0;
    const auto& merger = regs.internal.framebuffer.output_merger;
    const bool backdrop = merger.depth_test_enable && merger.depth_write_enable &&
                          merger.depth_test_func == FramebufferRegs::CompareFunc::Always &&
                          regs.internal.pipeline.num_vertices >= 8;
#endif
    if (!shaded || !begun || too_many) {
#ifdef CITRA_ENABLE_TRACE_MARKERS
        if (backdrop && backdrops_told < 24) {
            backdrops_told++;
            LOG_INFO(HW_GPU,
                     "Cover test: a backdrop of {} vertices is not taken to cover its viewport: "
                     "shaded {}, a triangle of it drawn {}, too many pieces {} ({} triangles gone "
                     "through, {} pieces left)",
                     static_cast<u32>(regs.internal.pipeline.num_vertices), shaded, begun,
                     too_many, triangles, pieces.size());
        }
#endif
        return false;
    }
    f32 left = 0.f;
    for (const Polygon& piece : pieces) {
        left += AreaOf(piece);
    }
    if (left <= LEFT_BY_ROUNDING) {
        CITRA_FRAME_DUMP("  draw: its {} triangles cover the viewport", triangles);
        if (exactly != nullptr) {
            *exactly = true;
        }
        return true;
    }
    // Not up to the edges: whether at least to the middles of the pixels there
    const Point low{MAX_INSIDE, MAX_INSIDE};
    const Point high{width - MAX_INSIDE, height - MAX_INSIDE};
    left = 0.f;
    for (Polygon& piece : pieces) {
        piece = SideOf(piece, low, Point{high.x, low.y}, true);
        piece = SideOf(piece, Point{high.x, low.y}, high, true);
        piece = SideOf(piece, high, Point{low.x, high.y}, true);
        piece = SideOf(piece, Point{low.x, high.y}, low, true);
        if (piece.size() >= 3) {
            left += AreaOf(piece);
        }
    }
    CITRA_FRAME_DUMP(
        "  draw: its {} triangles leave {:.2f} square pixels of the viewport uncovered", triangles,
        left);
    // What is left may be seams. Each triangle is cut on its own, at the depth range and beside
    // the viewport, and where two that share an edge are cut, the cuts come out a rounding
    // error apart: a gap a hundred-thousandth of a pixel wide and as long as the edge, which
    // adds up to more than rounding is allowed here. A seam is no hole, since no pixel's middle
    // lies in it (the GPU draws the triangles uncut, and their shared edge is one edge). So
    // where little is left, the pixels' middles are asked one by one, as of a large mesh.
    // (Star Fox 64 3D begins each eye's image with a backdrop of 34 vertices that resets colour
    // and depth: after the two of its triangles that span the viewport, 0.01 to 0.02 square
    // pixels were left along the edge they share in some frames and none in others, as the
    // craft turned. In the frames with a seam the image counted as made from the depth the
    // other eye's draws had left, and where those were left out as unseen that was a wrong
    // guess, four in 75 seconds of flight.)
    constexpr f32 SEAMS_AT_MOST = 1.f;
    if (left > LEFT_BY_ROUNDING && left <= SEAMS_AT_MOST &&
        LargeMeshCoversPixels(is_indexed, TwinState(false))) {
        left = 0.f;
    }
    if (left > LEFT_BY_ROUNDING) {
#ifdef CITRA_ENABLE_TRACE_MARKERS
        if (backdrop && backdrops_told < 24) {
            backdrops_told++;
            f32 x0 = width;
            f32 y0 = height;
            f32 x1 = 0.f;
            f32 y1 = 0.f;
            for (const Polygon& piece : pieces) {
                for (const Point& point : piece) {
                    x0 = std::min(x0, point.x);
                    y0 = std::min(y0, point.y);
                    x1 = std::max(x1, point.x);
                    y1 = std::max(y1, point.y);
                }
            }
            LOG_INFO(HW_GPU,
                     "Cover test: a backdrop of {} vertices leaves {:.2f} square pixels of its "
                     "viewport of {}x{} uncovered after {} triangles, within {:.1f},{:.1f} to "
                     "{:.1f},{:.1f}",
                     static_cast<u32>(regs.internal.pipeline.num_vertices), left, width, height,
                     triangles, x0, y0, x1, y1);
        }
#endif
        return false;
    }
    if (exactly != nullptr) {
        *exactly = false;
    }
    return true;
}

bool PicaCore::LargeMeshCoversPixels(bool is_indexed, u64 state) {
    // A mesh that was found not to cover its viewport a few times running is not looked at
    // for a while: looking shades all its vertices, and one that covers nothing would cost
    // that with every frame. (One that does cover is looked at every time: that it did the
    // frame before says nothing of this one.)
    constexpr u32 MISSES_BEFORE_REST = 3;
    constexpr u32 REST = 512;
    CoverMiss* known = nullptr;
    for (CoverMiss& miss : cover_misses) {
        if (miss.state == state) {
            known = &miss;
        }
    }
    if (known != nullptr && known->rest != 0) {
        known->rest--;
        return false;
    }

    // A pixel of the console for a bit, set where the middle of the pixel is within a
    // triangle that is drawn, or a hair outside of it: where two triangles meet, the middle
    // of a pixel on their edge belongs to one of them.
    constexpr f32 HAIR = 1e-3f;
    constexpr u32 MOST_ACROSS = 1024;
    f32 width = 0.f;
    f32 height = 0.f;
    u32 columns = 0;
    u32 rows = 0;
    u32 words = 0;
    bool usable = true;
    u32 triangles = 0;
    const bool shaded = ForDrawnTriangles(
        is_indexed, MAX_COVER_VERTICES_LARGE, width, height, [&](Polygon&& shape) {
            if (rows == 0) {
                columns = static_cast<u32>(std::lround(width));
                rows = static_cast<u32>(std::lround(height));
                if (columns == 0 || rows == 0 || columns > MOST_ACROSS || rows > MOST_ACROSS ||
                    std::abs(width - static_cast<f32>(columns)) > HAIR ||
                    std::abs(height - static_cast<f32>(rows)) > HAIR) {
                    usable = false;
                    return false;
                }
                words = (columns + 63) / 64;
                cover_bits.assign(std::size_t{rows} * words, 0);
            }
            triangles++;
            // Its edges, each from its lower end to its upper one, with how far it goes
            // sideways for each row it goes up: a row asks every edge where it is at the
            // row's height, which is then a multiplication and no division
            struct Edge {
                f32 low;
                f32 high;
                f32 x_low;
                f32 x_high;
                f32 slope;
            };
            std::array<Edge, 12> edges;
            if (shape.size() > edges.size()) {
                // (Not counted on)
                return true;
            }
            f32 lowest = shape[0].y;
            f32 highest = shape[0].y;
            for (std::size_t i = 0; i < shape.size(); i++) {
                const Point& from = shape[i];
                const Point& to = shape[(i + 1) % shape.size()];
                const Point& lower = from.y <= to.y ? from : to;
                const Point& upper = from.y <= to.y ? to : from;
                edges[i] =
                    Edge{lower.y, upper.y, lower.x, upper.x,
                         upper.y != lower.y ? (upper.x - lower.x) / (upper.y - lower.y) : 0.f};
                lowest = std::min(lowest, from.y);
                highest = std::max(highest, from.y);
            }
            const std::size_t edge_count = shape.size();
            const s32 first_row =
                std::max<s32>(0, static_cast<s32>(std::ceil(lowest - 0.5f - HAIR)));
            const s32 last_row = std::min<s32>(static_cast<s32>(rows) - 1,
                                               static_cast<s32>(std::floor(highest - 0.5f + HAIR)));
            for (s32 row = first_row; row <= last_row; row++) {
                // Where the line through the middles of this row's pixels is inside the shape
                const f32 y = static_cast<f32>(row) + 0.5f;
                f32 left = std::numeric_limits<f32>::max();
                f32 right = std::numeric_limits<f32>::lowest();
                for (std::size_t i = 0; i < edge_count; i++) {
                    const Edge& edge = edges[i];
                    if (!(edge.low <= y && edge.high >= y)) {
                        continue;
                    }
                    if (edge.low == edge.high) {
                        left = std::min({left, edge.x_low, edge.x_high});
                        right = std::max({right, edge.x_low, edge.x_high});
                    } else {
                        const f32 x = edge.x_low + (y - edge.low) * edge.slope;
                        left = std::min(left, x);
                        right = std::max(right, x);
                    }
                }
                if (!(right >= left)) {
                    continue;
                }
                const s32 first = std::max<s32>(0, static_cast<s32>(std::ceil(left - 0.5f - HAIR)));
                const s32 last = std::min<s32>(static_cast<s32>(columns) - 1,
                                               static_cast<s32>(std::floor(right - 0.5f + HAIR)));
                u64* const line = &cover_bits[static_cast<std::size_t>(row) * words];
                for (s32 word = first / 64; first <= last && word <= last / 64; word++) {
                    const s32 from_bit = std::max(first, word * 64) - word * 64;
                    const s32 to_bit = std::min(last, word * 64 + 63) - word * 64;
                    const u64 upto = to_bit == 63 ? ~u64{0} : (u64{1} << (to_bit + 1)) - 1;
                    line[word] |= upto & ~((u64{1} << from_bit) - 1);
                }
            }
            return true;
        });

    bool covers = shaded && usable && rows != 0;
    for (u32 row = 0; covers && row < rows; row++) {
        for (u32 word = 0; word < words; word++) {
            const u32 bits_here = std::min<u32>(64, columns - word * 64);
            const u64 all = bits_here == 64 ? ~u64{0} : (u64{1} << bits_here) - 1;
            if ((cover_bits[std::size_t{row} * words + word] & all) != all) {
                covers = false;
                break;
            }
        }
    }
    CITRA_FRAME_DUMP("  draw: a mesh of {} triangles drawn {} every pixel of its viewport",
                     triangles, covers ? "covers" : "does not cover");

    if (covers) {
        if (known != nullptr) {
            known->misses = 0;
        }
        return true;
    }
    if (known == nullptr) {
        known = &cover_misses[cover_miss_next++ % cover_misses.size()];
        *known = CoverMiss{.state = state};
    }
    if (++known->misses >= MISSES_BEFORE_REST) {
        known->misses = 0;
        known->rest = REST;
    }
    return false;
}

bool PicaCore::SmallDrawOutputHash(bool is_indexed, u64& hash) {
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() ||
        count == 0 || count > MAX_COVER_VERTICES) {
        return false;
    }
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    // The output registers that are switched on, which is what the rasterizer is given of a
    // vertex, in their order
    const std::size_t outputs = std::min<std::size_t>(
        std::popcount(static_cast<u32>(regs.internal.vs.output_mask)), AttributeBuffer{}.size());
    u64 result = Common::HashCombine(u64{count}, u64{outputs});
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        result = Common::HashCombine(
            result, Common::ComputeHash64(output.data(), outputs * sizeof(output[0])));
    }
    hash = result;
    return true;
}

std::optional<std::array<u8, 4>> PicaCore::VertexColourOfDraw(bool is_indexed) {
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() || count < 3 ||
        count > 6) {
        return std::nullopt;
    }
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return std::nullopt;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    std::array<u8, 4> colour{};
    std::array<f24, 4> first{};
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        // (Taken as the host's vertex shader takes it: its size, no more than one)
        const OutputVertex shaded{regs.internal.rasterizer, output};
        for (u32 c = 0; c < 4; c++) {
            if (index == 0) {
                first[c] = shaded.color[c];
                // The fragment shader rounds it to a byte: only where it is well away from
                // halfway between two, so that the GPU's interpolation cannot tip it
                const f32 scaled = shaded.color[c].ToFloat32() * 255.f;
                const f32 nearest = std::round(scaled);
                if (!std::isfinite(scaled) || std::abs(scaled - nearest) > 0.25f) {
                    return std::nullopt;
                }
                colour[c] = static_cast<u8>(std::clamp(nearest, 0.f, 255.f));
            } else if (shaded.color[c].ToFloat32() != first[c].ToFloat32()) {
                return std::nullopt;
            }
        }
    }
    return colour;
}

std::optional<float> PicaCore::VertexDepthOfDraw(bool is_indexed) {
    const auto& pipeline = regs.internal.pipeline;
    const auto& rasterizer = regs.internal.rasterizer;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() || count < 3 ||
        count > 6 || rasterizer.depthmap_enable == RasterizerRegs::DepthBuffering::WBuffering) {
        return std::nullopt;
    }
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return std::nullopt;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    // As the fragment shader and the viewport's depth range work it out (see
    // Pica::Shader::FSConfig): z/w times the scale plus the offset
    const f32 scale = f24::FromRaw(rasterizer.viewport_depth_range).ToFloat32();
    const f32 offset = f24::FromRaw(rasterizer.viewport_depth_near_plane).ToFloat32();
    std::optional<f32> depth;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};
        const f32 w = shaded.pos.w.ToFloat32();
        if (!(w > 0.f)) {
            return std::nullopt;
        }
        // Only the two depths every format and every way of working it out hold exactly: a
        // clear then writes the very bits the draw would
        const f32 vertex_depth = shaded.pos.z.ToFloat32() / w * scale + offset;
        if ((vertex_depth != 0.f && vertex_depth != 1.f) || (depth && *depth != vertex_depth)) {
            return std::nullopt;
        }
        depth = vertex_depth;
    }
    return depth;
}

u32 PicaCore::OwnPixelUnitsOfDraw(bool is_indexed) {
    const auto& pipeline = regs.internal.pipeline;
    const auto& texturing = regs.internal.texturing;
    const auto& target = regs.internal.framebuffer.framebuffer;
    const auto& rasterizer = regs.internal.rasterizer;
    // The units that take the colour buffer the draw goes into. (A target that is turned over is
    // not laid out as a texture of its memory is.)
    const PAddr color_address = target.GetColorBufferPhysicalAddress();
    if (color_address == 0 || target.IsFlipped() || regs.internal.framebuffer.IsShadowRendering()) {
        return 0;
    }
    const u32 width = target.GetWidth();
    const u32 height = target.GetHeight();
    const auto textures = texturing.GetTextures();
    u32 units = 0;
    for (u32 unit = 0; unit < textures.size(); unit++) {
        const auto& texture = textures[unit];
        if (!texture.enabled || texture.config.GetPhysicalAddress() != color_address) {
            continue;
        }
        if ((unit == 0 && texture.config.type != TexturingRegs::TextureConfig::Texture2D) ||
            texture.config.width != width || texture.config.height != height) {
            // (It takes the buffer some other way: none is told of)
            return 0;
        }
        units |= 1u << unit;
    }
    const u32 count = pipeline.num_vertices;
    if (units == 0 || pipeline.use_gs != PipelineRegs::UseGS::No ||
        !primitive_assembler.IsEmpty() || count < 3 || count > 6) {
        return 0;
    }

    // Each vertex takes the texel at the place it is put at, all at one distance: so does every
    // pixel between them
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return 0;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;
    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    const f32 half_width = f24::FromRaw(rasterizer.viewport_size_x).ToFloat32();
    const f32 half_height = f24::FromRaw(rasterizer.viewport_size_y).ToFloat32();
    // Of a pixel of the console: at a resolution scale the texel beside comes into a filtered
    // sample by no more than this times the scale
    constexpr f32 TOLERANCE = 1.f / 128.f;
    f32 first_w = 0.f;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};
        const f32 w = shaded.pos.w.ToFloat32();
        if (!(w > 0.f)) {
            return 0;
        }
        if (index == 0) {
            first_w = w;
        } else if (std::abs(w - first_w) > 1e-5f * first_w) {
            return 0;
        }
        const f32 x = (shaded.pos.x.ToFloat32() / w + 1.f) * half_width +
                      static_cast<f32>(rasterizer.viewport_corner.x);
        const f32 y = (shaded.pos.y.ToFloat32() / w + 1.f) * half_height +
                      static_cast<f32>(rasterizer.viewport_corner.y);
        for (u32 unit = 0; unit < textures.size(); unit++) {
            if (((units >> unit) & 1) == 0) {
                continue;
            }
            const auto& coordinate = unit == 0 ? shaded.tc0
                                     : (unit == 1 || texturing.main_config.texture2_use_coord1 != 0)
                                         ? shaded.tc1
                                         : shaded.tc2;
            const f32 texel_x = coordinate.x.ToFloat32() * static_cast<f32>(width);
            const f32 texel_y = coordinate.y.ToFloat32() * static_cast<f32>(height);
            if (!(std::abs(texel_x - x) <= TOLERANCE) || !(std::abs(texel_y - y) <= TOLERANCE)) {
                return 0;
            }
        }
    }
    return units;
}

u32 PicaCore::TexelStepUnitsOfDraw(bool is_indexed) {
    const auto& pipeline = regs.internal.pipeline;
    const auto& texturing = regs.internal.texturing;
    const auto& rasterizer = regs.internal.rasterizer;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() || count < 3 ||
        count > 6) {
        return 0;
    }
    // The units that take one texture between them, as a 2D image
    const auto textures = texturing.GetTextures();
    const auto same_texture = [&textures](u32 a, u32 b) {
        const auto& one = textures[a];
        const auto& other = textures[b];
        return one.enabled && other.enabled &&
               (a != 0 || one.config.type == TexturingRegs::TextureConfig::Texture2D) &&
               one.config.GetPhysicalAddress() == other.config.GetPhysicalAddress() &&
               one.config.width == other.config.width &&
               one.config.height == other.config.height && one.format == other.format;
    };
    u32 units = 0;
    for (u32 a = 0; a < textures.size(); a++) {
        for (u32 b = a + 1; b < textures.size(); b++) {
            if (same_texture(a, b)) {
                units |= (1u << a) | (1u << b);
            }
        }
    }
    if (units == 0) {
        return 0;
    }

    // Where each vertex takes each of them, in texels, all vertices at one distance: what lies
    // between two units' places at the vertices lies between them at every pixel
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return 0;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;
    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    std::array<std::array<std::array<f32, 2>, 6>, 3> texel{};
    f32 first_w = 0.f;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};
        const f32 w = shaded.pos.w.ToFloat32();
        if (!(w > 0.f)) {
            return 0;
        }
        if (index == 0) {
            first_w = w;
        } else if (std::abs(w - first_w) > 1e-5f * first_w) {
            return 0;
        }
        for (u32 unit = 0; unit < textures.size(); unit++) {
            if (((units >> unit) & 1) == 0) {
                continue;
            }
            const auto& coordinate = unit == 0 ? shaded.tc0
                                     : (unit == 1 || texturing.main_config.texture2_use_coord1 != 0)
                                         ? shaded.tc1
                                         : shaded.tc2;
            texel[unit][index] = {
                coordinate.x.ToFloat32() * static_cast<f32>(textures[unit].config.width),
                coordinate.y.ToFloat32() * static_cast<f32>(textures[unit].config.height)};
        }
    }

    // Two units whose places are the same distance apart at every vertex, about a texel along
    // one way and none along the other: one tap of a filter and the next
    constexpr f32 TOLERANCE = 1.f / 16.f;
    constexpr f32 LEAST_STEP = 0.5f;
    constexpr f32 MOST_STEP = 2.5f;
    u32 stepping = 0;
    for (u32 a = 0; a < textures.size(); a++) {
        for (u32 b = a + 1; b < textures.size(); b++) {
            if (!same_texture(a, b)) {
                continue;
            }
            const f32 step_x = texel[b][0][0] - texel[a][0][0];
            const f32 step_y = texel[b][0][1] - texel[a][0][1];
            bool constant = std::isfinite(step_x) && std::isfinite(step_y);
            for (u32 index = 1; index < count && constant; ++index) {
                constant =
                    std::abs(texel[b][index][0] - texel[a][index][0] - step_x) <= TOLERANCE &&
                    std::abs(texel[b][index][1] - texel[a][index][1] - step_y) <= TOLERANCE;
            }
            const auto is_step = [](f32 along, f32 across) {
                return std::abs(along) >= LEAST_STEP && std::abs(along) <= MOST_STEP &&
                       std::abs(across) <= TOLERANCE;
            };
            if (constant && (is_step(step_x, step_y) || is_step(step_y, step_x))) {
                stepping |= (1u << a) | (1u << b);
            }
        }
    }
    return stepping;
}

bool PicaCore::TexelBoundsOfDraw(bool is_indexed, VideoCore::DrawTexelBounds& bounds) {
    const auto [first, last] = rasterizer->MemoryWithPartsLeftBehind();
    if (first == last) [[likely]] {
        return false;
    }
    const auto& pipeline = regs.internal.pipeline;
    const auto& texturing = regs.internal.texturing;
    const auto& rasterizer_regs = regs.internal.rasterizer;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() || count < 3 ||
        count > 6) {
        return false;
    }
    // The units that take such memory, as a 2D image
    const auto textures = texturing.GetTextures();
    u32 units = 0;
    for (u32 unit = 0; unit < textures.size(); unit++) {
        const auto& texture = textures[unit];
        const PAddr address = texture.config.GetPhysicalAddress();
        if (texture.enabled && address >= first && address < last &&
            (unit != 0 || texture.config.type == TexturingRegs::TextureConfig::Texture2D)) {
            units |= 1u << unit;
        }
    }
    if (units == 0) {
        return false;
    }

    // What a pixel of a triangle takes lies between what its vertices take, with all of them in
    // front of the viewer; and coordinates within the texture are not wrapped, mirrored or
    // clamped anywhere else
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;
    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer_regs, output};
        if (!(shaded.pos.w.ToFloat32() > 0.f)) {
            return false;
        }
        for (u32 unit = 0; unit < textures.size(); unit++) {
            if (((units >> unit) & 1) == 0) {
                continue;
            }
            const auto& coordinate = unit == 0 ? shaded.tc0
                                     : (unit == 1 || texturing.main_config.texture2_use_coord1 != 0)
                                         ? shaded.tc1
                                         : shaded.tc2;
            const f32 s = coordinate.x.ToFloat32();
            const f32 t = coordinate.y.ToFloat32();
            if (!(s >= 0.f && s <= 1.f && t >= 0.f && t <= 1.f)) {
                units &= ~(1u << unit);
                continue;
            }
            const f32 x = s * static_cast<f32>(textures[unit].config.width);
            const f32 y = t * static_cast<f32>(textures[unit].config.height);
            if (index == 0) {
                bounds.x0[unit] = bounds.x1[unit] = x;
                bounds.y0[unit] = bounds.y1[unit] = y;
            } else {
                bounds.x0[unit] = std::min(bounds.x0[unit], x);
                bounds.x1[unit] = std::max(bounds.x1[unit], x);
                bounds.y0[unit] = std::min(bounds.y0[unit], y);
                bounds.y1[unit] = std::max(bounds.y1[unit], y);
            }
        }
        if (units == 0) {
            return false;
        }
    }
    for (u32 unit = 0; unit < textures.size(); unit++) {
        bounds.known[unit] = ((units >> unit) & 1) != 0;
    }
    return true;
}

bool PicaCore::TextureRowsOfDraw(bool is_indexed, VideoCore::DrawTextureRows& rows) {
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() || count < 3 ||
        count > 6) {
        return false;
    }
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();

    const auto& rasterizer = regs.internal.rasterizer;
    const f32 height = f24::FromRaw(rasterizer.viewport_size_y).ToFloat32() * 2.f;
    // The row each vertex ends up in and its three texture coordinates along the rows
    std::array<f32, 6> row{};
    std::array<std::array<f32, 3>, 6> coordinate{};
    f32 first_w = 0.f;
    u32 lowest = 0;
    u32 highest = 0;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};

        // With all vertices at one distance, what goes in a straight line with the rows at
        // the vertices does so at every pixel between them
        const f32 w = shaded.pos.w.ToFloat32();
        if (!(w > 0.f)) {
            return false;
        }
        if (index == 0) {
            first_w = w;
        } else if (std::abs(w - first_w) > 1e-5f * first_w) {
            return false;
        }
        row[index] = (shaded.pos.y.ToFloat32() / w + 1.f) * height / 2.f +
                     static_cast<f32>(rasterizer.viewport_corner.y);
        if (!std::isfinite(row[index])) {
            return false;
        }
        coordinate[index] = {shaded.tc0.y.ToFloat32(), shaded.tc1.y.ToFloat32(),
                             shaded.tc2.y.ToFloat32()};
        if (row[index] < row[lowest]) {
            lowest = index;
        }
        if (row[index] > row[highest]) {
            highest = index;
        }
    }
    const f32 span = row[highest] - row[lowest];
    if (!(span >= 1.f)) {
        return false;
    }
    // (All vertices are in front of the viewer, so what is drawn lies between them)
    rows.span_known = true;
    rows.bottom = row[lowest];
    rows.top = row[highest];

    // The line through the lowest and the highest vertex has to pass through all the
    // others, to within a small part of a texel of the largest texture there is
    constexpr f32 TOLERANCE = 1.f / 16384.f;
    bool any = false;
    for (u32 set = 0; set < 3; ++set) {
        const f32 scale = (coordinate[highest][set] - coordinate[lowest][set]) / span;
        const f32 offset = coordinate[lowest][set] - scale * row[lowest];
        bool on_the_line = std::isfinite(scale) && std::isfinite(offset);
        for (u32 index = 0; index < count && on_the_line; ++index) {
            on_the_line =
                std::abs(scale * row[index] + offset - coordinate[index][set]) <= TOLERANCE;
        }
        rows.known[set] = on_the_line;
        rows.scale[set] = scale;
        rows.offset[set] = offset;
        any = any || on_the_line;
    }
    return any || rows.span_known;
}

bool PicaCore::PixelCopyOfDraw(bool is_indexed, VideoCore::DrawPixelCopy& copy) {
    using Stage = TexturingRegs::TevStageConfig;
    const auto& pipeline = regs.internal.pipeline;
    const auto& texturing = regs.internal.texturing;
    const auto& target = regs.internal.framebuffer.framebuffer;
    const auto& merger = regs.internal.framebuffer.output_merger;
    const auto& rasterizer = regs.internal.rasterizer;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || !primitive_assembler.IsEmpty() || count < 3 ||
        count > 6) {
        return false;
    }

    // Every pixel of the viewport is written, all of it, and nothing else is: no depth, no
    // stencil
    if (!MayOverwriteArea(regs.internal).color ||
        (merger.depth_write_enable && target.allow_depth_stencil_write != 0) ||
        (regs.internal.framebuffer.HasStencil() && merger.stencil_test.enable)) {
        return false;
    }
    // What is written is the texel and nothing but it: the first combiner stage takes it as it
    // is, the others pass on what they are given, and no fog comes over it
    const auto stages = texturing.GetTevStages();
    for (std::size_t i = 0; i < stages.size(); i++) {
        const Stage& stage = stages[i];
        const Stage::Source source = i == 0 ? Stage::Source::Texture0 : Stage::Source::Previous;
        if (stage.color_source1 != source || stage.alpha_source1 != source ||
            stage.color_modifier1 != Stage::ColorModifier::SourceColor ||
            stage.alpha_modifier1 != Stage::AlphaModifier::SourceAlpha ||
            stage.color_op != Stage::Operation::Replace ||
            stage.alpha_op != Stage::Operation::Replace || stage.GetColorMultiplier() != 1 ||
            stage.GetAlphaMultiplier() != 1) {
            return false;
        }
    }
    if (texturing.fog_mode != TexturingRegs::FogMode::None) {
        return false;
    }
    // The texture is an image laid out as the target is, of which the texel nearest is taken.
    // (Colour buffers are kept the way textures are, in tiles of 8x8 pixels.)
    const auto& texture = texturing.texture0;
    const u32 width = target.GetWidth();
    const u32 height = target.GetHeight();
    if (!texturing.main_config.texture0_enable ||
        texture.type != TexturingRegs::TextureConfig::Texture2D ||
        texturing.texture0_format != TexturingRegs::TextureFormat::RGBA8 ||
        target.color_format != FramebufferRegs::ColorFormat::RGBA8 || texture.width != width ||
        texture.height != height || texture.mag_filter != TexturingRegs::TextureConfig::Nearest ||
        texture.min_filter != TexturingRegs::TextureConfig::Nearest || texture.lod.min_level != 0 ||
        target.IsFlipped()) {
        return false;
    }
    // The area: the viewport, whole tiles of it inside the target
    const auto viewport = rasterizer.GetViewportRect();
    if (viewport.left < 0 || viewport.bottom < 0 || viewport.right <= viewport.left ||
        viewport.top <= viewport.bottom || static_cast<u32>(viewport.right) > width ||
        static_cast<u32>(viewport.top) > height ||
        ((viewport.left | viewport.right | viewport.bottom | viewport.top) & 7) != 0 ||
        (width & 7) != 0 || (height & 7) != 0) {
        return false;
    }

    // Each vertex takes the texel at the place it is put at, all at one distance: so does every
    // pixel between them
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return false;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;
    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    ShaderEngine& engine = EngineForFewVertices();
    const f32 half_width = f24::FromRaw(rasterizer.viewport_size_x).ToFloat32();
    const f32 half_height = f24::FromRaw(rasterizer.viewport_size_y).ToFloat32();
    constexpr f32 TOLERANCE = 1.f / 128.f;
    f32 first_w = 0.f;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        engine.Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};
        const f32 w = shaded.pos.w.ToFloat32();
        if (!(w > 0.f)) {
            return false;
        }
        if (index == 0) {
            first_w = w;
        } else if (std::abs(w - first_w) > 1e-5f * first_w) {
            return false;
        }
        const f32 x = (shaded.pos.x.ToFloat32() / w + 1.f) * half_width +
                      static_cast<f32>(rasterizer.viewport_corner.x);
        const f32 y = (shaded.pos.y.ToFloat32() / w + 1.f) * half_height +
                      static_cast<f32>(rasterizer.viewport_corner.y);
        const f32 texel_x = shaded.tc0.x.ToFloat32() * static_cast<f32>(width);
        const f32 texel_y = shaded.tc0.y.ToFloat32() * static_cast<f32>(height);
        if (!(std::abs(texel_x - x) <= TOLERANCE) || !(std::abs(texel_y - y) <= TOLERANCE)) {
            return false;
        }
    }
    bool exactly = false;
    if (!CoversViewport(is_indexed, &exactly) || !exactly) {
        return false;
    }

    // As memory: rows of tiles, the topmost first, 64 pixels of 4 bytes to a tile
    const u32 row_stride = width * 8 * 4;
    const u32 offset = (height - static_cast<u32>(viewport.top)) / 8 * row_stride +
                       static_cast<u32>(viewport.left) * 8 * 4;
    copy.source = texture.GetPhysicalAddress() + offset;
    copy.dest = target.GetColorBufferPhysicalAddress() + offset;
    copy.row_bytes = static_cast<u32>(viewport.right - viewport.left) * 8 * 4;
    copy.stride_bytes = row_stride;
    copy.rows = static_cast<u32>(viewport.top - viewport.bottom) / 8;
    // It is carried out as a texture copy, which moves 16 bytes at a time
    // (GPU::CarryOutPixelCopy): a draw it could not stand for is drawn
    if (((copy.source | copy.dest) & 15) != 0) {
        return false;
    }
    // What is read is not what is written
    const u32 extent = copy.DestEnd() - copy.dest;
    return copy.source + extent <= copy.dest || copy.dest + extent <= copy.source;
}

#ifdef CITRA_ENABLE_TRACE_MARKERS
void PicaCore::DumpGeometryProgram() {
    const auto& pipeline = regs.internal.pipeline;
    if (pipeline.use_gs != PipelineRegs::UseGS::Yes) {
        return;
    }
    const auto& gs = regs.internal.gs;
    const auto& vs = regs.internal.vs;
    // Once for each program as it is configured
    static std::array<u64, 16> listed{};
    static u32 next_listed = 0;
    u64 key = gs_setup.GetProgramCodeHash() ^ (gs_setup.GetSwizzleDataHash() * 3);
    key ^= u64{gs.main_offset} << 48 ^ u64 { gs.input_buffer_config } << 16 ^ gs.output_mask;
    key ^= u64{pipeline.gs_config.mode.Value() == PipelineRegs::GSMode::Point ? 1u : 2u} << 40;
    key ^= u64{pipeline.vs_outmap_total_minus_1_a} << 44;
    if (std::ranges::find(listed, key) != listed.end()) {
        return;
    }
    listed[next_listed++ % listed.size()] = key;

    std::string inputs;
    for (u32 attr = 0; attr <= gs.max_input_attribute_index; attr++) {
        inputs += fmt::format("{}v{}", attr == 0 ? "" : ",", gs.GetRegisterForAttribute(attr));
    }
    std::string vs_inputs;
    for (u32 attr = 0; attr <= vs.max_input_attribute_index; attr++) {
        vs_inputs += fmt::format("{}v{}", attr == 0 ? "" : ",", vs.GetRegisterForAttribute(attr));
    }
    std::string ints;
    for (const auto& values : gs.int_uniforms) {
        ints += fmt::format(" ({},{},{})", values.x.Value(), values.y.Value(), values.z.Value());
    }
    CITRA_FRAME_DUMP(
        "  gs program {:016X} swizzle {:016X} main={} mode={} vs_outputs={} vs_output_mask={:04X} "
        "gs_inputs={} [{}] gs_output_mask={:04X} exclusive={} variable={} fixed_vertices={} "
        "stride={} start={} main_vertices={} input_to_uniform={} bools={:04X} ints={} | vs "
        "{:016X} main={} inputs [{}] | outmap total {}",
        gs_setup.GetProgramCodeHash(), gs_setup.GetSwizzleDataHash(), gs.main_offset.Value(),
        static_cast<u32>(pipeline.gs_config.mode.Value()),
        pipeline.vs_outmap_total_minus_1_a.Value() + 1, vs.output_mask.Value(),
        gs.max_input_attribute_index.Value() + 1, inputs, gs.output_mask.Value(),
        pipeline.gs_unit_exclusive_configuration.Value(), pipeline.variable_primitive.Value(),
        pipeline.gs_config.fixed_vertex_num_minus_1.Value() + 1,
        pipeline.gs_config.stride_minus_1.Value() + 1, pipeline.gs_config.start_index.Value(),
        pipeline.variable_vertex_main_num_minus_1 + 1, gs.input_to_uniform.Value(),
        gs.bool_uniforms.Value(), ints, vs_setup.GetProgramCodeHash(), vs.main_offset.Value(),
        vs_inputs, regs.internal.rasterizer.vs_output_total.Value());
    for (u32 i = 0; i < regs.internal.rasterizer.vs_output_total && i < 7; i++) {
        const auto& map = regs.internal.rasterizer.vs_output_attributes[i];
        CITRA_FRAME_DUMP("  gs outmap {}: {} {} {} {}", i, static_cast<u32>(map.map_x.Value()),
                         static_cast<u32>(map.map_y.Value()), static_cast<u32>(map.map_z.Value()),
                         static_cast<u32>(map.map_w.Value()));
    }
    const auto words = [](std::string_view name, std::span<const u32> data) {
        std::size_t last = data.size();
        while (last > 0 && data[last - 1] == 0) {
            last--;
        }
        for (std::size_t at = 0; at < last; at += 8) {
            std::string line;
            for (std::size_t i = at; i < std::min(at + 8, last); i++) {
                line += fmt::format(" {:08X}", data[i]);
            }
            CITRA_FRAME_DUMP("  gs {} {:04X}:{}", name, at, line);
        }
    };
    words("code", gs_setup.GetProgramCode());
    words("operands", gs_setup.GetSwizzleData());
    // The float uniforms it has now, which tell what its constants are
    for (u32 i = 0; i < 96; i++) {
        const auto& value = gs_setup.uniforms.f[i];
        if (value.x.ToFloat32() != 0.f || value.y.ToFloat32() != 0.f ||
            value.z.ToFloat32() != 0.f || value.w.ToFloat32() != 0.f) {
            CITRA_FRAME_DUMP("  gs c{}: {} {} {} {}", i, value.x.ToFloat32(), value.y.ToFloat32(),
                             value.z.ToFloat32(), value.w.ToFloat32());
        }
    }
}

void PicaCore::DumpMeshDraw(bool is_indexed) {
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const bool index_u16 = index_info.format != 0;
    const u8* index_address_8 =
        memory.GpuRead(base_address + index_info.offset, count * (index_u16 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        VideoCore::FrameStateDump::Line("  draw mesh: its indices are not in memory");
        return;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    shader_engine->SetupBatch(vs_setup, regs.internal.vs.main_offset);

    const auto& rasterizer = regs.internal.rasterizer;
    const f32 width = f24::FromRaw(rasterizer.viewport_size_x).ToFloat32() * 2.f;
    const f32 height = f24::FromRaw(rasterizer.viewport_size_y).ToFloat32() * 2.f;
    f32 lowest[4] = {1e30f, 1e30f, 1e30f, 1e30f};
    f32 highest[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    u32 behind = 0;
    u32 broken = 0;
    u32 lowest_vertex = 0xFFFFFFFF;
    u32 highest_vertex = 0;
    std::string first;
    // Inputs that are no ordinary numbers: the console multiplies an infinity by zero to zero,
    // a host GPU to "not a number", so these are where a mesh can differ between the two
    std::array<u32, 12> infinite_inputs{};
    std::array<u32, 12> nan_inputs{};
    std::array<f32, 12> largest_input{};
    std::string odd_vertex;
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        lowest_vertex = std::min(lowest_vertex, vertex);
        highest_vertex = std::max(highest_vertex, vertex);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        for (u32 attribute = 0; attribute < 12; attribute++) {
            bool odd = false;
            for (u32 component = 0; component < 4; component++) {
                const f32 value = input[attribute][component].ToFloat32();
                if (value != value) {
                    nan_inputs[attribute]++;
                    odd = true;
                } else if (std::abs(value) > 3.0e38f) {
                    infinite_inputs[attribute]++;
                    odd = true;
                } else {
                    largest_input[attribute] = std::max(largest_input[attribute], std::abs(value));
                }
            }
            if (odd && odd_vertex.empty()) {
                odd_vertex =
                    fmt::format(" the first: vertex #{} a{}=({},{},{},{})", vertex, attribute,
                                input[attribute].x.ToFloat32(), input[attribute].y.ToFloat32(),
                                input[attribute].z.ToFloat32(), input[attribute].w.ToFloat32());
            }
        }
        shader_unit.LoadInput(regs.internal.vs, input);
        shader_engine->Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};
        const f32 w = shaded.pos.w.ToFloat32();
        const f32 values[4] = {
            (shaded.pos.x.ToFloat32() / w + 1.f) * width / 2.f +
                static_cast<f32>(rasterizer.viewport_corner.x),
            (shaded.pos.y.ToFloat32() / w + 1.f) * height / 2.f +
                static_cast<f32>(rasterizer.viewport_corner.y),
            shaded.pos.z.ToFloat32() / w,
            w,
        };
        if (!(values[0] == values[0]) || !(values[1] == values[1]) || !(values[2] == values[2]) ||
            !(w == w)) {
            broken++;
        } else {
            behind += w <= 0.f;
            for (u32 i = 0; i < 4; i++) {
                lowest[i] = std::min(lowest[i], values[i]);
                highest[i] = std::max(highest[i], values[i]);
            }
        }
        if (index < 3) {
            first += fmt::format(" #{} in", vertex);
            for (u32 attribute = 0; attribute < 8; attribute++) {
                first +=
                    fmt::format("({:.3f},{:.3f},{:.3f},{:.3f})", input[attribute].x.ToFloat32(),
                                input[attribute].y.ToFloat32(), input[attribute].z.ToFloat32(),
                                input[attribute].w.ToFloat32());
            }
            first += fmt::format(
                " out pos({:.3f},{:.3f},{:.3f},{:.3f}) colour({:.3f},{:.3f},"
                "{:.3f},{:.3f}) tc0({:.4f},{:.4f})",
                shaded.pos.x.ToFloat32(), shaded.pos.y.ToFloat32(), shaded.pos.z.ToFloat32(), w,
                shaded.color.x.ToFloat32(), shaded.color.y.ToFloat32(), shaded.color.z.ToFloat32(),
                shaded.color.w.ToFloat32(), shaded.tc0.x.ToFloat32(), shaded.tc0.y.ToFloat32());
        }
    }
    std::string loaders;
    for (const auto& attribute_loader : pipeline.vertex_attributes.attribute_loaders) {
        if (attribute_loader.component_count != 0 && attribute_loader.byte_count != 0) {
            loaders += fmt::format(" +{:X}/{}x{}", attribute_loader.data_offset.Value(),
                                   attribute_loader.byte_count.Value(),
                                   attribute_loader.component_count.Value());
        }
    }
    // The attributes as the game declares them: b, ub, s or f and how many, or "fixed" for
    // one that has the same value for every vertex
    std::string attributes;
    for (u32 n = 0; n < pipeline.vertex_attributes.GetNumTotalAttributes(); n++) {
        if (pipeline.vertex_attributes.IsDefaultAttribute(n)) {
            attributes += fmt::format(" a{}=fixed", n);
            continue;
        }
        static constexpr std::array<const char*, 4> names{"b", "ub", "s", "f"};
        attributes += fmt::format(
            " a{}={}{}", n, names[static_cast<u32>(pipeline.vertex_attributes.GetFormat(n)) & 3],
            pipeline.vertex_attributes.GetNumElements(n));
    }
    // And the register of the shader each goes to, for as many as the shader takes
    attributes +=
        fmt::format("; the shader takes {}:", regs.internal.vs.max_input_attribute_index + 1);
    for (u32 n = 0; n <= regs.internal.vs.max_input_attribute_index; n++) {
        attributes += fmt::format(" a{}>v{}", n, regs.internal.vs.GetRegisterForAttribute(n));
    }
    VideoCore::FrameStateDump::Line(fmt::format(
        "  draw mesh, shaded here: x {:.1f} to {:.1f}, y {:.1f} to {:.1f} (pixels of the target), "
        "depth {:.4f} to {:.4f}, w {:.3f} to {:.3f}; {} of {} vertices behind the viewer, {} not "
        "numbers; vertices {} to {}; base {:08X} indices at {:08X} ({} bytes each) loaders{}; "
        "attributes{}",
        lowest[0], highest[0], lowest[1], highest[1], lowest[2], highest[2], lowest[3], highest[3],
        behind, count, broken, lowest_vertex, highest_vertex, base_address,
        base_address + index_info.offset, index_u16 ? 2 : 1, loaders, attributes));
    VideoCore::FrameStateDump::Line("  draw mesh, its first vertices:" + first);
    std::string odd_inputs = "  draw mesh, inputs that are no ordinary numbers:";
    bool any_odd = false;
    for (u32 attribute = 0; attribute < 12; attribute++) {
        if (infinite_inputs[attribute] != 0 || nan_inputs[attribute] != 0) {
            odd_inputs += fmt::format(" a{}: {} infinite, {} not numbers;", attribute,
                                      infinite_inputs[attribute], nan_inputs[attribute]);
            any_odd = true;
        }
    }
    for (u32 i = 0; i < 96; i++) {
        const auto& value = vs_setup.uniforms.f[i];
        for (u32 component = 0; component < 4; component++) {
            const f32 number = value[component].ToFloat32();
            if (number != number || std::abs(number) > 3.0e38f) {
                odd_inputs +=
                    fmt::format(" c{}=({},{},{},{});", i, value.x.ToFloat32(), value.y.ToFloat32(),
                                value.z.ToFloat32(), value.w.ToFloat32());
                any_odd = true;
                break;
            }
        }
    }
    if (!any_odd) {
        odd_inputs += " none";
    }
    odd_inputs += odd_vertex;
    odd_inputs += "; largest ordinary value of each attribute:";
    for (u32 attribute = 0; attribute < pipeline.vertex_attributes.GetNumTotalAttributes();
         attribute++) {
        odd_inputs += fmt::format(" a{} {:.4g}", attribute, largest_input[attribute]);
    }
    VideoCore::FrameStateDump::Line(std::move(odd_inputs));
    std::string uniforms = "  draw uniforms: bools";
    for (u32 i = 0; i < 16; i++) {
        uniforms += vs_setup.uniforms.b[i] ? '1' : '0';
    }
    for (u32 i = 0; i < 4; i++) {
        const auto& value = vs_setup.uniforms.i[i];
        uniforms += fmt::format(" i{}=({},{},{},{})", i, value.x, value.y, value.z, value.w);
    }
    u32 shown = 0;
    for (u32 i = 0; i < 96; i++) {
        const auto& value = vs_setup.uniforms.f[i];
        // All of the last ones, where games keep constants, and the others while there is room
        if (i < 88 && shown >= 64) {
            continue;
        }
        if (value.x.ToFloat32() != 0.f || value.y.ToFloat32() != 0.f ||
            value.z.ToFloat32() != 0.f || value.w.ToFloat32() != 0.f) {
            uniforms += fmt::format(" c{}=({:.3f},{:.3f},{:.3f},{:.3f})", i, value.x.ToFloat32(),
                                    value.y.ToFloat32(), value.z.ToFloat32(), value.w.ToFloat32());
            shown++;
        }
    }
    VideoCore::FrameStateDump::Line(std::move(uniforms));
}

void PicaCore::DumpSmallDraw(bool is_indexed) {
    const auto& pipeline = regs.internal.pipeline;
    const u32 count = pipeline.num_vertices;
    if (pipeline.use_gs != PipelineRegs::UseGS::No || count == 0) {
        return;
    }
    if (count > MAX_COVER_VERTICES) {
        DumpMeshDraw(is_indexed);
        return;
    }
    // Of a mesh only where its vertices end up
    const bool whole = count <= 6;
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (is_indexed && index_address_8 == nullptr) {
        return;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    const VertexLoader loader(memory, pipeline);
    ShaderUnit shader_unit;
    shader_engine->SetupBatch(vs_setup, regs.internal.vs.main_offset);

    const auto& rasterizer = regs.internal.rasterizer;
    const f32 width = f24::FromRaw(rasterizer.viewport_size_x).ToFloat32() * 2.f;
    const f32 height = f24::FromRaw(rasterizer.viewport_size_y).ToFloat32() * 2.f;
    std::string text =
        whole ? "  draw vertices (pixel in the target; texture coordinates 0, 1, 2; colour; depth):"
              : "  draw vertices (pixel in the target; depth):";
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        shader_unit.LoadInput(regs.internal.vs, input);
        shader_engine->Run(vs_setup, shader_unit);
        AttributeBuffer output;
        shader_unit.WriteOutput(regs.internal.vs, output);
        const OutputVertex shaded{rasterizer, output};
        const f32 w = shaded.pos.w.ToFloat32();
        const f32 x = (shaded.pos.x.ToFloat32() / w + 1.f) * width / 2.f +
                      static_cast<f32>(rasterizer.viewport_corner.x);
        const f32 y = (shaded.pos.y.ToFloat32() / w + 1.f) * height / 2.f +
                      static_cast<f32>(rasterizer.viewport_corner.y);
        if (!whole) {
            text += fmt::format(" [{:.2f},{:.2f}; {:.4f}]", x, y, shaded.pos.z.ToFloat32() / w);
            continue;
        }
        text += fmt::format(
            " [{:.2f},{:.2f}; {:.4f},{:.4f}; {:.4f},{:.4f}; {:.4f},{:.4f}; "
            "{:.3f},{:.3f},{:.3f},{:.3f}; {:.6f}]",
            x, y, shaded.tc0.x.ToFloat32(), shaded.tc0.y.ToFloat32(), shaded.tc1.x.ToFloat32(),
            shaded.tc1.y.ToFloat32(), shaded.tc2.x.ToFloat32(), shaded.tc2.y.ToFloat32(),
            shaded.color.x.ToFloat32(), shaded.color.y.ToFloat32(), shaded.color.z.ToFloat32(),
            shaded.color.w.ToFloat32(), shaded.pos.z.ToFloat32() / w);
    }
    VideoCore::FrameStateDump::Line(std::move(text));
    if (!whole) {
        return;
    }
    // What went into the shader: the vertices as loaded (which of them, and their first
    // attributes) and the float uniforms that are not zero. Tells a draw whose data is wrong
    // from one whose constants are.
    std::string inputs =
        fmt::format("  draw inputs: base {:08X} indices at {:08X} ({} bytes each) loaders",
                    base_address, base_address + index_info.offset, index_u16 ? 2 : 1);
    for (const auto& attribute_loader : pipeline.vertex_attributes.attribute_loaders) {
        if (attribute_loader.component_count != 0 && attribute_loader.byte_count != 0) {
            inputs += fmt::format(" +{:X}/{}", attribute_loader.data_offset.Value(),
                                  attribute_loader.byte_count.Value());
        }
    }
    inputs += " |";
    for (u32 index = 0; index < count; ++index) {
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);
        AttributeBuffer input;
        loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);
        inputs += fmt::format(" #{}", vertex);
        for (u32 attribute = 0; attribute < 3; attribute++) {
            inputs += fmt::format("({:.3f},{:.3f},{:.3f},{:.3f})", input[attribute].x.ToFloat32(),
                                  input[attribute].y.ToFloat32(), input[attribute].z.ToFloat32(),
                                  input[attribute].w.ToFloat32());
        }
    }
    VideoCore::FrameStateDump::Line(std::move(inputs));
    std::string uniforms = "  draw uniforms:";
    u32 shown = 0;
    for (u32 i = 0; i < 96 && shown < 48; i++) {
        const auto& value = vs_setup.uniforms.f[i];
        if (value.x.ToFloat32() != 0.f || value.y.ToFloat32() != 0.f ||
            value.z.ToFloat32() != 0.f || value.w.ToFloat32() != 0.f) {
            uniforms += fmt::format(" c{}=({:.3f},{:.3f},{:.3f},{:.3f})", i, value.x.ToFloat32(),
                                    value.y.ToFloat32(), value.z.ToFloat32(), value.w.ToFloat32());
            shown++;
        }
    }
    VideoCore::FrameStateDump::Line(std::move(uniforms));
}
#endif

void PicaCore::LoadVertices(bool is_indexed) {
    // Read and validate vertex information from the loaders
    const auto& pipeline = regs.internal.pipeline;
    const PAddr base_address = pipeline.vertex_attributes.GetPhysicalBaseAddress();
    const auto loader = VertexLoader(memory, pipeline);
    regs.internal.rasterizer.ValidateSemantics();

    // Locate index buffer.
    const auto& index_info = pipeline.index_array;
    const u8* index_address_8 = memory.GpuRead(
        base_address + index_info.offset, pipeline.num_vertices * (index_info.format != 0 ? 2 : 1));
    if (index_address_8 == nullptr) {
        // Mario & Luigi: Superstar Saga sets an invalid base address
        // for the vertex attributes. Return early if that is the case.
        return;
    }
    const u16* index_address_16 = reinterpret_cast<const u16*>(index_address_8);
    const bool index_u16 = index_info.format != 0;

    // What is read here is read when the list is decoded, which may be after the game was
    // told it is done
    if (pipeline.num_vertices != 0) {
        u32 lowest = pipeline.vertex_offset;
        u32 highest = pipeline.vertex_offset + pipeline.num_vertices - 1;
        if (is_indexed) {
            memory.NoteGpuReference(base_address + index_info.offset,
                                    pipeline.num_vertices * (index_u16 ? 2 : 1),
                                    Memory::GpuReference::IndexData);
            lowest = 0xFFFF;
            highest = 0;
            for (u32 index = 0; index < pipeline.num_vertices; ++index) {
                const u32 vertex = index_u16 ? index_address_16[index] : index_address_8[index];
                lowest = std::min(lowest, vertex);
                highest = std::max(highest, vertex);
            }
        }
        for (const auto& attribute_loader : pipeline.vertex_attributes.attribute_loaders) {
            if (attribute_loader.component_count != 0 && attribute_loader.byte_count != 0) {
                memory.NoteGpuReference(base_address + attribute_loader.data_offset +
                                            lowest * attribute_loader.byte_count,
                                        (highest - lowest + 1) * attribute_loader.byte_count,
                                        Memory::GpuReference::VertexData);
            }
        }
    }

    // Simple circular-replacement vertex cache
    const std::size_t VERTEX_CACHE_SIZE = 64;
    std::array<bool, VERTEX_CACHE_SIZE> vertex_cache_valid{};
    std::array<u16, VERTEX_CACHE_SIZE> vertex_cache_ids;
    std::array<AttributeBuffer, VERTEX_CACHE_SIZE> vertex_cache;
    u32 vertex_cache_pos = 0;

    // Compile the vertex shader for this batch.
    ShaderUnit shader_unit;
    AttributeBuffer vs_output;
    // A batch of a few hundred vertices is interpreted in less time than the recompiler
    // takes for a shader it has not seen, so it does not wait for it
    constexpr u32 FEW_VERTICES = 512;
    ShaderEngine* engine = shader_engine.get();
    if (pipeline.num_vertices <= FEW_VERTICES && pipeline.use_gs == PipelineRegs::UseGS::No) {
        engine = &EngineForFewVertices();
    } else {
        shader_engine->SetupBatch(vs_setup, regs.internal.vs.main_offset);
    }

    // Setup geometry pipeline in case we are using a geometry shader.
    geometry_pipeline.Reconfigure();
    geometry_pipeline.Setup(shader_engine.get());
    ASSERT(!geometry_pipeline.NeedIndexInput() || is_indexed);

    for (u32 index = 0; index < pipeline.num_vertices; ++index) {
        // Indexed rendering doesn't use the start offset
        const u32 vertex = is_indexed
                               ? (index_u16 ? index_address_16[index] : index_address_8[index])
                               : (index + pipeline.vertex_offset);

        bool vertex_cache_hit = false;
        if (is_indexed) {
            if (geometry_pipeline.NeedIndexInput()) {
                geometry_pipeline.SubmitIndex(vertex);
                continue;
            }

            for (u32 i = 0; i < VERTEX_CACHE_SIZE; ++i) {
                if (vertex_cache_valid[i] && vertex == vertex_cache_ids[i]) {
                    vs_output = vertex_cache[i];
                    vertex_cache_hit = true;
                    break;
                }
            }
        }

        if (!vertex_cache_hit) {
            // Initialize data for the current vertex
            AttributeBuffer input;
            loader.LoadVertex(base_address, index, vertex, input, input_default_attributes);

            // Record vertex processing to the debugger.
            if (debug_context) {
                debug_context->OnEvent(DebugContext::Event::VertexShaderInvocation,
                                       std::addressof(input));
            }

            // Invoke the vertex shader for this vertex.
            shader_unit.LoadInput(regs.internal.vs, input);
            engine->Run(vs_setup, shader_unit);
            shader_unit.WriteOutput(regs.internal.vs, vs_output);

            // Cache the vertex when doing indexed rendering.
            if (is_indexed) {
                vertex_cache[vertex_cache_pos] = vs_output;
                vertex_cache_valid[vertex_cache_pos] = true;
                vertex_cache_ids[vertex_cache_pos] = vertex;
                vertex_cache_pos = (vertex_cache_pos + 1) % VERTEX_CACHE_SIZE;
            }
        }

        // Send to geometry pipeline
        geometry_pipeline.SubmitVertex(vs_output);
    }
}

namespace {

/// The first of the two registers that start a jump, among the places of SCAN_SLOTS
constexpr s8 SCAN_JUMP = static_cast<s8>(PicaCore::ListScanState::Count);
/// And the first of the registers a draw's vertices and indices are found by, which are the
/// first of the pipeline's (ListScanState::vertex), with the register that is
constexpr s8 SCAN_VERTEX = SCAN_JUMP + 2;
constexpr u32 SCAN_VERTEX_FIRST = PICA_REG_INDEX(pipeline);
/// And the first of the registers that say where draws write (ListScanState::framebuffer)
constexpr s8 SCAN_FB = static_cast<s8>(SCAN_VERTEX + PicaCore::ListScanState::VERTEX_REGS);
constexpr std::array<u32, PicaCore::ListScanState::FbCount> SCAN_FB_REGS{
    PICA_REG_INDEX(framebuffer.framebuffer.depth_format),
    PICA_REG_INDEX(framebuffer.framebuffer.color_format),
    PICA_REG_INDEX(framebuffer.framebuffer.depth_buffer_address),
    PICA_REG_INDEX(framebuffer.framebuffer.color_buffer_address),
    PICA_REG_INDEX(framebuffer.framebuffer.color_buffer_address) + 1,
};
static_assert(PICA_REG_INDEX(pipeline.trigger_draw_indexed) <
              SCAN_VERTEX_FIRST + PicaCore::ListScanState::VERTEX_REGS);
static_assert(PICA_REG_INDEX(pipeline.command_buffer.size[0]) >=
              SCAN_VERTEX_FIRST + PicaCore::ListScanState::VERTEX_REGS);

/// For each register what TakeCalledLists has to do with it: -1 nothing, a place in
/// ListScanState::regs for one it follows, SCAN_JUMP and SCAN_JUMP + 1 for the two that start
/// a jump
constexpr std::array<s8, RegsInternal::NUM_REGS> SCAN_SLOTS = [] {
    using State = PicaCore::ListScanState;
    std::array<s8, RegsInternal::NUM_REGS> slots{};
    for (s8& slot : slots) {
        slot = -1;
    }
    slots[PICA_REG_INDEX(irq_request)] = State::IrqRequest;
    slots[PICA_REG_INDEX(irq_compare)] = State::IrqCompare;
    slots[PICA_REG_INDEX(irq_autostop)] = State::IrqAutostop;
    slots[PICA_REG_INDEX(pipeline.command_buffer.size[0])] = State::Size0;
    slots[PICA_REG_INDEX(pipeline.command_buffer.size[0]) + 1] = State::Size1;
    slots[PICA_REG_INDEX(pipeline.command_buffer.addr[0])] = State::Addr0;
    slots[PICA_REG_INDEX(pipeline.command_buffer.addr[0]) + 1] = State::Addr1;
    slots[PICA_REG_INDEX(pipeline.command_buffer.trigger[0])] = SCAN_JUMP;
    slots[PICA_REG_INDEX(pipeline.command_buffer.trigger[0]) + 1] = SCAN_JUMP + 1;
    for (u32 i = 0; i < State::VERTEX_REGS; i++) {
        slots[SCAN_VERTEX_FIRST + i] = static_cast<s8>(SCAN_VERTEX + i);
    }
    for (u32 i = 0; i < State::FbCount; i++) {
        slots[SCAN_FB_REGS[i]] = static_cast<s8>(SCAN_FB + i);
    }
    return slots;
}();

/// Whether any of the registers `low` to `high` is one that says where draws write
constexpr bool RunHasFbSlot(u32 low, u32 high) {
    return low <= SCAN_FB_REGS[PicaCore::ListScanState::FbDims] &&
           high >= SCAN_FB_REGS[PicaCore::ListScanState::FbDepthFormat];
}

/// Whether any of the registers `low` to `high` is one TakeCalledLists has to do with
constexpr bool RunHasScanSlot(u32 low, u32 high) {
    const auto has = [low, high](u32 reg) { return low <= reg && reg <= high; };
    return has(PICA_REG_INDEX(irq_request)) || has(PICA_REG_INDEX(irq_compare)) ||
           has(PICA_REG_INDEX(irq_autostop)) ||
           (low <= PICA_REG_INDEX(pipeline.command_buffer.trigger[0]) + 1 &&
            high >= PICA_REG_INDEX(pipeline.command_buffer.size[0]));
}

/// And whether any of them is one a draw's vertices and indices are found by
constexpr bool RunHasVertexSlot(u32 low, u32 high) {
    return low < SCAN_VERTEX_FIRST + PicaCore::ListScanState::VERTEX_REGS &&
           high >= SCAN_VERTEX_FIRST;
}

/// A draw is about to be found in a list that is handed over: tells the memory system what
/// vertex and index data it reads, which is what LoadVertices and the rasterizers'
/// AnalyzeVertexArray read for it (or more), so that the pages of it the game keeps writing
/// are copied for the list. `words` are the pipeline's first registers as the lists leave
/// them.
void WantDrawReads(Memory::MemorySystem& memory,
                   const std::array<u32, PicaCore::ListScanState::VERTEX_REGS>& words,
                   bool indexed) {
    // Read as the pipeline's own registers are (what lies behind the first of them is not
    // looked at)
    PipelineRegs pipeline;
    std::memcpy(static_cast<void*>(&pipeline), words.data(), sizeof(words));
    const u32 count = pipeline.num_vertices;
    if (count == 0) {
        return;
    }
    const auto& attributes = pipeline.vertex_attributes;
    const PAddr base = attributes.GetPhysicalBaseAddress();
    u32 lowest = pipeline.vertex_offset;
    u32 highest = pipeline.vertex_offset + count - 1;
    if (indexed) {
        const bool index_u16 = static_cast<u32>(pipeline.index_array.format.Value()) != 0;
        const PAddr index_addr = base + pipeline.index_array.offset;
        const u32 index_bytes = count * (index_u16 ? 2 : 1);
        memory.WantCopyOf(index_addr, index_bytes);
        // Which vertices it reads is in the indices. They are looked through only if a
        // volatile page lies where the vertices of some loader can be at all.
        bool any = false;
        for (const auto& loader : attributes.attribute_loaders) {
            any |= loader.component_count != 0 && loader.byte_count != 0 &&
                   memory.HasVolatileIn(base + loader.data_offset, 0x10000 * loader.byte_count);
        }
        if (!any) {
            return;
        }
        const u8* const indices = memory.GetPhysicalPointer(index_addr);
        if (indices == nullptr) {
            // (The decoder draws nothing then)
            return;
        }
        if (memory.PhysicalBytesFrom(index_addr) < index_bytes) {
            // Indices that run out of the memory they are in: any vertex
            lowest = 0;
            highest = 0xFFFF;
        } else if (index_u16) {
            const auto [least, most] = Common::FindMinMax(
                std::span<const u16>{reinterpret_cast<const u16*>(indices), count});
            lowest = least;
            highest = most;
        } else {
            const auto [least, most] = Common::FindMinMax(std::span<const u8>{indices, count});
            lowest = least;
            highest = most;
        }
    }
    for (const auto& loader : attributes.attribute_loaders) {
        if (loader.component_count != 0 && loader.byte_count != 0) {
            memory.WantCopyOf(base + loader.data_offset + lowest * loader.byte_count,
                              (highest - lowest + 1) * loader.byte_count);
        }
    }
}

} // Anonymous namespace

PicaCore::ListScanState PicaCore::ListScanStateNow() const {
    const auto& reg = regs.internal.reg_array;
    ListScanState state;
    for (u32 id = 0; id < RegsInternal::NUM_REGS; id++) {
        if (const s8 slot = SCAN_SLOTS[id]; slot >= 0 && slot < SCAN_JUMP) {
            state.regs[slot] = reg[id];
        }
    }
    for (u32 i = 0; i < ListScanState::VERTEX_REGS; i++) {
        state.vertex[i] = reg[SCAN_VERTEX_FIRST + i];
    }
    for (u32 i = 0; i < ListScanState::FbCount; i++) {
        state.framebuffer[i] = reg[SCAN_FB_REGS[i]];
    }
    return state;
}

bool PicaCore::TakeCalledLists(Memory::MemorySystem& memory, const u8* bytes, u32 size,
                               u32 readable, ListScanState& state, bool follow_draws,
                               std::vector<CalledListCopy>& lists, std::vector<u8>& taken,
                               std::vector<std::pair<PAddr, u32>>* targets) {
    // The buffers draws write into as the registers name them now (with sizes that cannot be
    // a buffer's taken as no buffer: the registers may be on the way from one to another)
    const auto note_targets = [&] {
        if (targets == nullptr) {
            return;
        }
        using State = ListScanState;
        const u32 dims = state.framebuffer[State::FbDims];
        const u32 width = dims & 0x7FF;
        const u32 height = ((dims >> 12) & 0x3FF) + 1;
        if (width == 0 || width > 1024 || height > 1024) {
            return;
        }
        constexpr std::array<u32, 8> COLOUR_BYTES{4, 3, 2, 2, 2, 4, 4, 4};
        constexpr std::array<u32, 4> DEPTH_BYTES{2, 2, 3, 4};
        const auto add = [&](u32 location, u32 bytes_per_pixel) {
            const PAddr addr = (location & 0x0FFFFFFF) * 8;
            const u32 span = width * height * bytes_per_pixel;
            if (addr == 0) {
                return;
            }
            for (const auto& [known, known_size] : *targets) {
                if (known == addr && known_size >= span) {
                    return;
                }
            }
            // (More than a frame draws into: the rest are not told)
            if (targets->size() < 32) {
                targets->emplace_back(addr, span);
            }
        };
        add(state.framebuffer[State::FbColorAddr],
            COLOUR_BYTES[(state.framebuffer[State::FbColorFormat] >> 16) & 7]);
        add(state.framebuffer[State::FbDepthAddr],
            DEPTH_BYTES[state.framebuffer[State::FbDepthFormat] & 3]);
    };
    note_targets();

    // More than any game's frame has (Kirby: Planet Robobot jumps some 3000 times a frame).
    // A list that jumps to itself would go on for ever.
    constexpr std::size_t MOST_LISTS = 32768;
    constexpr std::size_t MOST_BYTES = 16 << 20;

    // The list being followed: its words, how many of them are the list and how many may be
    // read. This walks as ProcessCmdList does, down to what that does with a command whose
    // parameters reach beyond its list, so that the two come by the same jumps.
    const u32* head = reinterpret_cast<const u32*>(bytes);
    u32 length = size / sizeof(u32);
    u32 words = std::max(readable, size) / sizeof(u32);
    u32 index = 0;
    bool stop = false;
    bool all = true;
    // Of the list jumped to that the walk is in (none while it is in the list handed over):
    // where it is in memory and in `taken`, how much of it is there to take and was taken
    bool in_taken = false;
    PAddr taken_addr = 0;
    std::size_t taken_offset = 0;
    u32 taken_in_memory = 0;
    u32 taken_bytes = 0;

    const auto handle = [&](u32 id, u32 value, u32 mask) {
        const s8 slot = SCAN_SLOTS[id];
        if (slot >= SCAN_FB) {
            // Where draws write
            const u32 write_mask = ExpandBitsToBytes[mask];
            u32& word = state.framebuffer[static_cast<u32>(slot - SCAN_FB)];
            const u32 before = word;
            word = (word & ~write_mask) | (value & write_mask);
            if (word != before) {
                note_targets();
            }
            return;
        }
        if (slot >= SCAN_VERTEX) {
            // Where a draw's vertices and indices are, and the draw itself
            const u32 write_mask = ExpandBitsToBytes[mask];
            u32& word = state.vertex[static_cast<u32>(slot - SCAN_VERTEX)];
            word = (word & ~write_mask) | (value & write_mask);
            if (id == PICA_REG_INDEX(pipeline.trigger_draw) ||
                id == PICA_REG_INDEX(pipeline.trigger_draw_indexed)) {
                state.draws_followed++;
                WantDrawReads(memory, state.vertex,
                              id == PICA_REG_INDEX(pipeline.trigger_draw_indexed));
            }
            return;
        }
        if (slot < SCAN_JUMP) {
            const u32 write_mask = ExpandBitsToBytes[mask];
            state.regs[slot] = (state.regs[slot] & ~write_mask) | (value & write_mask);
            // The interrupt a list ends with: the decoder stops there
            stop = static_cast<u32>(slot) == ListScanState::IrqRequest &&
                   any_byte_match(state.regs[ListScanState::IrqRequest],
                                  state.regs[ListScanState::IrqCompare]) &&
                   state.regs[ListScanState::IrqAutostop] != 0;
            return;
        }
        // A jump: the list goes on in another one
        const u32 which = static_cast<u32>(slot - SCAN_JUMP);
        const PAddr addr = 8 * (state.regs[ListScanState::Addr0 + which] & 0x0FFFFFFF);
        const u32 list_size = 8 * (state.regs[ListScanState::Size0 + which] & 0x000FFFFF);
        const u32 in_memory = memory.PhysicalBytesFrom(addr);
        if (list_size == 0 || in_memory < list_size) {
            // Nothing there to go on with: the decoder ends the list here as well
            stop = true;
            return;
        }
        if (lists.size() >= MOST_LISTS || taken.size() + list_size > MOST_BYTES) {
            all = false;
            stop = true;
            return;
        }
        // The list and the two words after it, which the decoder reads where a list has an
        // odd number of words. More of what follows only once a command reaches there.
        const u32 take = std::min(in_memory, list_size + 8);
        const std::size_t offset = (taken.size() + 7) & ~std::size_t{7};
        taken.resize(offset);
        const u8* const from = memory.GetPhysicalPointer(addr);
        taken.insert(taken.end(), from, from + take);
        lists.push_back(CalledListCopy{addr, list_size, static_cast<u32>(offset)});
        in_taken = true;
        taken_addr = addr;
        taken_offset = offset;
        taken_in_memory = in_memory;
        taken_bytes = take;
        // (`taken` may have moved: the walk is in it only from here to the next jump)
        head = reinterpret_cast<const u32*>(taken.data() + offset);
        length = list_size / sizeof(u32);
        words = take / sizeof(u32);
        index = 0;
    };

    while (index < length && !stop) {
        if (index % 2 != 0) {
            index++;
        }
        if (index + 1 >= words) {
            break;
        }
        const u32 value = head[index];
        const CommandHeader header{head[index + 1]};
        index += 2;
        const u32 id = header.cmd_id;
        const u32 count = header.extra_data_length;
        const s8 own_slot = id < RegsInternal::NUM_REGS ? SCAN_SLOTS[id] : s8{-1};
        const bool followed =
            own_slot >= 0 && (own_slot < SCAN_VERTEX || own_slot >= SCAN_FB || follow_draws);
        if (followed) [[unlikely]] {
            handle(id, value, header.parameter_mask);
            if (stop) {
                break;
            }
        }
        if (count == 0) {
            continue;
        }
        // The parameters that follow, read where the list is now: after a jump that is the
        // beginning of the list jumped to
        const u32 first = index;
        index += count;
        if (first + count > words && in_taken) [[unlikely]] {
            // It says it has more parameters than its list has room for. They are read from
            // what follows the list in memory, which is taken along now: the list is the last
            // in `taken`, so it is added on.
            const u32 want = std::min<u64>(taken_in_memory, u64{first + count} * sizeof(u32) + 8);
            if (want > taken_bytes) {
                const u8* const from = memory.GetPhysicalPointer(taken_addr);
                taken.insert(taken.end(), from + taken_bytes, from + want);
                taken_bytes = want;
                head = reinterpret_cast<const u32*>(taken.data() + taken_offset);
                words = want / sizeof(u32);
            }
        }
        const u32 have = first < words ? std::min(count, words - first) : 0;
        if (have == 0) {
            continue;
        }
        if (!header.group_commands) {
            // The same register again and again: it keeps the last, and what writing it sets
            // off comes to the same however often
            if (followed) [[unlikely]] {
                handle(id, head[first + have - 1], header.parameter_mask);
            }
            continue;
        }
        // The registers after it, one after the other. Those followed are picked out first:
        // a jump among them moves the walk, and the rest are still the old list's.
        if (!RunHasScanSlot(id + 1, id + have) && !RunHasFbSlot(id + 1, id + have) &&
            !(follow_draws && RunHasVertexSlot(id + 1, id + have))) [[likely]] {
            continue;
        }
        // (No more of them than there are places in SCAN_SLOTS)
        std::array<std::pair<u32, u32>, 64> found;
        u32 found_count = 0;
        for (u32 i = 0; i < have && id + 1 + i < RegsInternal::NUM_REGS; i++) {
            const s8 slot = SCAN_SLOTS[id + 1 + i];
            if (slot >= 0 && (slot < SCAN_VERTEX || slot >= SCAN_FB || follow_draws) &&
                found_count < found.size()) {
                found[found_count++] = {id + 1 + i, head[first + i]};
            }
        }
        for (u32 i = 0; i < found_count && !stop; i++) {
            handle(found[i].first, found[i].second, header.parameter_mask);
        }
    }
    // Whatever the decoder reads behind the last list is in the buffer: also where a list
    // ends with the memory it is in, and nothing could be taken of what follows
    if (!taken.empty()) {
        taken.resize(taken.size() + LIST_SLACK);
    }
    return all;
}

const u8* PicaCore::TakenCalledList(PAddr addr, u32 size) {
    if (called_lists == nullptr) {
        return nullptr;
    }
    // The copies are in the order of the jumps. (The one before once more: a jump that is
    // written several times over.)
    const auto is = [&](std::size_t at) {
        return at < called_lists->size() && (*called_lists)[at].addr == addr &&
               (*called_lists)[at].size == size;
    };
    const u8* copy = nullptr;
    if (is(called_next)) {
        copy = called_bytes + (*called_lists)[called_next].offset;
        called_next++;
    } else if (called_next != 0 && is(called_next - 1)) {
        copy = called_bytes + (*called_lists)[called_next - 1].offset;
    }
    if (copy == nullptr) {
        (called_next >= called_lists->size() ? called_past_copies : called_another)
            .fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    called_from_copy.fetch_add(1, std::memory_order_relaxed);
    // For the log: whether the game has written to the list since it handed it over
    if (const u8* const now = memory.GetPhysicalPointer(addr);
        now != nullptr && std::memcmp(copy, now, size) != 0) {
        called_rewritten.fetch_add(1, std::memory_order_relaxed);
        static std::atomic<u32> told{};
        if (told.fetch_add(1, std::memory_order_relaxed) < 6) {
            LOG_INFO(HW_GPU,
                     "A list a command list jumps to ({:08X}, {} bytes) was written to by the "
                     "game between its hand-over and its decoding; decoded as it was at "
                     "hand-over",
                     addr, size);
        }
    }
    return copy;
}

PicaCore::RenderPropertiesGuess PicaCore::GuessCmdRenderProperties(PAddr list, u32 size) {
    constexpr size_t max_iterations = 0x100;

    RenderPropertiesGuess find_info{};

    find_info.vp_height = regs.internal.rasterizer.viewport_size_y.Value();
    find_info.paddr = regs.internal.framebuffer.framebuffer.color_buffer_address.Value() * 8;

    // Initialize command list tracking.
    const u8* head = memory.GetPhysicalPointer(list);
    if (head == nullptr) {
        return find_info;
    }
    cmd_list.Reset(list, head, size);

    auto process_write = [this, &find_info](u32 cmd_id, u32 value) {
        switch (cmd_id) {
        case PICA_REG_INDEX(rasterizer.viewport_size_y):
            find_info.vp_height = value;
            find_info.vp_heigh_found = true;
            break;
        case PICA_REG_INDEX(framebuffer.framebuffer.color_buffer_address):
            find_info.paddr = value * 8;
            find_info.paddr_found = true;
            break;
        case PICA_REG_INDEX(pipeline.trigger_draw):
        case PICA_REG_INDEX(pipeline.trigger_draw_indexed):
            find_info.has_draw = true;
            break;
        [[unlikely]] case PICA_REG_INDEX(pipeline.command_buffer.trigger[0]):
        [[unlikely]] case PICA_REG_INDEX(pipeline.command_buffer.trigger[1]): {
            const u32 index =
                static_cast<u32>(cmd_id - PICA_REG_INDEX(pipeline.command_buffer.trigger[0]));
            const PAddr addr = regs.internal.pipeline.command_buffer.GetPhysicalAddress(index);
            const u32 size = regs.internal.pipeline.command_buffer.GetSize(index);
            const u8* head = memory.GetPhysicalPointer(addr);
            if (head != nullptr) {
                cmd_list.Reset(addr, head, size);
            }
            break;
        }
        default:
            break;
        }
        return find_info.vp_heigh_found && find_info.paddr_found && find_info.has_draw;
    };

    size_t iterations = 0;
    while (cmd_list.current_index < cmd_list.length && iterations < max_iterations) {
        // Align read pointer to 8 bytes
        if (cmd_list.current_index % 2 != 0) {
            cmd_list.current_index++;
        }

        // Read the header and the value to write.
        const u32 value = cmd_list.head[cmd_list.current_index++];
        const CommandHeader header{cmd_list.head[cmd_list.current_index++]};

        // Write to the requested PICA register.
        if (process_write(header.cmd_id, value))
            break;

        // Write any extra paramters as well.
        for (u32 i = 0; i < header.extra_data_length; ++i) {
            const u32 cmd = header.cmd_id + (header.group_commands ? i + 1 : 0);
            const u32 extra_value = cmd_list.head[cmd_list.current_index++];
            if (process_write(cmd, extra_value))
                break;
        }

        iterations++;
    }

    return find_info;
}

template <class Archive>
void PicaCore::CommandList::serialize(Archive& ar, const u32 file_version) {
    ar & addr;
    ar & length;
    ar & current_index;
    if (Archive::is_loading::value) {
        const u8* ptr = Core::System::GetInstance().Memory().GetPhysicalPointer(addr);
        head = reinterpret_cast<const u32*>(ptr);
    }
}

SERIALIZE_IMPL(PicaCore::CommandList)

} // namespace Pica
