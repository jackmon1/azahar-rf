// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <array>
#include <atomic>
#include <optional>
#include <utility>
#include <vector>
#include <boost/container/small_vector.hpp>
#include "common/common_types.h"
#include "common/trace_markers.h"
#include "core/hle/service/gsp/gsp_interrupt.h"
#include "video_core/pica/dirty_regs.h"
#include "video_core/pica/geometry_pipeline.h"
#include "video_core/pica/packed_attribute.h"
#include "video_core/pica/primitive_assembly.h"
#include "video_core/pica/regs_external.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/pica/regs_lcd.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/pica/shader_unit.h"

namespace Memory {
class MemorySystem;
}

namespace VideoCore {
struct DrawPixelCopy;
struct DrawTexelBounds;
struct DrawTextureRows;
class RasterizerInterface;
class WorkRules;
} // namespace VideoCore

namespace Pica {

class DebugContext;
class ShaderEngine;

class DelayGenerator {
private:
    // A GPU is a very complex system, the timings resulting from
    // a 3D draw depend on many factors, including triangle counts,
    // texture sizes and format, shader complexity, cache
    // and memory layout, etc. At this point in time, we don't
    // have enough information nor implemented hw emulation
    // capabilities to achieve a proper timing estimate.
    //
    // Instead, we will try to measure how complex a scene is based
    // on the amount of geometry that is drawn, the amount of GPU
    // commands and the shader complexity. We will ignore all
    // the other factors for now.

    // Using Mario Kart 7 as the reference, it is understood that on
    // average the console can handle around 20k triangles per frame.
    // This game uses standard GPU features, with no fancy stuff,
    // so we can consider it an average. To prevent hurting performance,
    // we will also assume the GPU is twice as powerful. Afterall we only
    // want timing accuracy to fix bugs at this point.
    // This average already takes into account shader complexity averages.
    static constexpr float nanoseconds_per_triangle = 800.f / 2;

    // Of the total amount of submitted triangles, many of them will be culled.
    // This heavily depends on the specific scene, so we will assume 35% of the
    // triangles being culled. Furthermore, the culled triangles will take way less
    // processing time as they will skip most of the pipeline processing, so we
    // can assume that a culled triangle will only take about 20% of the time.
    static constexpr float culled_triangle_threshold = 0.35f; // 35%
    static constexpr float culled_triangle_time_cost = 0.20f; // 20%

    // We will assume that each command will take around 6 cycles @ 268MHz
    // There are no real measurements to support this claim, but it sounds
    // reasonable. TODO: Measure on real HW.
    static constexpr float nanoseconds_per_command = 22.4f;

public:
    inline void AddCommands(size_t commands) {
        command_count += commands;
    }

    inline void AddVertices(size_t vertices, PipelineRegs::TriangleTopology topology) {
        size_t triangles{};
        if (topology == PipelineRegs::TriangleTopology::Fan ||
            topology == PipelineRegs::TriangleTopology::Strip) {
            triangles = (vertices >= 3) ? (vertices - 2) : 1;
        } else {
            // Geometry shaders produce more vertices per given vertex,
            // but they are not that relevant for timing emulation.
            triangles = vertices / 3;
        }

        triangle_count += triangles;
    }

    u64 CalculateAndResetDelay() {
        float result = command_count * nanoseconds_per_command;

        result += (1.f - culled_triangle_threshold) * triangle_count * nanoseconds_per_triangle;
        result += culled_triangle_threshold * triangle_count *
                  (nanoseconds_per_triangle * culled_triangle_time_cost);
        if (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::FasterConsoleGpu)
            [[unlikely]] {
            result /= 4.f;
        }

        triangle_count = 0;
        command_count = 0;

        return static_cast<u64>(result);
    }

private:
    size_t triangle_count{};
    size_t command_count{};

    friend class boost::serialization::access;
    template <class Archive>
    void serialize(Archive& ar, const u32 file_version) {
        ar & triangle_count;
        ar & command_count;
    }
};

class PicaCore {
public:
    explicit PicaCore(Memory::MemorySystem& memory, std::shared_ptr<DebugContext> debug_context_);
    ~PicaCore();

    void BindRasterizer(VideoCore::RasterizerInterface* rasterizer);

    /// A top screen that is shown at another shape than the console's 5:3 (16:9, say) is
    /// drawn for that shape, not stretched. The factor is the console's shape over the one
    /// shown, 15/16 for 16:9, and 1 where nothing is to change; the renderer gives it every
    /// frame. A draw then has its clip coordinates multiplied in the host's vertex stage:
    ///  - x or y of vertices with perspective, where the vertex shader's float uniforms hold
    ///    the game's perspective projection in the console's shape (which of the two says
    ///    which way the picture is turned): the scene shows as much more to the sides as the
    ///    screen is wider. The game goes on deciding what is in view by its own 5:3.
    ///  - y of vertices without, for draws onto the whole top screen: what is drawn flat (the
    ///    HUD, positions the game worked out for the screen) keeps its proportions about the
    ///    middle. Not a draw of up to two triangles from one side to the other: a fade, a
    ///    background, a film, which goes on filling the screen. Nor a draw that takes a picture
    ///    the GPU made: one that works on the screen's picture (a blur, a glow), whose places
    ///    are the picture's.
    /// Never a draw onto the bottom screen (a viewport of its size): it keeps its own shape.
    /// A file for a game, load/mods/<title id>/widescreen.txt, can say "widen = off",
    /// "hud = stretch" and "ratio = 3.3333": a further ratio the two scale terms of its
    /// projection are in (a game that draws its scene in two halves has them in 10:3). Games
    /// known to need that have it built in (LoadWidePatch).
    ///
    /// The bottom screen, where Settings::fill_bottom_screen has it fill a display of another
    /// shape than its 4:3 (the AYN Thor's 1240x1080 one, say), is drawn for that shape the same
    /// way, on its own axes (SetBottomShape): flat_x is what flat vertices' x is multiplied by,
    /// as the bottom screen's height lies along x in its turned buffer.
    struct WideScales {
        f32 x{1.f};
        f32 y{1.f};
        f32 flat{1.f};
        f32 flat_x{1.f};
        /// What is added to flat vertices' x and y after: a bottom screen's flat drawing kept
        /// at its top or bottom instead of about its middle
        f32 offset_x{0.f};
        f32 offset_y{0.f};
        bool operator==(const WideScales&) const = default;
    };
    void SetWideFactor(f32 factor) noexcept {
        wide_factor.store(factor, std::memory_order_relaxed);
    }
    /// What the bottom screen's picture is squeezed by, across and up and down, to be shown
    /// at the shape it is shown at without looking stretched: both 1 at its own 4:3, one of
    /// them below 1 otherwise (Layout::BottomScreenSquash); anchor: where up and down what is
    /// drawn flat is kept, 0 at the top, 0.5 about the middle, 1 at the bottom
    void SetBottomShape(f32 across, f32 upright, f32 anchor) noexcept {
        bottom_across.store(across, std::memory_order_relaxed);
        bottom_upright.store(upright, std::memory_order_relaxed);
        bottom_anchor.store(anchor, std::memory_order_relaxed);
    }
    /// The scales of the draw that is being carried out
    [[nodiscard]] const WideScales& GetWideScales() const noexcept {
        return wide_scales;
    }
    /// Whether draws are made for a top screen of another shape at all, as of the last one:
    /// what chooses the vertex shaders that can be scaled
    [[nodiscard]] bool DrawsWide() const noexcept {
        return draws_wide;
    }
    /// Reads the game's file, if it has one. With no draw under way.
    void LoadWidePatch(u64 program_id);

    void SetInterruptHandler(Service::GSP::InterruptHandler& signal_interrupt);

    void ProcessCmdList(PAddr list, u32 size, bool ignore_list);

    /// Where the command being worked on is: the address of its list and the position in it.
    /// The same from one frame to the next for a draw of a list that is sent or called again
    /// from where it was, which most are.
    /// Has the next ProcessCmdList read the list from these bytes, a copy made when the list
    /// was handed over, instead of from the emulated memory, which the game may have
    /// written since. The lists it jumps to are given with UseCalledLists.
    void UseCommandListCopy(const u8* copy) {
        list_copy = copy;
    }

    /// A list another list jumps to, as it was when the first was handed over
    struct CalledListCopy {
        PAddr addr;
        u32 size;
        /// Where its bytes begin among the bytes taken along
        u32 offset;
    };
    /// What the lists handed over so far leave in the registers that decide where a list ends
    /// and where it jumps to: followed at hand-over, when the registers themselves are still
    /// those of whatever the decoder is at
    struct ListScanState {
        enum : u32 { IrqRequest, IrqCompare, IrqAutostop, Size0, Size1, Addr0, Addr1, Count };
        std::array<u32, Count> regs{};
        /// The registers that say where the vertices and indices of a draw are: the first
        /// VERTEX_REGS of the pipeline's (where attribute data begins, the twelve loaders,
        /// the index array, how many vertices and from which one, the two that start a
        /// draw). Followed only where TakeCalledLists is asked to, and right only if followed
        /// without a break since they were last looked up.
        static constexpr u32 VERTEX_REGS = 0x30;
        std::array<u32, VERTEX_REGS> vertex{};
        /// Draws followed so far, for whoever follows to take
        u32 draws_followed{};
        /// The registers that say where draws write: the formats of depth and colour, where
        /// the two buffers are, their size. Always followed.
        enum : u32 { FbDepthFormat, FbColorFormat, FbDepthAddr, FbColorAddr, FbDims, FbCount };
        std::array<u32, FbCount> framebuffer{};
    };
    /// Those registers as they are now. Only where no list is being decoded.
    [[nodiscard]] ListScanState ListScanStateNow() const;
    /// How far behind a list's end the bytes that follow it are taken along with the list
    /// that is handed over: a command at the end of a list may say it has more parameters
    /// than the list has room for, and they are read from what follows, as on the console.
    /// (Of a list jumped to, what follows is taken only if a command of it reaches there:
    /// a game may jump a thousand times a frame.)
    static constexpr u32 LIST_SLACK = 260 * sizeof(u32);

    /// Follows the list of `size` bytes at `bytes` (with `readable` bytes there in all) the
    /// way ProcessCmdList will, from the registers in `state`, and for every jump to another
    /// list adds that list as it is in the emulated memory now to `lists`, its bytes to
    /// `taken`. The lists are in the order they are jumped to. False if there were more lists
    /// than are taken along: then what is in `lists` is only the first of them.
    /// With `follow_draws` the registers of ListScanState::vertex are followed as well, and
    /// every draw has the memory system told what vertex and index data it reads, for the
    /// copies of pages the game keeps writing (Memory::MemorySystem::WantCopyOf).
    /// With `targets` the colour and depth buffers the lists draw into are added to it (as
    /// the registers name them at the list's beginning and wherever they change): what the
    /// lists write, which the game may not touch before they are decoded once it has been
    /// told they are done.
    static bool TakeCalledLists(Memory::MemorySystem& memory, const u8* bytes, u32 size,
                                u32 readable, ListScanState& state, bool follow_draws,
                                std::vector<CalledListCopy>& lists, std::vector<u8>& taken,
                                std::vector<std::pair<PAddr, u32>>* targets = nullptr);

    /// Has the next ProcessCmdList read the lists it jumps to from these copies. Null: from
    /// the emulated memory.
    void UseCalledLists(const std::vector<CalledListCopy>* lists, const u8* bytes) {
        called_lists = lists;
        called_bytes = bytes;
        called_next = 0;
    }
    /// Lists jumped to since this was last asked: how many were read from a copy, how many of
    /// those the game had written to since the copy was made, and how many were read from the
    /// emulated memory because no copy had been made of them: after the last copy that came
    /// with the list (the walk at hand-over ended before the decoder did), or where the next
    /// copy was of another list (the two went different ways)
    struct CalledListFigures {
        u32 from_copy;
        u32 rewritten;
        u32 past_the_copies;
        u32 another_list;
    };
    CalledListFigures TakeCalledListFigures() {
        return {called_from_copy.exchange(0, std::memory_order_relaxed),
                called_rewritten.exchange(0, std::memory_order_relaxed),
                called_past_copies.exchange(0, std::memory_order_relaxed),
                called_another.exchange(0, std::memory_order_relaxed)};
    }

    [[nodiscard]] u64 CommandSite() const {
        return (static_cast<u64>(cmd_list.addr) << 32) | cmd_list.current_index;
    }

    /// The share of the viewport that the box around the vertices of the draw about to be
    /// carried out takes up, for a draw of two triangles at the most, whose vertices are
    /// shaded here to find out. One, all of it, where that cannot be told.
    float SmallDrawViewportShare(bool is_indexed);

    /// The box around the triangles of a draw, in the coordinates of the viewport, which goes
    /// from -1 to 1 both ways, and cut to it
    struct DrawBox {
        float left;
        float right;
        float bottom;
        float top;
    };

    /// The box around the vertices of the draw about to be carried out, for a draw of two
    /// triangles at the most, whose vertices are shaded here to find out. False where that
    /// cannot be told; a box without area for a draw that is outside of the viewport.
    bool SmallDrawBox(bool is_indexed, DrawBox& box, u32 max_vertices = 6);

private:
    void InitializeRegs();

    void HandleSpecialRegBatch(u32 id, const u32* values, u32 count);

    void HandleSpecialReg(u32 id, u32 value, bool& stop_requested);

    void WriteInternalRegBatch(u32 id, const u32* values, u32 count, u32 mask,
                               bool& stop_requested);

    void WriteInternalRegSequential(u32 id, const u32* __restrict values, u32 count, u32 mask,
                                    bool& stop_requested);

    void WriteInternalReg(u32 id, u32 value, u32 mask, bool& stop_requested);

    void SubmitImmediate(u32 data);

    void DrawImmediate();

    void DrawArrays(bool is_indexed);

    /// Draws shaded on the CPU that follow each other (sprites, a quad each) are drawn by the
    /// host together: their triangles stay with the rasterizer until something the drawing
    /// itself goes by is about to change. That is any register below the vertex pipeline's
    /// (targets, textures, blending, lighting; the pipeline's, the vertex shader's and the
    /// geometry shader's only decide what the triangles are), a draw that is not added to
    /// them, or the end of the list.
    void FlushSoftwareBatch();

    /// The scales for the draw about to be carried out, see WideScales
    WideScales DecideWideScales(bool is_indexed);
    /// The same for a draw onto the bottom screen shown at another shape; turned: the buffer
    /// lies on its side as the console's do (its height along x)
    WideScales DecideBottomScales(bool is_indexed, bool turned, f32 across, f32 upright);
    /// Whether the draw about to be carried out samples a picture the GPU made (one newer in
    /// the rasterizer's cache than in memory)
    bool TakesGpuPicture();
    std::atomic<f32> wide_factor{1.f};
    std::atomic<f32> bottom_across{1.f};
    std::atomic<f32> bottom_upright{1.f};
    std::atomic<f32> bottom_anchor{0.5f};
    /// The clip axis of the bottom screen's projection that is its picture's horizontal, as
    /// wide_axis is the top screen's, and the count of changes of the uniforms that is of
    s8 bottom_axis{-1};
    u32 bottom_epoch_seen{};
    bool draws_wide{};
    WideScales wide_scales;
    /// The clip axis the projection among the float uniforms is to be squeezed along (0 or 1),
    /// -1 with none there, and the count of changes of the uniforms that is of
    s8 wide_axis{-1};
    u32 wide_epoch_seen{};
    bool wide_enabled{true};
    bool wide_keeps_flat_shape{true};
    /// Whether a flat draw that takes a picture the GPU made is left whole on the top screen.
    /// Not for games that copy their own pictures (their fonts) into video memory with the GPU:
    /// those took letters for such pictures and left them whole among squeezed ones, which
    /// then overlapped (Mario Kart 7). See LoadWidePatch.
    bool wide_gpu_pictures_whole{true};
    /// Whether what is drawn onto the whole top screen without a depth test is taken for its HUD
    /// and menus, with perspective or without: squeezed about the middle all alike, unless it
    /// fills the screen from side to side. For a game that draws them with a perspective of its
    /// own, which the projection found among the uniforms squeezed for some of its draws and
    /// not for others (Mario Kart 7: letters of a line of text pulled apart, its title picture
    /// leaving the screen's sides). The scene, drawn with a depth test, is as for any game.
    bool wide_hud_by_depth{false};
    /// The ratios a projection's scale terms may be in; zero for an entry not in use
    std::array<f32, 4> wide_ratios{5.f / 3.f, 0.f, 0.f, 0.f};
    /// For the log of profiling builds: draws decided on, those given a scale for vertices
    /// with perspective, those given one for vertices without, small ones left to fill the
    /// screen from side to side, besides those the draws onto the bottom screen, and the flat
    /// ones left as they are because they take a picture the GPU made
    std::array<u32, 6> wide_counts{};

    static constexpr u32 FIRST_VERTEX_REG = 0x200;
    static constexpr u32 MAX_BATCHED_DRAWS = 128;
    bool sw_batch_open{};
    u32 sw_batch_draws{};

    /// What rules that leave work out want to know of the draw about to be made, see
    /// VideoCore::DrawFacts
    class Facts;
    friend class Facts;

    /// Command lists sent again unchanged, see ProcessCmdList and ListRepeat in pica_core.cpp
    struct ListRepeat;
    std::unique_ptr<ListRepeat> list_repeat;
    /// Carries out the commands of cmd_list (what ProcessCmdList does with a list)
    void RunCommands();
    /// Runs the list without drawing and compares each draw with the record of the list; puts
    /// back what it changed and returns false where one is different
    bool RunListChecking(const u8* head, u32 size);
    /// The draw about to be made, in a list that is recorded or checked. True: DrawArrays is to
    /// make nothing of it (the list is being checked).
    bool RepeatOnDraw(bool is_indexed, Facts& facts);
    /// What `area` of a list's target held before its first draw, for colour and for depth, as
    /// a key; see PriorRules. nullopt where nothing is known of the colour; `with_depth` says
    /// whether it is known of depth and stencil.
    std::optional<u64> PriorContentKey(Facts& facts, const Common::Rectangle<s32>& area,
                                       bool& with_depth);
    struct PriorRules;
    /// The area of the target the draw about to be made can reach: the viewport, within the
    /// scissor where that includes
    Common::Rectangle<s32> RepeatDrawArea() const;
    /// A run of the list under `slot` left in its target what its keys tell: noted for the
    /// lists after it (PriorRules::ListResult)
    void NoteListResult(u32 slot);
    /// Keeps what the draws of the run under way left in its area as the image of the first
    /// `draws` draws of the list recorded under `slot` (room permitting). Same where it was
    /// kept, else why not (ListRepeatEnd).
    u32 KeepRunImage(u32 slot, u32 draws);
    /// Where the first draw of the list at `head` goes, from the registers as they are and
    /// what the list writes before it: its colour and depth buffers, the target's size and the
    /// viewport, as a key. 0 where the list jumps before it draws, none where it draws nothing.
    std::optional<u64> ListRole(const u8* head, u32 size) const;
    /// Checking aid: what the target holds against the image kept under `slot` (VerifyListRepeat)
    void VerifyKeptImage(PAddr list, u32 slot);
    /// A key over everything the pixels of the draw about to be made go by: the registers, the
    /// programs and what they read of their uniforms, the tables, the vertex and index data,
    /// the textures. False where it cannot be made.
    bool RepeatDrawKey(bool is_indexed, u64& key);
    /// The float uniforms a program can read from `main` as its bool uniforms are, a bit for
    /// each; every one of them where it reads from a table by an index
    std::array<u64, 2> ProgramUniformsRead(ShaderSetup& setup, u32 main);
    /// What the vertex shader gives a small draw's vertices, worked out here, as a hash
    std::optional<u64> SmallDrawOutputs(bool is_indexed);
    /// The temporaries the geometry program can read before it writes them, a bit for each
    u32 GsTemporariesReadFirst();
    /// For a draw of a few vertices without a geometry shader: the stretch of texture
    /// coordinates of set `which` its vertices span. False where not known.
    bool SmallDrawTextureSpan(bool is_indexed, u32 which, Common::Vec2<f32>& low,
                              Common::Vec2<f32>& high);
    /// Bumped by every write of the lighting tables, for the hash kept of them
    u32 lighting_lut_writes{};
    /// A triangle given vertex by vertex is drawn: the rules are told, none can leave it out
    void TellRulesOfImmediateDraw();

    /// What makes a draw the same draw as another: a hash over the registers it goes by
    /// and its vertex shader; for a clear done by drawing only over what the fragments go by
    /// `light_vectors`: with where the lights are and where they point
    u64 TwinState(bool clears, bool light_vectors = true);
    /// A hash over what a shader can run from its entry point: the instructions that can be
    /// reached, where they are, and their operand patterns. Not over the whole of the program
    /// memory, as the hash of a program is: what a game uploads is written over what was
    /// there, and behind a short program lie the remains of longer ones. Resident Evil:
    /// Revelations draws its scene twice with the same programs, and before the second time
    /// the remains behind them have changed. Worked out once for each program and entry.
    u64 RunnableHash(ShaderSetup& setup, u32 main);
    std::array<std::pair<u64, u64>, 256> runnable_hashes{};
    /// Calls back with each stretch of registers [from, to) that a draw goes by as the
    /// registers are now
    template <typename Func>
    void ForTwinRegisters(bool clears, Func&& func, bool light_vectors = true) const;
    /// The float uniforms the vertex shader's program can read from its entry point, a bit
    /// for each (96 of them). Worked out once for each program.
    using UniformSet = std::array<u64, 2>;
    const UniformSet& FloatUniformsRead();
    std::vector<std::pair<u64, UniformSet>> uniforms_read;
    /// The int uniforms the vertex shader's program counts a loop by as its bool uniforms have
    /// it run, a bit for each of the four: the others change nothing of what it puts out, and
    /// hold what an earlier draw left there (The Legend of Zelda: A Link Between Worlds leaves
    /// one at 2 after its bottom screen and at 1 after its scene, and runs no loop by it at
    /// the start of either eye's image). Kept beside `uniforms_read`, place for place.
    u32 IntUniformsRead();
    std::vector<u8> int_uniforms_read;
    u8 last_int_uniforms_read{0xF};
    /// The float uniforms that can make a difference to what the vertex shader puts out as
    /// it is set up now: those a value it puts out depends on, or a branch it takes. Narrower
    /// than what it reads: a program made to serve many kinds of draw reads uniforms whose
    /// values it then does nothing with, and the game does not set those for a draw that has
    /// no use for them. Found by following one run of the program. Null where that tells
    /// nothing, which is where the program's way depends on the vertex.
    struct UniformsThatMatter;
    const UniformsThatMatter* FloatUniformsThatMatter();
    /// What two draws with the same registers are compared by: the above, or all it reads.
    /// And of those the ones that have to hold the same bytes, not only the same numbers
    /// (see VideoCore::DrawFacts::UniformsZeroSign): all of them where nothing was found.
    const UniformSet& FloatUniformsCompared();
    const UniformSet& FloatUniformsZeroSign();
    struct UniformsThatMatter {
        u64 key;
        /// The uniforms its branches and the tables it indexes depend on, and a hash of what
        /// they held: with other values there the program may go another way
        UniformSet control;
        u64 control_values;
        bool known;
        UniformSet matter;
        /// Those that reach a reciprocal
        UniformSet zero_sign;
    };
    std::vector<UniformsThatMatter> uniforms_that_matter;

    void LoadVertices(bool is_indexed);

    /// Sets up and returns the engine to shade a few vertices of the vertex shader in use
    /// with, without holding the emulation up: the configured one if it has the shader
    /// ready, the interpreter until then
    ShaderEngine& EngineForFewVertices();

    /// Whether the triangles of the draw about to be carried out cover all of the viewport.
    /// Only looks at draws of MAX_COVER_VERTICES vertices at the most, which are shaded here
    /// to find out.
    bool CoversViewport(bool is_indexed, bool* exactly = nullptr);
    /// The same for a draw that is not two triangles: a clear done with a mesh
    bool MeshCoversViewport(bool is_indexed, bool* exactly);
    /// Whether a mesh of up to MAX_COVER_VERTICES_LARGE vertices covers the middle of every
    /// pixel of the console in its viewport (not whether it reaches the viewport's edges).
    /// state: StateHash of the draw, by which one that does not cover is left alone for a
    /// while.
    bool LargeMeshCoversPixels(bool is_indexed, u64 state);
    /// Shades the vertices of the draw about to be made and hands over what is drawn of
    /// each of its triangles: the part within the depth range, as a polygon in pixels of
    /// the console from the corner of the viewport (whose size is put in width and height),
    /// if it faces the way that is kept. The sink returns false to stop. False if the
    /// vertices are not to be had, or are more than most_vertices.
    template <typename Sink>
    bool ForDrawnTriangles(bool is_indexed, u32 most_vertices, f32& width, f32& height,
                           Sink&& sink);
    /// A bit for each pixel of the viewport, for LargeMeshCoversPixels
    std::vector<u64> cover_bits;
    /// Meshes that did not cover their viewport lately, and for how many more askings each
    /// is left alone
    struct CoverMiss {
        u64 state{};
        u32 misses{};
        u32 rest{};
    };
    std::array<CoverMiss, 8> cover_misses{};
    u32 cover_miss_next{};

    /// How the texture coordinates of the draw about to be carried out go with the rows of
    /// its target, for each set of coordinates where that is a straight line. Only looks at
    /// draws of two triangles at the most, whose vertices are shaded here to find out.
    /// False if it is none.
    bool TextureRowsOfDraw(bool is_indexed, VideoCore::DrawTextureRows& rows);
    /// See VideoCore::DrawFacts::CopiesPixels
    bool PixelCopyOfDraw(bool is_indexed, VideoCore::DrawPixelCopy& copy);

    /// The colour every vertex of the draw about to be carried out puts out, as the fragment
    /// shader takes it (rounded to bytes), where that is the same for all of them and close
    /// to a byte. Only looks at draws of two triangles at the most, whose vertices are shaded
    /// here to find out.
    std::optional<std::array<u8, 4>> VertexColourOfDraw(bool is_indexed);
    /// The depth every vertex of the draw about to be carried out ends up with through the
    /// depth map (z/w times the scale plus the offset, no w-buffer), where that is the same for
    /// all of them and exactly 0 or 1. Only looks at draws of two triangles at the most, whose
    /// vertices are shaded here to find out.
    std::optional<float> VertexDepthOfDraw(bool is_indexed);
    /// See VideoCore::RasterizerInterface::NoteDrawStepsByTexels: the units of the draw about to
    /// be carried out that take one texture between them at places about a texel apart. Only
    /// looks at draws of two triangles at the most that have two units on one texture; their
    /// vertices are shaded here to find out.
    u32 TexelStepUnitsOfDraw(bool is_indexed);
    /// See VideoCore::RasterizerInterface::NoteDrawReadsOwnPixel: the units of the draw about to
    /// be carried out that take its colour buffer at the pixel each fragment is written to.
    /// Only looks at draws of two triangles at the most, whose vertices are shaded here to find
    /// out, and only where a unit has that buffer for its texture.
    u32 OwnPixelUnitsOfDraw(bool is_indexed);
    /// See VideoCore::RasterizerInterface::NoteDrawTexelBounds: where the texels lie that the
    /// draw about to be carried out can take from its units. Only looks at draws of two
    /// triangles at the most, whose vertices are shaded here to find out, and only where a unit
    /// has memory for its texture that the renderer says it holds in parts
    /// (MemoryWithPartsLeftBehind). False if it is known for no unit.
    bool TexelBoundsOfDraw(bool is_indexed, VideoCore::DrawTexelBounds& bounds);
    /// See VideoCore::DrawFacts::OutputHash
    bool SmallDrawOutputHash(bool is_indexed, u64& hash);

#ifdef CITRA_ENABLE_TRACE_MARKERS
    /// With the property debug.azahar.left_out set: a log line for the draw the rasterizer has
    /// just left out because its pipeline is still being built (RasterizerInterface::
    /// TakeLeftOutDraw): what it would have covered of its viewport, shaded here to find out,
    /// and what its fragment shader has to do. What is missing from the picture while shaders
    /// are built in the background, and what a stand-in for them would have to draw.
    void LogLeftOutDraw(bool is_indexed);
    /// Frame dumps: where the vertices of a draw of two triangles at the most end up in the
    /// target, and which texture coordinates they have
    void DumpSmallDraw(bool is_indexed);
    /// Frame dumps, for a draw of more vertices than that: where the mesh as a whole ends up
    /// when it is shaded here, its first vertices as loaded and as shaded, and the uniforms.
    /// Tells a mesh the host GPU draws wrongly from one whose data or constants are wrong.
    void DumpMeshDraw(bool is_indexed);
    /// Frame dumps: the geometry shader program of a draw that has one, with its
    /// configuration, once for each
    void DumpGeometryProgram();
#endif

public:
    /// The most vertices of a draw that is looked at for whether it covers its viewport
    static constexpr u32 MAX_COVER_VERTICES = 36;
    /// The same for a mesh that would reset the depth buffer, which is looked at pixel by
    /// pixel
    static constexpr u32 MAX_COVER_VERTICES_LARGE = 1024;

    union Regs {
        static constexpr std::size_t NUM_REGS = 0x732;

        struct {
            u32 hardware_id;
            INSERT_PADDING_WORDS(0x3);
            MemoryFillConfig memory_fill_config[2];
            u32 vram_bank_control;
            u32 gpu_busy;
            INSERT_PADDING_WORDS(0x22);
            u32 backlight_control;
            INSERT_PADDING_WORDS(0xCF);
            FramebufferConfig framebuffer_config[2];
            INSERT_PADDING_WORDS(0x180);
            DisplayTransferConfig display_transfer_config;
            INSERT_PADDING_WORDS(0xF5);
            RegsInternal internal;
        };
        std::array<u32, NUM_REGS> reg_array;
    };
    static_assert(sizeof(Regs) == Regs::NUM_REGS * sizeof(u32));

    struct CommandList {
        PAddr addr;
        const u32* head;
        u32 current_index;
        u32 length;

        void Reset(PAddr addr, const u8* head, u32 size) {
            this->addr = addr;
            this->head = reinterpret_cast<const u32*>(head);
            this->length = size / sizeof(u32);
            current_index = 0;
        }

    private:
        friend class boost::serialization::access;
        template <class Archive>
        void serialize(Archive& ar, const u32 file_version);
    };

    struct ImmediateModeState {
        AttributeBuffer input_vertex{};
        u32 current_attribute{};
        bool reset_geometry_pipeline{true};
        PackedAttribute queue;

        void Reset() {
            current_attribute = 0;
            reset_geometry_pipeline = true;
            queue.Reset();
        }

    private:
        friend class boost::serialization::access;
        template <class Archive>
        void serialize(Archive& ar, const u32 file_version) {
            ar & input_vertex;
            ar & current_attribute;
            ar & reset_geometry_pipeline;
            ar & queue;
        }
    };

    struct ProcTex {
        static constexpr u8 TableAllDirty = 0xFF;

        union ValueEntry {
            u32 raw;

            // LUT value, encoded as 12-bit fixed point, with 12 fraction bits
            BitField<0, 12, u32> value; // 0.0.12 fixed point

            // Difference between two entry values. Used for efficient interpolation.
            // 0.0.12 fixed point with two's complement. The range is [-0.5, 0.5).
            // Note: the type of this is different from the one of lighting LUT
            BitField<12, 12, s32> difference;

            f32 ToFloat() const {
                return static_cast<f32>(value) / 4095.f;
            }

            f32 DiffToFloat() const {
                return static_cast<f32>(difference) / 4095.f;
            }
        };

        union ColorEntry {
            u32 raw;
            BitField<0, 8, u32> r;
            BitField<8, 8, u32> g;
            BitField<16, 8, u32> b;
            BitField<24, 8, u32> a;

            Common::Vec4<u8> ToVector() const {
                return {static_cast<u8>(r), static_cast<u8>(g), static_cast<u8>(b),
                        static_cast<u8>(a)};
            }
        };

        union ColorDifferenceEntry {
            u32 raw;
            BitField<0, 8, s32> r; // half of the difference between two ColorEntry
            BitField<8, 8, s32> g;
            BitField<16, 8, s32> b;
            BitField<24, 8, s32> a;

            Common::Vec4<s32> ToVector() const {
                return Common::Vec4<s32>{r, g, b, a} * 2;
            }
        };

        std::array<ValueEntry, 128> noise_table;
        std::array<ValueEntry, 128> color_map_table;
        std::array<ValueEntry, 128> alpha_map_table;
        std::array<ColorEntry, 256> color_table;
        std::array<ColorDifferenceEntry, 256> color_diff_table;
        union {
            u8 table_dirty = TableAllDirty;
            BitField<0, 1, u8> noise_lut_dirty;
            BitField<2, 1, u8> color_map_dirty;
            BitField<3, 1, u8> alpha_map_dirty;
            BitField<4, 1, u8> color_lut_dirty;
            BitField<5, 1, u8> color_diff_lut_dirty;
        };

    private:
        friend class boost::serialization::access;
        template <class Archive>
        void serialize(Archive& ar, const u32 file_version) {
            ar& boost::serialization::make_binary_object(this, sizeof(ProcTex));
            if (Archive::is_loading::value) {
                table_dirty = TableAllDirty;
            }
        }
    };

    struct Lighting {
        static constexpr u32 LutAllDirty = 0xFFFFFF;

        union LutEntry {
            // Used for raw access
            u32 raw;

            // LUT value, encoded as 12-bit fixed point, with 12 fraction bits
            BitField<0, 12, u32> value; // 0.0.12 fixed point

            // Used for efficient interpolation.
            BitField<12, 11, u32> difference; // 0.0.11 fixed point
            BitField<23, 1, u32> neg_difference;

            f32 ToFloat() const {
                return static_cast<f32>(value) / 4095.f;
            }

            f32 DiffToFloat() const {
                const f32 diff = static_cast<f32>(difference) / 2047.f;
                return neg_difference ? -diff : diff;
            }

            template <class Archive>
            void serialize(Archive& ar, const u32 file_version) {
                ar & raw;
            }
        };

        std::array<std::array<LutEntry, 256>, 24> luts;
        u32 lut_dirty = LutAllDirty;

    private:
        friend class boost::serialization::access;
        template <class Archive>
        void serialize(Archive& ar, const u32 file_version) {
            ar& boost::serialization::make_binary_object(this, sizeof(Lighting));
            if (Archive::is_loading::value) {
                lut_dirty = LutAllDirty;
            }
        }
    };

    struct Fog {
        union LutEntry {
            // Used for raw access
            u32 raw;

            BitField<0, 13, s32> difference; // 1.1.11 fixed point
            BitField<13, 11, u32> value;     // 0.0.11 fixed point

            f32 ToFloat() const {
                return static_cast<f32>(value) / 2047.0f;
            }

            f32 DiffToFloat() const {
                return static_cast<f32>(difference) / 2047.0f;
            }
        };

        std::array<LutEntry, 128> lut;
        bool lut_dirty = true;

    private:
        friend class boost::serialization::access;
        template <class Archive>
        void serialize(Archive& ar, const u32 file_version) {
            ar& boost::serialization::make_binary_object(this, sizeof(Fog));
            if (Archive::is_loading::value) {
                lut_dirty = true;
            }
        }
    };

    RegsLcd regs_lcd{};
    Regs regs{};
    DirtyRegs dirty_regs{};
    GeometryShaderUnit gs_unit;
    ShaderSetup vs_setup;
    ShaderSetup gs_setup;
    ProcTex proctex{};
    Lighting lighting{};
    Fog fog{};
    AttributeBuffer input_default_attributes{};
    ImmediateModeState immediate{};

    DelayGenerator delay_generator{};

private:
    friend class boost::serialization::access;
    template <class Archive>
    void serialize(Archive& ar, const u32 file_version) {
        ar & regs_lcd;
        ar & regs.reg_array;
        ar & gs_unit;
        ar & vs_setup;
        ar & gs_setup;
        ar & proctex;
        ar & lighting;
        ar & fog;
        ar & input_default_attributes;
        ar & immediate;
        ar & delay_generator;
        ar & geometry_pipeline;
        ar & primitive_assembler;
        ar & cmd_list;
        if (Archive::is_loading::value) {
            dirty_regs.SetAllDirty();
        }
    }

public:
    struct RenderPropertiesGuess {
        u32 vp_height;
        PAddr paddr;
        bool vp_heigh_found = false;
        bool paddr_found = false;
        // Whether the scanned list issues any geometry.
        bool has_draw = false;
    };

    RenderPropertiesGuess GuessCmdRenderProperties(PAddr list, u32 size);

    /// Sets who is asked about each draw before it is carried out: the rules that find work
    /// that need not be done, see VideoCore::WorkRules
    void SetWorkRules(VideoCore::WorkRules* rules) {
        work_rules = rules;
    }

    /// Command lists sent again unchanged, whose draws were not made again (see
    /// ProcessCmdList), since this was last asked: lists, draws left out, lists checked that
    /// turned out different, results that could not be put back, results kept
    /// How a recorded run of a list ended: kept or the run before was the same, different from
    /// the run before, or the first reason it could not be put back
    enum ListRepeatEnd : u32 {
        Same,
        Differed,
        FirstRun,
        ShadowOrFlipped,
        AssemblerBusy,
        ScissorExcluding,
        FirstNotOverwriting,
        FirstNotCovering,
        OtherTarget,
        OutsideArea,
        DepthNotKept,
        TooManyVertices,
        IndexData,
        VertexData,
        ShadowTexture,
        OwnDepthRead,
        OwnColourRead,
        OwnColourOutside,
        TooManyTextureBytes,
        TextureData,
        Immediate,
        Jumped, // (no longer an end: a list is followed into those it jumps to)
        NoDraws,
        AssemblerAtEnd,
        CaptureFailed,
        NotFollowed,
        BackedOff,
        GsUniformInput,
        GsBusyAtEnd,
        /// Its image was not kept: too few draws to be worth it, too many lists kept that came
        /// lately, or no memory left of what is set aside
        FewDraws,
        NoRoom,
        OverBudget,
        /// Its image was not kept: the renderer left a draw of the run out (KeepRunImage)
        DrawLeftOut,
        ListRepeatEndCount,
    };
    /// The rules that tell what a list's area held before its first draw (PriorRules): the
    /// first draw makes it over, or a memory fill did and nothing wrote there since, or a list
    /// whose draws are known by their keys did and nothing wrote there since
    enum PriorRule : u32 { PriorFirstDraw, PriorFill, PriorListResult, PriorRuleCount };
    struct ListRepeatFigures {
        u32 repeated;
        u32 draws_left_out;
        u32 different;
        u32 not_put_back;
        u32 kept;
        std::array<u32, ListRepeatEndCount> ends;
        u32 verified;
        u32 verified_different;
        /// The same for lists whose first draw has the bottom screen's viewport (240x320)
        std::array<u32, ListRepeatEndCount> bottom_ends{};
        u32 bottom_repeated{};
        u32 bottom_draws_left_out{};
        /// Recorded runs whose colour, and whose depth, each rule told the prior content of
        std::array<u32, PriorRuleCount> prior_colour{};
        std::array<u32, PriorRuleCount> prior_depth{};
        /// Lists found by where they draw, not by their address (ListRole)
        u32 found_by_role{};
        /// Images kept of colour alone, the draws writing no depth or stencil
        u32 kept_colour_only{};
    };
    ListRepeatFigures TakeListRepeatFigures();
    /// Forgets what is known of the lists (a save state was loaded, the renderer changed)
    void ForgetListRepeats();
    /// A memory fill was carried out (not left out): what it made over is known to hold its
    /// value until the emulated GPU writes there again (PriorRules)
    void NoteMemoryFill(PAddr start, PAddr end, u32 value, u32 mode);
    /// A display transfer or texture copy came: lists drawn after it are counted anew in the
    /// order of each place they draw to (ListRole)
    void NoteTransfer();

private:
    Memory::MemorySystem& memory;
    VideoCore::RasterizerInterface* rasterizer;
    std::shared_ptr<DebugContext> debug_context;
    Service::GSP::InterruptHandler signal_interrupt;
    GeometryPipeline geometry_pipeline;
    PrimitiveAssembler primitive_assembler;
    CommandList cmd_list;
    const u8* list_copy{};
    /// The copies of the lists the list being decoded jumps to, and the next of them due
    const std::vector<CalledListCopy>* called_lists{};
    const u8* called_bytes{};
    std::size_t called_next{};
    std::atomic<u32> called_from_copy{};
    std::atomic<u32> called_rewritten{};
    std::atomic<u32> called_past_copies{};
    std::atomic<u32> called_another{};
    /// The copy of the list at `addr` of `size` bytes that came with the list being decoded,
    /// null if there is none
    const u8* TakenCalledList(PAddr addr, u32 size);
    VideoCore::WorkRules* work_rules{};
    std::unique_ptr<ShaderEngine> shader_engine;
    /// Shades a few vertices while `shader_engine` does not have their shader ready
    std::unique_ptr<ShaderEngine> few_vertices_engine;
};

#define GPU_REG_INDEX(field_name) (offsetof(Pica::PicaCore::Regs, field_name) / sizeof(u32))

} // namespace Pica
