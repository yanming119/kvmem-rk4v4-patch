#include "kvmem.hpp"
// rk4v4 native layout tag (Lloyd-Max 4-bit + Hadamard d256)
constexpr const char* kLayoutTagQwen4Rk4v4 = "polystrata-qwen4-native-rk4v4-v1";

#include "kvmem_capture.hpp"
#include "engine.hpp"
#include "inkling2_kernels.hpp"
#include "runtime.hpp"
#include "kvmem/token_options.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace strata::poly {
namespace {
std::atomic<uint64_t> next_session{1};
std::atomic<uint64_t> archive_dma{0},view_download_dma{0},view_upload_dma{0},state_images{0};
void require(bool ok, const char* message) {
    if (!ok) throw kvmem::MemoryError(kvmem::MemoryErrorCode::InvalidPlan, message);
}
std::shared_ptr<kvmem::HostKvStorage> storage(const KvmemOptions& opt) {
    std::shared_ptr<kvmem::SpillFile> file;
    if (opt.disk_mib) file = std::make_shared<kvmem::SpillFile>(std::filesystem::u8path(opt.disk_path),opt.disk_mib << 20);
    return std::make_shared<kvmem::HostKvStorage>(opt.host_mib << 20,std::move(file));
}
}

void KvmemOptions::normalize(int & batch) {
    require(block_tokens == 32 || block_tokens == 64, "KVMem block tokens must be 32 or 64");
    if (!budget) return;
    require(batch > 0, "Prefill must be positive");
    sink_source = sink > 0 ? kvmem::KvMemKeepSource::Tokens : kvmem::KvMemKeepSource::Auto;
    recent_source = recent > 0 ? kvmem::KvMemKeepSource::Tokens : kvmem::KvMemKeepSource::Auto;
    kvmem::normalize_memory_tokens(budget, reserve, sink, recent, block_tokens, false, true);
    batch = int(kvmem::normalize_prefill(uint32_t(batch), reserve, 1));
}

void KvmemOptions::validate(int context, int batch, int window, bool draft) const {
    require(cache_min_tokens <= INT32_MAX, "KVMem cache minimum exceeds 2147483647");
    require(block_tokens == 32 || block_tokens == 64, "KVMem block tokens must be 32 or 64");
    require(sessions >= 1 && sessions <= 16 && (sessions == 1 || (history_reuse && budget)),
            "KVMem sessions must be 1..16; multiple histories require history reuse and a nonzero budget");
    if (!budget) {
        require(!cache_min_tokens, "KVMem cache minimum requires a nonzero KVMem budget");
        require(!history_reuse, "KVMem history reuse requires a nonzero KVMem budget");
        require(!mtp, "KVMem MTP requires a nonzero KVMem budget");
        require(!disk_mib && disk_path.empty(), "KVMem SSD requires a nonzero KVMem budget");
        return;
    }
    require(budget >= 2u * block_tokens && budget % block_tokens == 0 && reserve >= block_tokens && reserve % block_tokens == 0,
            "KVMem B/R must align to block tokens, B >= two blocks and R >= one block");
    require(uint64_t(budget) + reserve <= uint64_t(context), "KVMem B+R exceeds the logical context");
    require(batch > 0 && uint64_t(batch) <= reserve, "KVMem prompt batch must not exceed R");
    require(sink >= block_tokens && sink % block_tokens == 0 && recent >= block_tokens && recent % block_tokens == 0 && uint64_t(sink) + recent <= budget,
            "KVMem sink/recent must align to block tokens, be at least one block each, and fit B");
    require(host_mib > 0 && host_mib <= (uint64_t(1) << 24), "invalid KVMem Host MiB budget");
    require(disk_mib <= (uint64_t(1) << 24) && (disk_mib > 0) == !disk_path.empty(),
            "KVMem SSD requires both a directory and positive Disk MiB budget");
    require(std::isfinite(lrfu_lambda) && lrfu_lambda >= 0 && lrfu_lambda <= 1 &&
            std::isfinite(lrfu_top_fraction) && lrfu_top_fraction > 0 && lrfu_top_fraction <= 1,
            "invalid KVMem LRFU coefficients");
    require(mtp ? (window >= 2 && window <= 8 && draft) : (window == 1 && !draft),
            "KVMem requires --window 1 --no-draft, or --kvmem-mtp with --window 2..8 (2..4 for MTP, up to 8 for Qwen4 DMTP)");
    require(query_max_tokens>0 && query_max_tokens<=8192 && replay_max_tokens>0 && replay_max_tokens<=65536,
            "invalid bounded Query/replay limits");
    kvmem::validate_query_scoring(scorer,int(aggregation),graph_alpha);
    require(query_begin >= -1 && query_end >= -1 && ((query_begin < 0) == (query_end < 0)),
            "KVMem query begin/end must be specified together");
    require(query_begin < 0 || query_end > query_begin, "KVMem query must be nonempty");
}

KvmemMemory::KvmemMemory(Engine& engine, std::vector<KvmemPlane> planes,
                         uint32_t heads, uint32_t kv_heads, uint32_t dim, float scale)
    : block_tokens(engine.opt_.memory.block_tokens), attention_scale(scale), engine_(engine), options_(engine.opt_.memory), planes_(std::move(planes)),
      heads_(heads), kv_heads_(kv_heads), dim_(dim), key_width_(kv_heads * dim), query_width_(heads * dim),
      storage_(engine.shared_storage_ ? engine.shared_storage_ : (engine.shared_storage_=storage(options_))) {
    require(!planes_.empty(), "KVMem requires at least one full-attention layer");
    // What open() refuses with KVMem, checked again where the caches are built: a change that sets one of these
    // after the option pass must fail here rather than run a cache KVMem cannot read or map.
    require(!engine.opt_.basinkv, "KVMem cannot run with BasinKV: its layers hold no KV planes");
    require(engine.opt_.kv_resident <= 0, "KVMem cannot run with --kv-resident: it maps its whole budget");
    require(engine.opt_.kv_format != KvFmt::kQ4_0, "KVMem has no Q4_0 payload layout");
    require(engine.opt_.kv_format != KvFmt::kNvfp4, "KVMem has no NVFP4 payload layout");
    require(engine.opt_.layer_split.empty() && !engine.split_, "KVMem requires a single GPU");
    const auto& arch = engine.gg_->get("general.architecture")->s;
    const bool gemma = arch == "gemma4", inkling = arch == "inkling2_loop" || arch == "inkling2", qwen4 = arch == "qwen4exp";
    const bool fp8 = inkling && engine.opt_.kv_format == KvFmt::kFp8;
    const bool inkling_q8 = inkling && engine.opt_.kv_format == KvFmt::kQ8_0;
    descriptor_.identity = {"polystrata", "974552f+kvmem-v2",
        std::filesystem::absolute(engine.opt_.model).string(),
        inkling ? (fp8 ? "inkling2-loop-fp8-v1" : inkling_q8 ? "inkling2-loop-q8_0-v1" : "inkling2-loop-f16-v1") :
        gemma ? "gemma4-swa-v1" : qwen4 ? "qwen4-gdn-ple-f32-v1" : "qwen35-gdn-f32-v1"};
    auto& layout = descriptor_.layout;
    const bool q8 = !inkling && (engine.opt_.kv_format == KvFmt::kQ8_0 || engine.opt_.kv_format == KvFmt::kInt8 || engine.opt_.kv_format == KvFmt::kInt8K);
    const bool mixed = !inkling && engine.opt_.kv_format == KvFmt::kInt8K;
    const bool rk4 = !inkling && engine.opt_.kv_format == KvFmt::kRk4v4;
    const bool has_idx = std::any_of(planes_.begin(), planes_.end(), [](const KvmemPlane& p) { return p.idx_pool != nullptr; });
    layout.format = inkling ? (fp8 ? "polystrata-inkling2-native-fp8-v1" :
        inkling_q8 ? "polystrata-inkling2-native-q8_0-v1" : "polystrata-inkling2-native-f16-v1") :
        gemma ? (mixed ? "polystrata-gemma4-native-int8k-v1" :
        q8 ? "polystrata-gemma4-native-int8-v1" : "polystrata-gemma4-native-f16-v1") :
        qwen4 ? (engine.opt_.kv_format == KvFmt::kRk4v4 ? kLayoutTagQwen4Rk4v4 : q8 ? "polystrata-qwen4-native-q8_0-v1" : "polystrata-qwen4-native-f16-v1") :
        q8 ? "polystrata-qwen35-native-q8_0-v1" : "polystrata-qwen35-native-f16-v1";
    layout.version = 1;
    layout.block_tokens = block_tokens;
    layout.alignment = (fp8 || has_idx) ? alignof(float) : alignof(uint16_t);
    const auto add = [&](uint32_t layer, kvmem::PayloadPlaneKind kind, void* pointer, uint64_t row, uint64_t alignment) {
        require(pointer != nullptr, "KVMem native plane has no device allocation");
        layout.planes.push_back({layer,kind,layout.record_bytes,row*block_tokens,alignment,row});
        layout.record_bytes += row*block_tokens;
        payload_.push_back(static_cast<uint8_t*>(pointer));
    };
    for (const auto& plane : planes_) {
        if (q8) {
            add(plane.layer,kvmem::PayloadPlaneKind::Key,plane.key_codes,key_width_,1);
            add(plane.layer,kvmem::PayloadPlaneKind::KeyScale,plane.key_scales,key_width_/32*2,2);
            if (mixed) add(plane.layer,kvmem::PayloadPlaneKind::Value,plane.values,uint64_t(key_width_)*2,2);
            else {
                add(plane.layer,kvmem::PayloadPlaneKind::Value,plane.value_codes,key_width_,1);
                    add(plane.layer,kvmem::PayloadPlaneKind::ValueScale,plane.value_scales,key_width_/32*2,2);
                }
            } else if (rk4) {
                add(plane.layer,kvmem::PayloadPlaneKind::Key,plane.key_codes,key_width_/2,1);
                add(plane.layer,kvmem::PayloadPlaneKind::KeyScale,plane.key_scales,key_width_/64*2,2);
                add(plane.layer,kvmem::PayloadPlaneKind::Value,plane.value_codes,key_width_/2,1);
                add(plane.layer,kvmem::PayloadPlaneKind::ValueScale,plane.value_scales,key_width_/32*2,2);
            } else if (fp8) {
            // Inkling stores each row's E4M3 codes and per-head float scales together.
            const size_t row = ink_kv8_row(kv_heads_, dim_);
            add(plane.layer,kvmem::PayloadPlaneKind::Key,plane.keys,row,alignof(float));
            add(plane.layer,kvmem::PayloadPlaneKind::Value,plane.values,row,alignof(float));
        } else if (inkling_q8) {
            // Inkling Q8_0 stores each row's int8 codes followed by per-32 half scales together.
            const size_t row = ink_kvq8_row(kv_heads_, dim_);
            add(plane.layer,kvmem::PayloadPlaneKind::Key,plane.keys,row,alignof(uint16_t));
            add(plane.layer,kvmem::PayloadPlaneKind::Value,plane.values,row,alignof(uint16_t));
        } else {
            add(plane.layer,kvmem::PayloadPlaneKind::Key,plane.keys,uint64_t(key_width_)*2,2);
            add(plane.layer,kvmem::PayloadPlaneKind::Value,plane.values,uint64_t(key_width_)*2,2);
        }
        if (plane.idx_pool != nullptr) {
            require(plane.idx_block > 0 && block_tokens % plane.idx_block == 0 &&
                    (uint64_t(plane.idx_dim) * sizeof(float)) % plane.idx_block == 0,
                    "KVMem QSA indexer pool must divide block tokens cleanly");
            const uint64_t idx_row_stride = (uint64_t(plane.idx_dim) * sizeof(float)) / plane.idx_block;
            add(plane.layer,kvmem::PayloadPlaneKind::RawKey,plane.idx_pool,idx_row_stride,alignof(float));
        }
    }
    descriptor_.capabilities = {block_tokens, uint64_t(engine.max_context()), true, true, true, true, true, false};
    descriptor_.validate();
    if (options_.disk_mib)
        require(layout.record_bytes <= disk_limit() && (uint64_t(pages(capacity()))+1)*layout.record_bytes <= host_limit(),
                "KVMem SSD RAM must cover B+R native staging and one replacement record");
    kvmem::RawKvStoreConfig stats;
    stats.n_layer = uint32_t(planes_.size());
    stats.n_embd_k = key_width_;
    stats.n_embd_v = key_width_;
    stats.block_tokens = block_tokens;
    statistics_ = std::make_unique<kvmem::RawKvStore>(stats);
    kvmem::KvMemStoreConfig policy;
    policy.block_tokens = block_tokens;
    policy.select_budget = options_.budget;
    policy.prefill_budget = options_.budget;
    policy.gen_budget = options_.reserve;
    policy.sink_blocks = options_.sink / block_tokens;
    policy.recent_blocks = options_.recent / block_tokens;
    policy.lrfu = options_.lrfu;
    policy.lrfu_lambda = options_.lrfu_lambda;
    policy.lrfu_top_fraction = options_.lrfu_top_fraction;
    selector_ = std::make_unique<kvmem::KvMemStore>(policy);
    const size_t staging = size_t(capacity()) * size_t(layout.record_bytes / block_tokens);
    // Pin transfer buffers on demand. A full resident prefix never restores
    // KV, and short conversations need only their actual rows for archiving.
    // Pre-pinning both B+R buffers needlessly evicts mmap'ed model pages.
    if (options_.disk_mib) io_queue_ = std::make_unique<kvmem::StorageIoQueue>(1,2*staging,1);
    query_sum_.resize(planes_.size() * query_width_);
    think_open_ = engine_.token_id(inkling ? "<|content_thinking|>" : "<think>");
    think_close_ = engine_.token_id(inkling ? "<|end_message|>" : "</think>");
    std::fprintf(stderr, "KVMEM_THINK_TOKENS open=%d close=%d sample_thinking=%d\n",
        think_open_, think_close_, int(options_.sample_thinking));
    if (options_.scorer==kvmem::QueryScorer::PageSoftmax) {
        if (!engine_.shared_recall_) {
            const auto bytes=kvmem::PageSoftmaxCuda::workspace_bytes(pages(engine.max_context()),heads_,kv_heads_,dim_);
            engine_.shared_recall_=std::make_shared<kvmem::PageSoftmaxCuda>(engine_.device_,engine_.dmalloc(bytes,"KVMem Query scoring"),
                bytes,pages(engine.max_context()),heads_,kv_heads_,dim_);
        }
        cuda_recall_=engine_.shared_recall_;
    }
    tool_refresh_ = kvmem::ToolRefreshConfig::from_env();
    std::fprintf(stderr, "KVMEM_TOOL_REFRESH mode=%s stride=%u input_trigger=%u max_skip=%u tail=%u user_rows=%u user_keep_short=%u user_replace_min=%u asst_rows=%u min_swap=%u weights=%.2f/%.2f/%.2f\n",
        kvmem::tool_refresh_mode_name(tool_refresh_.mode), tool_refresh_.stride_tokens,
        tool_refresh_.input_trigger_tokens, tool_refresh_.max_skip_turns,
        tool_refresh_.tail_max_tokens, tool_refresh_.user_max_tokens,
        tool_refresh_.user_short_keep_tokens, tool_refresh_.user_replace_min_tokens,
        tool_refresh_.output_ring_max_rows, tool_refresh_.min_swap_pages,
        tool_refresh_.weight_tool, tool_refresh_.weight_user, tool_refresh_.weight_asst);
    if (const char* fault = std::getenv("KVMEM_POLY_TEST_FAULT")) fault_ = fault;
    reset();
}
KvmemMemory::~KvmemMemory() { io_queue_.reset(); } // drain before records and Engine-owned buffers disappear
void KvmemMemory::PinnedDelete::operator()(uint8_t* p) const noexcept { if(p) cudaFreeHost(p); }
void KvmemMemory::DeviceDelete::operator()(void* p) const noexcept { if(p) (void)cudaFree(p); }
void KvmemMemory::ensure_staging(uint64_t out_rows,uint64_t in_rows) {
    require(!transaction_ && out_rows<=uint64_t(capacity()) && in_rows<=uint64_t(capacity()),
            "cannot resize active or oversized KVMem staging");
    const auto grow=[&](uint64_t rows,std::unique_ptr<uint8_t,PinnedDelete>& owner,uint8_t*& pointer,size_t& allocated) {
        const size_t bytes=size_t(rows)*size_t(descriptor_.layout.record_bytes/block_tokens);
        if(bytes<=allocated)return;
        uint8_t* replacement=nullptr;
        ck(cudaMallocHost(reinterpret_cast<void**>(&replacement),bytes),"KVMem native transfer staging");
        // Every caller will overwrite the needed range before reading it.
        // Allocation failure leaves the old storage and accepted KV intact.
        owner.reset(replacement);pointer=replacement;allocated=bytes;
    };
    grow(std::min<uint64_t>(capacity(),(out_rows+4095)/4096*4096),out_owner_,out_,out_bytes_);
    const uint64_t row_bytes = descriptor_.layout.record_bytes / block_tokens;
    const uint64_t aligned_slice = std::max<uint64_t>(block_tokens, (restore_slice_bytes_ / row_bytes) / block_tokens * block_tokens);
    const auto limit = std::min<uint64_t>(capacity(), aligned_slice);
    grow(std::min(limit,((in_rows+255)/256)*256),in_owner_,in_,in_bytes_);
}
void KvmemMemory::rebind(std::vector<KvmemPlane> planes) {
    require(!transaction_ && planes.size()==planes_.size(),"cannot rebind incompatible or busy KVMem planes");
    planes_=std::move(planes);payload_.clear();
    const auto& arch = engine_.gg_->get("general.architecture")->s;
    const bool inkling = arch == "inkling2_loop" || arch == "inkling2";
    const auto format = engine_.opt_.kv_format;
    const bool q8 = !inkling && (format == KvFmt::kQ8_0 || format == KvFmt::kInt8 || format == KvFmt::kInt8K);
    const bool mixed = !inkling && format == KvFmt::kInt8K;
    const bool rk4 = !inkling && format == KvFmt::kRk4v4;
    for(const auto& p:planes_) {
        if(q8) {
            payload_.push_back(reinterpret_cast<uint8_t*>(p.key_codes));
            payload_.push_back(reinterpret_cast<uint8_t*>(p.key_scales));
            if (mixed) payload_.push_back(reinterpret_cast<uint8_t*>(p.values));
            else {
                payload_.push_back(reinterpret_cast<uint8_t*>(p.value_codes));
                payload_.push_back(reinterpret_cast<uint8_t*>(p.value_scales));
            }
        } else if (rk4) {
            payload_.push_back(reinterpret_cast<uint8_t*>(p.key_codes));
            payload_.push_back(reinterpret_cast<uint8_t*>(p.key_scales));
            payload_.push_back(reinterpret_cast<uint8_t*>(p.value_codes));
            payload_.push_back(reinterpret_cast<uint8_t*>(p.value_scales));
        } else {
            payload_.push_back(reinterpret_cast<uint8_t*>(p.keys));
            payload_.push_back(reinterpret_cast<uint8_t*>(p.values));
        }
        if (p.idx_pool != nullptr) payload_.push_back(reinterpret_cast<uint8_t*>(p.idx_pool));
    }
    for(auto* p:payload_) require(p!=nullptr,"rebound KVMem plane has no device allocation");
    require(payload_.size() == descriptor_.layout.planes.size(), "rebound KVMem planes differ from layout");
    compact_planes_dirty_ = true;
}
int KvmemMemory::capacity() const { return int(options_.budget + options_.reserve); }
int KvmemMemory::append_room() const {
    return resident_.size() == versions_.size() ? std::max(int(options_.reserve), capacity() - int(visible_))
                                               : int(options_.reserve);
}
kvmem::MemoryDescriptor KvmemMemory::descriptor() const { return descriptor_; }
kvmem::MemoryStamp KvmemMemory::stamp() const noexcept { return stamp_; }

void KvmemMemory::reset() {
    require(!transaction_, "cannot reset a pending KVMem transaction");
    archive_.clear(); origins_.clear(); versions_.clear(); host_versions_.clear(); resident_.clear();
    statistics_->clear();
    selector_ = std::make_unique<kvmem::KvMemStore>(selector_->config());
    const auto incarnation = stamp_.session.incarnation + 1;
    // A restored old incarnation can be followed by a new conversation. Its
    // ID must not collide with another parked incarnation from that past.
    const auto id = options_.sessions > 1 || !stamp_.session.id ? next_session.fetch_add(1) : stamp_.session.id;
    stamp_ = {true, {id, incarnation}, 1, 0, 0, 1};
    graph_=kvmem::GraphSnapshot{};
    graph_.block_tokens=block_tokens;
    if(!engine_.shared_graph_budget_) engine_.shared_graph_budget_=std::make_shared<kvmem::GraphStatisticsBudget>(256u<<20);
    graph_.set_budget(engine_.shared_graph_budget_);
    feedback_.restore({});output_samples_={};
    query_rows_.clear();replaying_=output_phase_=false;
    visible_ = 0;
    query_begin_ = query_end_ = -1;
    active_query_begin_ = active_query_end_ = -1;
    query_capture_ = query_frozen_ = false;
    query_tokens_ = 0;
    passive_capture_kind_ = PassiveCaptureKind::None;
    user_anchor_state_.clear();
    fallback_user_anchor_head_.reset();
    fallback_anchor_head_begin_ = fallback_anchor_head_end_ = -1;
    fallback_head_for_primary_ = true;
    tool_tail_query_.reset();
    output_q_ring_.clear();
    output_q_layers_ = 0;
    last_recall_frontier_ = 0;
    skipped_tool_turns_ = 0;
    allow_user_anchor_ = true;
    std::fill(query_sum_.begin(), query_sum_.end(), 0.f);
}
void KvmemMemory::invalidate() noexcept { stamp_.valid = false; ++stamp_.history_revision; }
kvmem::BlockDescriptor KvmemMemory::block(uint32_t id) const {
    require(id < versions_.size() && uint64_t(id) * block_tokens < stamp_.frontier, "unknown KVMem block");
    return {stamp_.session, id, uint64_t(id) * block_tokens,
            uint32_t(std::min<uint64_t>(block_tokens, stamp_.frontier - uint64_t(id) * block_tokens)),
            versions_[id], versions_[id]};
}
kvmem::MemorySnapshot KvmemMemory::snapshot() const {
    kvmem::MemorySnapshot result;
    result.stamp = stamp_;
    result.resident = resident_;
    for (uint32_t id = 0; id < versions_.size(); ++id) result.blocks.push_back({block(id), host_versions_[id]});
    return result;
}
int64_t KvmemMemory::compact_position(int64_t logical) const {
    require(stamp_.valid && logical >= int64_t(stamp_.frontier), "KVMem execution is outside its committed prefix");
    const uint64_t result = visible_ + uint64_t(logical) - stamp_.frontier;
    require(result <= uint64_t(capacity()), "KVMem compact address exceeds B+R");
    return int64_t(result);
}
std::vector<uint64_t> KvmemMemory::mandatory() const {
    std::vector<uint32_t> media;
    for(const auto& image:engine_.images_) {
        const uint64_t end=std::min<uint64_t>(stamp_.frontier,uint64_t(image.at)+uint64_t(image.n));
        if(image.at<0 || uint64_t(image.at)>=end)continue;
        for(uint64_t page=uint64_t(image.at)/block_tokens;page<pages(end);++page)media.push_back(uint32_t(page));
    }
    const auto required=kvmem::query_prefix_required(stamp_.frontier,block_tokens,
        options_.sink/block_tokens,options_.recent/block_tokens,media);
    return {required.begin(),required.end()};
}
std::vector<double> KvmemMemory::score_query_tensor(const StoredQueryTensor& qt, const kvmem::QueryScoreFrame& frame) const {
    const uint32_t count = uint32_t(frame.starts.size());
    if (count == 0 || qt.rows == 0 || qt.layers == 0 || qt.width != query_width_ ||
        qt.data.size() < size_t(qt.layers) * size_t(qt.rows) * size_t(query_width_))
        return std::vector<double>(count, 0.0);
    std::vector<uint32_t> rows(planes_.size(), qt.rows);
    uint32_t target_slots = uint32_t(engine_.n_layer_);
    const auto& arch = engine_.gg_->get("general.architecture")->s;
    if (arch == "inkling2_loop" || arch == "inkling2") {
        target_slots += uint32_t(engine_.shape_i("loop.count") - 1) *
                        uint32_t(engine_.shape_i("loop.end") - engine_.shape_i("loop.start"));
    }
    for (size_t slot = 0; slot < planes_.size(); ++slot)
        if (planes_[slot].layer >= target_slots || slot >= qt.layers) rows[slot] = 0;
    kvmem::PageQueryView query{qt.data.data(), rows.data(), uint32_t(planes_.size()), qt.rows, heads_, kv_heads_, dim_};
    query.attention_scale = attention_scale;
    return options_.scorer == kvmem::QueryScorer::PageSoftmax
        ? cuda_recall_->score(*statistics_, query, frame, options_.aggregation)
        : kvmem::mean_query_cosine_scores(*statistics_, query, count, options_.aggregation);
}
namespace {
UserAnchorState restore_user_anchor_state(
    const std::shared_ptr<const StoredQueryTensor>& legacy_saved,
    const UserAnchorState& state) {
    if (state.has_primary()) return state;
    UserAnchorState out;
    if (legacy_saved && legacy_saved->rows > 0) {
        out.primary = legacy_saved;
        out.primary_meta.rows = legacy_saved->rows;
        out.primary_meta.source_tokens = legacy_saved->rows;
    }
    return out;
}

std::shared_ptr<StoredQueryTensor> build_subsampled_query_tensor(
    uint32_t layers,
    uint32_t width,
    const float* data,
    uint32_t total_rows,
    const std::vector<uint32_t>& idx) {
    auto qt = std::make_shared<StoredQueryTensor>();
    qt->layers = layers;
    qt->rows = uint32_t(idx.size());
    qt->width = width;
    qt->data = kvmem::concat_layer_query_rows(layers, width, nullptr, 0u, {}, data, total_rows, idx);
    return qt;
}

std::shared_ptr<const StoredQueryTensor> subsample_existing_query_tensor(
    const std::shared_ptr<const StoredQueryTensor>& src,
    uint32_t max_rows) {
    if (!src || src->rows == 0 || max_rows == 0) return nullptr;
    if (src->rows <= max_rows) return src;
    const auto idx = kvmem::subsample_row_indices(src->rows, max_rows);
    if (idx.empty()) return nullptr;
    return build_subsampled_query_tensor(src->layers, src->width, src->data.data(), src->rows, idx);
}

void reset_candidate_eval_streaks(std::vector<UserAnchorCandidate>& candidates) noexcept {
    for (auto& c : candidates) {
        c.meta.win_streak = 0;
        c.meta.lose_streak = 0;
        c.meta.eval_count = 0;
    }
}
} // namespace

void KvmemMemory::save_user_query_from_current() {
    if (!tool_refresh_.enabled()) return;
    const char* src = passive_capture_kind_ == PassiveCaptureKind::UserTask ? "passive_user_task" : "query_probe";
    const uint32_t existing_rows = user_anchor_state_.primary_rows();
    const uint32_t existing_layers = user_anchor_state_.primary ? user_anchor_state_.primary->layers : 0u;
    if (query_tokens_ <= 0 || query_end_ <= query_begin_) {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=skip reason=%s source=%s query_begin=%lld query_end=%lld query_tokens=%d existing_rows=%u\n",
            query_end_ <= query_begin_ ? "invalid_span" : "zero_query_tokens",
            src, (long long)query_begin_, (long long)query_end_, query_tokens_, existing_rows);
        return;
    }
    const uint32_t total_rows = uint32_t(query_end_ - query_begin_);
    std::vector<kvmem::TokenInterval> img_intervals;
    img_intervals.reserve(engine_.images_.size());
    for (const auto& image : engine_.images_) {
        if (image.n > 0) img_intervals.push_back({image.at, image.at + image.n});
    }
    const uint32_t effective_rows = kvmem::effective_text_tokens_in_span(query_begin_, query_end_, img_intervals);
    const uint32_t policy_rows = effective_rows > 0 ? effective_rows : total_rows;
    const uint64_t cur_frontier = std::max<uint64_t>(stamp_.frontier, uint64_t(std::max<int64_t>(0, query_end_)));
    std::vector<kvmem::UserAnchorCandidateMeta> cand_metas;
    cand_metas.reserve(user_anchor_state_.candidates.size());
    for (const auto& c : user_anchor_state_.candidates) cand_metas.push_back(c.meta);

    auto decision = kvmem::decide_user_anchor_slot_update(
        tool_refresh_, allow_user_anchor_, policy_rows, cur_frontier,
        user_anchor_state_.primary_meta, cand_metas);
    if (decision.action == kvmem::UserAnchorAction::Skip || decision.action == kvmem::UserAnchorAction::Keep) {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=%s reason=%s source=%s query_begin=%lld query_end=%lld total_rows=%u kept_rows=%u new_rows=0 saved_rows=%u layers=%u candidates=%zu\n",
            kvmem::user_anchor_action_name(decision.action), decision.reason, src,
            (long long)query_begin_, (long long)query_end_, policy_rows, existing_rows, existing_rows, existing_layers,
            user_anchor_state_.candidates.size());
        return;
    }
    const size_t expected = planes_.size() * size_t(total_rows) * query_width_;
    if (query_rows_.size() != expected) {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=skip reason=query_rows_size_mismatch source=%s query_begin=%lld query_end=%lld total_rows=%u rows_size=%zu expected=%zu existing_rows=%u\n",
            src, (long long)query_begin_, (long long)query_end_, total_rows, query_rows_.size(), expected, existing_rows);
        return;
    }
    std::vector<uint32_t> text_offsets;
    if (effective_rows > 0 && effective_rows < total_rows) {
        text_offsets.reserve(effective_rows);
        for (uint32_t r = 0; r < total_rows; ++r) {
            const int64_t pos = query_begin_ + int64_t(r);
            bool in_img = false;
            for (const auto& iv : img_intervals) {
                if (pos >= iv.begin && pos < iv.end) {
                    in_img = true;
                    break;
                }
            }
            if (!in_img) text_offsets.push_back(r);
        }
    }
    const auto pick_query_indices = [&](uint32_t target_rows) -> std::vector<uint32_t> {
        if (!text_offsets.empty()) {
            auto local = kvmem::subsample_row_indices(uint32_t(text_offsets.size()), target_rows);
            for (uint32_t& pos : local) pos = text_offsets[pos];
            return local;
        }
        return kvmem::subsample_row_indices(total_rows, target_rows);
    };
    const uint32_t layers = uint32_t(planes_.size());
    const auto make_new_tensor = [&](uint32_t target_rows) -> std::shared_ptr<StoredQueryTensor> {
        const auto idx = pick_query_indices(target_rows);
        if (idx.empty()) return nullptr;
        return build_subsampled_query_tensor(layers, query_width_, query_rows_.data(), total_rows, idx);
    };

    if (decision.action == kvmem::UserAnchorAction::StageCandidate ||
        decision.action == kvmem::UserAnchorAction::SettleAndStage) {
        auto cand_qt = make_new_tensor(decision.take_new_rows);
        if (!cand_qt) {
            std::fprintf(stderr,
                "KVMEM_USER_ANCHOR action=skip reason=empty_subsample source=%s query_begin=%lld query_end=%lld total_rows=%u existing_rows=%u\n",
                src, (long long)query_begin_, (long long)query_end_, policy_rows, existing_rows);
            return;
        }
        if (decision.action == kvmem::UserAnchorAction::SettleAndStage &&
            decision.settle_candidate_idx >= 0 &&
            size_t(decision.settle_candidate_idx) < user_anchor_state_.candidates.size()) {
            auto settled = std::move(user_anchor_state_.candidates[size_t(decision.settle_candidate_idx)]);
            user_anchor_state_.candidates.erase(user_anchor_state_.candidates.begin() + decision.settle_candidate_idx);
            reset_candidate_eval_streaks(user_anchor_state_.candidates);
            user_anchor_state_.primary = std::move(settled.query);
            user_anchor_state_.primary_meta.source_tokens = settled.meta.source_tokens;
            user_anchor_state_.primary_meta.rows = user_anchor_state_.primary_rows();
            user_anchor_state_.primary_meta.eval_count = std::max<uint32_t>(1u, settled.meta.eval_count);
            user_anchor_state_.primary_meta.created_frontier = settled.meta.created_frontier;
            user_anchor_state_.primary_meta.from_fallback = false;
        } else if (decision.evict_candidate_idx >= 0 &&
                   size_t(decision.evict_candidate_idx) < user_anchor_state_.candidates.size()) {
            user_anchor_state_.candidates.erase(user_anchor_state_.candidates.begin() + decision.evict_candidate_idx);
        }
        UserAnchorCandidate cand;
        cand.meta.source_tokens = policy_rows;
        cand.meta.rows = cand_qt->rows;
        cand.meta.created_frontier = cur_frontier;
        cand.meta.created_seq = user_anchor_state_.next_seq++;
        cand.query = std::move(cand_qt);
        const uint32_t cand_rows = cand.meta.rows;
        user_anchor_state_.candidates.push_back(std::move(cand));
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=%s reason=%s source=%s query_begin=%lld query_end=%lld total_rows=%u kept_rows=%u new_rows=%u saved_rows=%u layers=%u candidates=%zu\n",
            kvmem::user_anchor_action_name(decision.action), decision.reason, src,
            (long long)query_begin_, (long long)query_end_, policy_rows,
            user_anchor_state_.primary_rows(), cand_rows, user_anchor_state_.primary_rows(),
            layers, user_anchor_state_.candidates.size());
        return;
    }

    if (decision.action == kvmem::UserAnchorAction::UpgradeDemote) {
        auto primary_qt = make_new_tensor(decision.take_new_rows);
        if (!primary_qt) {
            std::fprintf(stderr,
                "KVMEM_USER_ANCHOR action=skip reason=empty_subsample source=%s query_begin=%lld query_end=%lld total_rows=%u existing_rows=%u\n",
                src, (long long)query_begin_, (long long)query_end_, policy_rows, existing_rows);
            return;
        }
        uint32_t demoted_rows = 0;
        if (tool_refresh_.user_max_candidates > 0 && user_anchor_state_.primary && decision.demote_old_rows > 0) {
            auto demoted_qt = subsample_existing_query_tensor(user_anchor_state_.primary, decision.demote_old_rows);
            if (demoted_qt) {
                if (decision.evict_candidate_idx >= 0 &&
                    size_t(decision.evict_candidate_idx) < user_anchor_state_.candidates.size()) {
                    user_anchor_state_.candidates.erase(user_anchor_state_.candidates.begin() + decision.evict_candidate_idx);
                }
                while (user_anchor_state_.candidates.size() >= tool_refresh_.user_max_candidates) {
                    user_anchor_state_.candidates.erase(user_anchor_state_.candidates.begin());
                }
                reset_candidate_eval_streaks(user_anchor_state_.candidates);
                UserAnchorCandidate demoted;
                demoted.meta.source_tokens = user_anchor_state_.primary_meta.source_tokens;
                demoted.meta.rows = demoted_qt->rows;
                demoted.meta.created_frontier = user_anchor_state_.primary_meta.created_frontier;
                demoted.meta.created_seq = user_anchor_state_.next_seq++;
                demoted.query = std::move(demoted_qt);
                demoted_rows = demoted.meta.rows;
                user_anchor_state_.candidates.push_back(std::move(demoted));
            }
        }
        user_anchor_state_.primary = std::move(primary_qt);
        user_anchor_state_.primary_meta.source_tokens = policy_rows;
        user_anchor_state_.primary_meta.rows = user_anchor_state_.primary_rows();
        user_anchor_state_.primary_meta.eval_count = 0;
        user_anchor_state_.primary_meta.created_frontier = cur_frontier;
        user_anchor_state_.primary_meta.from_fallback = false;
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=upgrade_demote reason=%s source=%s query_begin=%lld query_end=%lld total_rows=%u kept_rows=0 new_rows=%u saved_rows=%u layers=%u demoted_rows=%u candidates=%zu\n",
            decision.reason, src, (long long)query_begin_, (long long)query_end_, policy_rows,
            user_anchor_state_.primary_rows(), user_anchor_state_.primary_rows(), layers,
            demoted_rows, user_anchor_state_.candidates.size());
        return;
    }

    const bool can_merge = decision.action == kvmem::UserAnchorAction::Merge &&
        user_anchor_state_.primary && user_anchor_state_.primary->rows > 0 &&
        user_anchor_state_.primary->layers == layers &&
        user_anchor_state_.primary->width == query_width_ &&
        user_anchor_state_.primary->data.size() >=
            size_t(user_anchor_state_.primary->layers) * size_t(user_anchor_state_.primary->rows) * size_t(query_width_);
    std::vector<uint32_t> old_idx;
    if (can_merge) {
        old_idx = kvmem::subsample_row_indices(user_anchor_state_.primary->rows, decision.keep_old_rows);
    }
    const uint32_t target_new = can_merge ? decision.take_new_rows : std::min(policy_rows, tool_refresh_.user_max_tokens);
    const auto new_idx = pick_query_indices(target_new);
    if (new_idx.empty()) {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=skip reason=empty_subsample source=%s query_begin=%lld query_end=%lld total_rows=%u existing_rows=%u\n",
            src, (long long)query_begin_, (long long)query_end_, policy_rows, existing_rows);
        return;
    }
    const uint32_t kept_rows = uint32_t(old_idx.size());
    const uint32_t added_rows = uint32_t(new_idx.size());
    auto qt = std::make_shared<StoredQueryTensor>();
    qt->layers = layers;
    qt->rows = kept_rows + added_rows;
    qt->width = query_width_;
    qt->data = kvmem::concat_layer_query_rows(
        layers, query_width_,
        can_merge ? user_anchor_state_.primary->data.data() : nullptr,
        can_merge ? user_anchor_state_.primary->rows : 0u,
        old_idx,
        query_rows_.data(), total_rows, new_idx);
    user_anchor_state_.primary = std::move(qt);
    if (can_merge) {
        user_anchor_state_.primary_meta.rows = user_anchor_state_.primary_rows();
        user_anchor_state_.primary_meta.source_tokens = std::max(user_anchor_state_.primary_meta.source_tokens, policy_rows);
    } else {
        user_anchor_state_.primary_meta.source_tokens = policy_rows;
        user_anchor_state_.primary_meta.rows = user_anchor_state_.primary_rows();
        user_anchor_state_.primary_meta.eval_count = 0;
        user_anchor_state_.primary_meta.created_frontier = cur_frontier;
        user_anchor_state_.primary_meta.from_fallback = false;
        user_anchor_state_.candidates.clear();
    }
    std::fprintf(stderr,
        "KVMEM_USER_ANCHOR action=%s reason=%s source=%s query_begin=%lld query_end=%lld total_rows=%u kept_rows=%u new_rows=%u saved_rows=%u layers=%u candidates=%zu\n",
        can_merge ? "merge" : "replace",
        can_merge ? decision.reason : (decision.action == kvmem::UserAnchorAction::Merge ? "incompatible_old_anchor" : decision.reason),
        src, (long long)query_begin_, (long long)query_end_, policy_rows, kept_rows, added_rows,
        user_anchor_state_.primary_rows(), user_anchor_state_.primary->layers,
        user_anchor_state_.candidates.size());
}
void KvmemMemory::save_fallback_user_anchor_single() {
    if (!tool_refresh_.enabled()) return;
    const uint32_t existing_rows = saved_user_query_rows();
    const bool to_primary = existing_rows == 0u;
    if (!to_primary && user_anchor_state_.candidates.size() >= tool_refresh_.user_max_candidates) {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=keep reason=already_has_anchor source=passive_fallback_user_anchor "
            "query_begin=%lld query_end=%lld kept_rows=%u saved_rows=%u candidates=%zu\n",
            (long long)query_begin_, (long long)query_end_, existing_rows, existing_rows,
            user_anchor_state_.candidates.size());
        return;
    }
    if (query_tokens_ <= 0 || query_end_ <= query_begin_) {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=skip reason=%s source=passive_fallback_user_anchor "
            "query_begin=%lld query_end=%lld query_tokens=%d existing_rows=%u\n",
            query_end_ <= query_begin_ ? "invalid_span" : "zero_query_tokens",
            (long long)query_begin_, (long long)query_end_, query_tokens_, existing_rows);
        return;
    }
    const uint32_t total_rows = uint32_t(query_end_ - query_begin_);
    const size_t expected = planes_.size() * size_t(total_rows) * query_width_;
    if (query_rows_.size() != expected) {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=skip reason=query_rows_size_mismatch source=passive_fallback_user_anchor "
            "query_begin=%lld query_end=%lld total_rows=%u rows_size=%zu expected=%zu existing_rows=%u\n",
            (long long)query_begin_, (long long)query_end_, total_rows, query_rows_.size(), expected, existing_rows);
        return;
    }
    const uint32_t max_rows = std::max<uint32_t>(1u, tool_refresh_.user_max_tokens);
    const uint32_t slot_max = to_primary
        ? max_rows
        : std::min(max_rows, std::max<uint32_t>(1u, tool_refresh_.user_candidate_max_tokens));
    const uint32_t target = std::min(total_rows, slot_max);
    const auto idx = kvmem::subsample_row_indices(total_rows, target);
    if (idx.empty()) {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=skip reason=empty_subsample source=passive_fallback_user_anchor "
            "query_begin=%lld query_end=%lld total_rows=%u existing_rows=%u\n",
            (long long)query_begin_, (long long)query_end_, total_rows, existing_rows);
        return;
    }
    auto qt = std::make_shared<StoredQueryTensor>();
    qt->layers = uint32_t(planes_.size());
    qt->rows = uint32_t(idx.size());
    qt->width = query_width_;
    qt->data = kvmem::concat_layer_query_rows(
        qt->layers, query_width_, nullptr, 0u, {}, query_rows_.data(), total_rows, idx);
    if (to_primary) {
        user_anchor_state_.primary = std::move(qt);
        user_anchor_state_.primary_meta = {total_rows, user_anchor_state_.primary_rows(), 0u, stamp_.frontier, true};
        user_anchor_state_.candidates.clear();
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=replace reason=fallback_single source=passive_fallback_user_anchor "
            "query_begin=%lld query_end=%lld total_rows=%u head_rows=%u tail_rows=0 saved_rows=%u layers=%u candidates=%zu\n",
            (long long)query_begin_, (long long)query_end_, total_rows,
            user_anchor_state_.primary_rows(), user_anchor_state_.primary_rows(), user_anchor_state_.primary->layers,
            user_anchor_state_.candidates.size());
    } else {
        UserAnchorCandidate cand;
        cand.meta.source_tokens = total_rows;
        cand.meta.rows = qt->rows;
        cand.meta.created_frontier = stamp_.frontier;
        cand.meta.created_seq = user_anchor_state_.next_seq++;
        const uint32_t cand_rows = cand.meta.rows;
        const uint32_t cand_layers = qt->layers;
        cand.query = std::move(qt);
        user_anchor_state_.candidates.push_back(std::move(cand));
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=stage_candidate reason=fallback_candidate_single source=passive_fallback_user_anchor "
            "query_begin=%lld query_end=%lld total_rows=%u head_rows=%u tail_rows=0 new_rows=%u saved_rows=%u layers=%u candidates=%zu\n",
            (long long)query_begin_, (long long)query_end_, total_rows,
            cand_rows, cand_rows, user_anchor_state_.primary_rows(), cand_layers,
            user_anchor_state_.candidates.size());
    }
}
void KvmemMemory::save_fallback_user_anchor_head() {
    if (!tool_refresh_.enabled()) return;
    const uint32_t existing_rows = saved_user_query_rows();
    const bool to_primary = existing_rows == 0u;
    if (!to_primary && user_anchor_state_.candidates.size() >= tool_refresh_.user_max_candidates) {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=keep reason=already_has_anchor source=passive_fallback_user_anchor "
            "head_begin=%lld head_end=%lld kept_rows=%u saved_rows=%u candidates=%zu\n",
            (long long)query_begin_, (long long)query_end_, existing_rows, existing_rows,
            user_anchor_state_.candidates.size());
        return;
    }
    if (query_tokens_ <= 0 || query_end_ <= query_begin_) {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=skip reason=%s source=passive_fallback_user_anchor "
            "head_begin=%lld head_end=%lld query_tokens=%d existing_rows=%u\n",
            query_end_ <= query_begin_ ? "invalid_span" : "zero_query_tokens",
            (long long)query_begin_, (long long)query_end_, query_tokens_, existing_rows);
        return;
    }
    const uint32_t total_rows = uint32_t(query_end_ - query_begin_);
    const size_t expected = planes_.size() * size_t(total_rows) * query_width_;
    if (query_rows_.size() != expected) {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=skip reason=query_rows_size_mismatch source=passive_fallback_user_anchor "
            "head_begin=%lld head_end=%lld total_rows=%u rows_size=%zu expected=%zu existing_rows=%u\n",
            (long long)query_begin_, (long long)query_end_, total_rows, query_rows_.size(), expected, existing_rows);
        return;
    }
    const uint32_t max_rows = std::max<uint32_t>(1u, tool_refresh_.user_max_tokens);
    const uint32_t slot_max = to_primary
        ? max_rows
        : std::min(max_rows, std::max<uint32_t>(1u, tool_refresh_.user_candidate_max_tokens));
    const auto budget = kvmem::fallback_head_tail_row_budget(slot_max, 0u);
    const uint32_t target = std::min(total_rows, budget.head_target);
    const auto idx = kvmem::subsample_row_indices(total_rows, target);
    if (idx.empty()) {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=skip reason=empty_subsample source=passive_fallback_user_anchor "
            "head_begin=%lld head_end=%lld total_rows=%u existing_rows=%u\n",
            (long long)query_begin_, (long long)query_end_, total_rows, existing_rows);
        return;
    }
    auto qt = std::make_shared<StoredQueryTensor>();
    qt->layers = uint32_t(planes_.size());
    qt->rows = uint32_t(idx.size());
    qt->width = query_width_;
    qt->data = kvmem::concat_layer_query_rows(
        qt->layers, query_width_, nullptr, 0u, {}, query_rows_.data(), total_rows, idx);
    fallback_user_anchor_head_ = qt;
    fallback_anchor_head_begin_ = query_begin_;
    fallback_anchor_head_end_ = query_end_;
    fallback_head_for_primary_ = to_primary;
    if (to_primary) {
        user_anchor_state_.primary = std::move(qt);
        user_anchor_state_.primary_meta = {total_rows, user_anchor_state_.primary_rows(), 0u, stamp_.frontier, true};
        user_anchor_state_.candidates.clear();
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=stage reason=fallback_head source=passive_fallback_user_anchor "
            "head_begin=%lld head_end=%lld total_rows=%u head_rows=%u tail_rows=0 saved_rows=%u layers=%u candidates=%zu\n",
            (long long)fallback_anchor_head_begin_, (long long)fallback_anchor_head_end_, total_rows,
            user_anchor_state_.primary_rows(), user_anchor_state_.primary_rows(), user_anchor_state_.primary->layers,
            user_anchor_state_.candidates.size());
    } else {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=stage reason=fallback_candidate_head source=passive_fallback_user_anchor "
            "head_begin=%lld head_end=%lld total_rows=%u head_rows=%u tail_rows=0 saved_rows=%u layers=%u candidates=%zu\n",
            (long long)fallback_anchor_head_begin_, (long long)fallback_anchor_head_end_, total_rows,
            fallback_user_anchor_head_->rows, user_anchor_state_.primary_rows(), fallback_user_anchor_head_->layers,
            user_anchor_state_.candidates.size());
    }
}
void KvmemMemory::save_fallback_user_anchor_tail() {
    if (!tool_refresh_.enabled()) return;
    const auto clear_head = [&]() {
        fallback_user_anchor_head_.reset();
        fallback_anchor_head_begin_ = fallback_anchor_head_end_ = -1;
        fallback_head_for_primary_ = true;
    };
    const bool has_head = fallback_user_anchor_head_ &&
        fallback_user_anchor_head_->rows > 0 &&
        fallback_user_anchor_head_->layers == uint32_t(planes_.size()) &&
        fallback_user_anchor_head_->width == query_width_ &&
        fallback_user_anchor_head_->data.size() >=
            size_t(fallback_user_anchor_head_->layers) * size_t(fallback_user_anchor_head_->rows) * size_t(query_width_);
    const bool to_primary = has_head ? fallback_head_for_primary_ : !has_saved_user_query();
    if (!to_primary && user_anchor_state_.candidates.size() >= tool_refresh_.user_max_candidates) {
        const uint32_t existing_rows = saved_user_query_rows();
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=keep reason=already_has_anchor source=passive_fallback_user_anchor "
            "tail_begin=%lld tail_end=%lld kept_rows=%u saved_rows=%u candidates=%zu\n",
            (long long)query_begin_, (long long)query_end_, existing_rows, existing_rows,
            user_anchor_state_.candidates.size());
        clear_head();
        return;
    }
    if (query_tokens_ <= 0 || query_end_ <= query_begin_) {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=skip reason=%s source=passive_fallback_user_anchor "
            "tail_begin=%lld tail_end=%lld query_tokens=%d existing_rows=%u\n",
            query_end_ <= query_begin_ ? "invalid_span" : "zero_query_tokens",
            (long long)query_begin_, (long long)query_end_, query_tokens_, saved_user_query_rows());
        clear_head();
        return;
    }
    const uint32_t total_rows = uint32_t(query_end_ - query_begin_);
    const size_t expected = planes_.size() * size_t(total_rows) * query_width_;
    if (query_rows_.size() != expected) {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=skip reason=query_rows_size_mismatch source=passive_fallback_user_anchor "
            "tail_begin=%lld tail_end=%lld total_rows=%u rows_size=%zu expected=%zu existing_rows=%u\n",
            (long long)query_begin_, (long long)query_end_, total_rows, query_rows_.size(), expected, saved_user_query_rows());
        clear_head();
        return;
    }
    const uint32_t max_rows = std::max<uint32_t>(1u, tool_refresh_.user_max_tokens);
    const uint32_t slot_max = to_primary
        ? max_rows
        : std::min(max_rows, std::max<uint32_t>(1u, tool_refresh_.user_candidate_max_tokens));
    const uint32_t head_rows = has_head ? fallback_user_anchor_head_->rows : 0u;
    const auto budget = kvmem::fallback_head_tail_row_budget(slot_max, head_rows);
    const uint32_t target_tail = std::min(total_rows, budget.tail_target);
    const auto tail_idx = kvmem::subsample_row_indices(total_rows, target_tail);
    std::vector<uint32_t> head_idx;
    if (has_head) {
        const uint32_t max_head = std::min(head_rows, slot_max);
        head_idx = kvmem::subsample_row_indices(head_rows, max_head);
    }
    if (head_idx.empty() && tail_idx.empty()) {
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=skip reason=empty_subsample source=passive_fallback_user_anchor "
            "tail_begin=%lld tail_end=%lld total_rows=%u existing_rows=%u\n",
            (long long)query_begin_, (long long)query_end_, total_rows, saved_user_query_rows());
        clear_head();
        return;
    }
    auto qt = std::make_shared<StoredQueryTensor>();
    qt->layers = uint32_t(planes_.size());
    qt->rows = uint32_t(head_idx.size() + tail_idx.size());
    qt->width = query_width_;
    qt->data = kvmem::concat_layer_query_rows(
        qt->layers, query_width_,
        has_head ? fallback_user_anchor_head_->data.data() : nullptr, head_rows, head_idx,
        query_rows_.data(), total_rows, tail_idx);
    const uint32_t span_source_tokens = (has_head && fallback_anchor_head_begin_ >= 0 && query_end_ > fallback_anchor_head_begin_)
        ? uint32_t(query_end_ - fallback_anchor_head_begin_)
        : total_rows;
    if (to_primary) {
        user_anchor_state_.primary = std::move(qt);
        user_anchor_state_.primary_meta = {span_source_tokens, user_anchor_state_.primary_rows(), 0u, stamp_.frontier, true};
        user_anchor_state_.candidates.clear();
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=replace reason=%s source=passive_fallback_user_anchor "
            "head_begin=%lld head_end=%lld tail_begin=%lld tail_end=%lld head_rows=%u tail_rows=%u saved_rows=%u layers=%u candidates=%zu\n",
            has_head ? "fallback_head_tail" : "fallback_tail_only",
            (long long)fallback_anchor_head_begin_, (long long)fallback_anchor_head_end_,
            (long long)query_begin_, (long long)query_end_,
            uint32_t(head_idx.size()), uint32_t(tail_idx.size()),
            user_anchor_state_.primary_rows(), user_anchor_state_.primary->layers,
            user_anchor_state_.candidates.size());
    } else {
        UserAnchorCandidate cand;
        cand.meta.source_tokens = span_source_tokens;
        cand.meta.rows = qt->rows;
        cand.meta.created_frontier = stamp_.frontier;
        cand.meta.created_seq = user_anchor_state_.next_seq++;
        const uint32_t cand_rows = cand.meta.rows;
        const uint32_t cand_layers = qt->layers;
        cand.query = std::move(qt);
        user_anchor_state_.candidates.push_back(std::move(cand));
        std::fprintf(stderr,
            "KVMEM_USER_ANCHOR action=stage_candidate reason=%s source=passive_fallback_user_anchor "
            "head_begin=%lld head_end=%lld tail_begin=%lld tail_end=%lld head_rows=%u tail_rows=%u new_rows=%u saved_rows=%u layers=%u candidates=%zu\n",
            has_head ? "fallback_candidate_head_tail" : "fallback_candidate_tail_only",
            (long long)fallback_anchor_head_begin_, (long long)fallback_anchor_head_end_,
            (long long)query_begin_, (long long)query_end_,
            uint32_t(head_idx.size()), uint32_t(tail_idx.size()),
            cand_rows, user_anchor_state_.primary_rows(), cand_layers,
            user_anchor_state_.candidates.size());
    }
    clear_head();
}
void KvmemMemory::save_tool_tail_from_current() {
    if (!tool_refresh_.enabled() || query_tokens_ <= 0 || query_end_ <= query_begin_) return;
    const uint32_t total_rows = uint32_t(query_end_ - query_begin_);
    const size_t expected = planes_.size() * size_t(total_rows) * query_width_;
    if (query_rows_.size() != expected) return;
    auto qt = std::make_shared<StoredQueryTensor>();
    qt->layers = uint32_t(planes_.size());
    qt->rows = total_rows;
    qt->width = query_width_;
    qt->data = std::move(query_rows_);
    tool_tail_query_ = std::move(qt);
}
std::vector<uint64_t> KvmemMemory::select(bool retrieval) const {
    if (retrieval && query_tokens_>0) {
        const uint32_t count=uint32_t(query_frame_.starts.size());
        std::vector<uint32_t> rows(planes_.size(),uint32_t(query_tokens_));
        uint32_t target_slots = uint32_t(engine_.n_layer_);
        const auto& arch = engine_.gg_->get("general.architecture")->s;
        if (arch == "inkling2_loop" || arch == "inkling2") {
            // Only target runs have planes. Repeated runs extend the slot range.
            target_slots += uint32_t(engine_.shape_i("loop.count") - 1) *
                            uint32_t(engine_.shape_i("loop.end") - engine_.shape_i("loop.start"));
        }
        for (size_t slot = 0; slot < planes_.size(); ++slot)
            if (planes_[slot].layer >= target_slots) rows[slot] = 0;
        kvmem::PageQueryView query{query_rows_.data(),rows.data(),uint32_t(planes_.size()),uint32_t(query_tokens_),heads_,kv_heads_,dim_};
        query.attention_scale=attention_scale;
        auto scores=options_.scorer==kvmem::QueryScorer::PageSoftmax
            ? cuda_recall_->score(*statistics_,query,query_frame_,options_.aggregation)
            : kvmem::mean_query_cosine_scores(*statistics_,query,count,options_.aggregation);
        if (options_.graph_alpha)
            scores=kvmem::propagate_query_scores(scores,query_frame_,graph_,options_.graph_alpha);
        selector_->set_retrieval_scores(scores);
        const auto required=mandatory();
        const std::vector<uint32_t> small(required.begin(),required.end());
        const auto chosen=selector_->pick_topk_blocks(small);
        return {chosen.begin(),chosen.end()};
    }
    // Pressure can only retain current accepted resident pages. It never
    // imports a cached Query or reselects a cold historical page.
    std::vector<uint32_t> candidates(resident_.begin(),resident_.end()),base_required;
    for (auto id:mandatory())
        if (std::binary_search(resident_.begin(),resident_.end(),id)) base_required.push_back(uint32_t(id));
    const uint32_t budget_blocks=options_.budget/block_tokens;
    const auto required=kvmem::pressure_protected_blocks(candidates,base_required,budget_blocks,block_tokens,
        active_query_begin_,active_query_end_,output_phase_);
    std::vector<uint64_t> starts;
    for (auto id:resident_) starts.push_back(id*block_tokens);
    auto chosen=kvmem::pressure_selection(candidates,feedback_.pressure_scores(starts),required,budget_blocks);
    return {chosen.begin(),chosen.end()};
}
void KvmemMemory::before(int n) {
    require(stamp_.valid && !transaction_, "KVMem session is invalid or busy");
    require(n > 0 && engine_.pos_ == int64_t(stamp_.frontier) &&
            (uint32_t(n) <= options_.reserve ||
             (resident_.size() == versions_.size() && visible_ + uint64_t(n) <= uint64_t(capacity()))),
            "KVMem append must fit R or unused capacity of a full resident prefix");
    const uint64_t end = stamp_.frontier + uint64_t(n);
    require(end <= descriptor_.capabilities.max_position, "KVMem logical context is full");
    if (uint64_t(pages(end)) * descriptor_.layout.record_bytes > host_entitlement())
        throw kvmem::MemoryError(kvmem::MemoryErrorCode::BudgetExceeded, "KVMem history exceeds Host payload budget");
    if (visible_+uint64_t(n)>uint64_t(capacity())) {
        require(!replaying_,"Query replay exceeded its admitted fixed working set");
        exchange(select(false));
    }
    require(visible_ + uint64_t(n) <= uint64_t(capacity()), "KVMem selected view leaves insufficient append space");
}
uint64_t KvmemMemory::checkpoint_charge() const {
    return engine_.state_bytes();
}
uint64_t KvmemMemory::request_payload(uint64_t tokens) const {
    // A required Query rollback image must coexist with the entire admitted
    // KV archive and its atomic tail replacement. Optional history marks may
    // use only the remaining quota.
    return (uint64_t(pages(tokens)) + 1) * descriptor_.layout.record_bytes + checkpoint_charge();
}
void KvmemMemory::admit(uint64_t tokens) const {
    require(tokens <= descriptor_.capabilities.max_position, "KVMem request exceeds its logical context");
    // One extra tail record covers atomic replacement of a versioned Host copy.
    const auto state = checkpoint_charge();
    const auto resident = disk_limit() ? (uint64_t(pages(capacity())) + 1) * descriptor_.layout.record_bytes : 0;
    const auto payload = request_payload(tokens);
    if (state > host_limit() || resident > host_limit() - state || payload > payload_limit())
        throw kvmem::MemoryError(kvmem::MemoryErrorCode::BudgetExceeded,
                                 "KVMem request of " + std::to_string(tokens) + " tokens needs " +
                                 std::to_string(payload) + " payload bytes, over the " +
                                 std::to_string(payload_limit()) + " the Host tier holds");
}
void KvmemMemory::commit(int n, const float* keys, size_t stride, const float* query, const float* query_rows, size_t query_stride) {
    if (engine_.memory_window_) check_fault("accept");
    require(stamp_.valid && !transaction_ && engine_.pos_ == int64_t(stamp_.frontier) + n,
            "KVMem commit is not a complete evaluated prefix");
    const uint64_t first = stamp_.frontier, end = first + uint64_t(n);
    const uint32_t old_count = uint32_t(versions_.size()), count = pages(end);
    archive_.resize(count); versions_.resize(count, 0); host_versions_.resize(count, 0);
    statistics_->ensure_blocks(count);
    for (size_t layer = 0; layer < planes_.size(); ++layer) {
        uint64_t at = first;
        size_t group = 0;
        while (at < end) {
            const uint32_t take = uint32_t(std::min<uint64_t>(block_tokens - at % block_tokens, end - at));
            statistics_->write_layer_mean_sum(uint32_t(at), take, uint32_t(layer), keys + layer * stride + group * key_width_);
            at += take; ++group;
        }
    }
    if (query_capture_) {
        const int from = query_first(int64_t(first), n), to = query_last(int64_t(first), n);
        if (to > from) {
            require(query != nullptr, "KVMem query capture is missing");
            for (size_t i = 0; i < query_sum_.size(); ++i) query_sum_[i] += query[i];
            query_tokens_ += to - from;
            require(query_rows!=nullptr,"KVMem per-token Query rows are missing");
            const size_t rows=size_t(query_end_-query_begin_)*query_width_;
            if(!query_stride)query_stride=rows;
            require(query_stride>=rows,"KVMem Query staging stride is too short");
            query_rows_.resize(planes_.size()*rows);
            for(size_t layer=0;layer<planes_.size();++layer)
                std::memcpy(query_rows_.data()+layer*rows,query_rows+layer*query_stride,rows*sizeof(float));
        }
        if (passive_capture_kind_ != PassiveCaptureKind::None && end >= uint64_t(query_end_)) {
            if (passive_capture_kind_ == PassiveCaptureKind::UserTask) save_user_query_from_current();
            else if (passive_capture_kind_ == PassiveCaptureKind::ToolTail) save_tool_tail_from_current();
            else if (passive_capture_kind_ == PassiveCaptureKind::FallbackUserAnchor) save_fallback_user_anchor_single();
            else if (passive_capture_kind_ == PassiveCaptureKind::FallbackUserAnchorHead) save_fallback_user_anchor_head();
            else if (passive_capture_kind_ == PassiveCaptureKind::FallbackUserAnchorTail) save_fallback_user_anchor_tail();
            passive_capture_kind_ = PassiveCaptureKind::None;
            query_capture_ = false;
            query_begin_ = query_end_ = -1;
            query_tokens_ = 0;
            query_rows_.clear();
            std::fill(query_sum_.begin(), query_sum_.end(), 0.f);
        }
    }
    graph_=kvmem::prepare_graph_accept(graph_,first,end,accepted_attention_,256u<<20);
    accepted_attention_.clear();
    selector_->register_append(uint32_t(n));
    for (uint32_t id = uint32_t(first / block_tokens); id < count; ++id) ++versions_[id];
    for (uint32_t id = old_count; id < count; ++id) {
        resident_.push_back(id);
        selector_->set_block_gpu_slot(id, int32_t(resident_.size() - 1));
    }
    visible_ += uint64_t(n);
    clear_incomplete_idx_pool();
    stamp_.frontier = end;
    ++stamp_.history_revision; ++stamp_.view_version; ++stamp_.execution_history;
}

void KvmemMemory::clear_incomplete_idx_pool() {
    for (const auto& plane : planes_) {
        if (!plane.idx_pool || plane.idx_block <= 1) continue;
        const uint64_t rem = visible_ % plane.idx_block;
        if (rem == 0) continue;
        const uint64_t block_idx = visible_ / plane.idx_block;
        if ((block_idx + 1) * uint64_t(plane.idx_block) > uint64_t(capacity())) continue;
        const size_t bytes = size_t(plane.idx_dim) * sizeof(float);
        ck(cudaMemsetAsync(plane.idx_pool + block_idx * size_t(plane.idx_dim), 0, bytes, cs(engine_.st_)),
           "KVMem clear incomplete idx_pool");
    }
}

void KvmemMemory::save_view(uint8_t* dst) {
    for (size_t p=0;p<payload_.size();++p) {
        const size_t bytes=size_t(visible_)*descriptor_.layout.planes[p].token_stride;
        if (bytes) ck(cudaMemcpyAsync(dst,payload_[p],bytes,cudaMemcpyDeviceToHost,cs(engine_.st_)),"KVMem spill");
        dst+=bytes;
    }
    ck(cudaStreamSynchronize(cs(engine_.st_)), "KVMem spill");
    view_download_dma.fetch_add(visible_*descriptor_.layout.record_bytes/block_tokens,std::memory_order_relaxed);
}
void KvmemMemory::restore_view(const uint8_t* src, uint64_t first, uint64_t rows) {
    if (!rows) return;
    for (size_t p=0;p<payload_.size();++p) {
        const size_t bytes=size_t(rows)*descriptor_.layout.planes[p].token_stride;
        if (bytes) ck(cudaMemcpyAsync(payload_[p]+first*descriptor_.layout.planes[p].token_stride,src,bytes,cudaMemcpyHostToDevice,cs(engine_.st_)),"KVMem restore");
        src+=bytes;
    }
    ck(cudaStreamSynchronize(cs(engine_.st_)), "KVMem restore");
    view_upload_dma.fetch_add(rows*descriptor_.layout.record_bytes/block_tokens,std::memory_order_relaxed);
    restored_bytes_ += rows * descriptor_.layout.record_bytes / block_tokens;
}
void KvmemMemory::compact_view(const std::vector<KvmemRowMove>& moves) {
    if (moves.empty() || payload_.empty()) return;
    const size_t n_planes = payload_.size();
    if (n_planes > compact_planes_cap_) {
        void* pdev = nullptr;
        void* sdev = nullptr;
        ck(cudaMalloc(&pdev, n_planes * sizeof(uint8_t*)), "KVMem compact planes");
        compact_planes_dev_.reset(pdev);
        ck(cudaMalloc(&sdev, n_planes * sizeof(size_t)), "KVMem compact strides");
        compact_strides_dev_.reset(sdev);
        compact_planes_cap_ = n_planes;
        compact_planes_dirty_ = true;
    }
    std::vector<size_t> strides;
    if (compact_planes_dirty_) {
        strides.resize(n_planes);
        for (size_t p = 0; p < n_planes; ++p)
            strides[p] = size_t(descriptor_.layout.planes[p].token_stride);
        ck(cudaMemcpyAsync(compact_planes_dev_.get(), payload_.data(), n_planes * sizeof(uint8_t*),
                           cudaMemcpyHostToDevice, cs(engine_.st_)), "KVMem compact planes");
        ck(cudaMemcpyAsync(compact_strides_dev_.get(), strides.data(), n_planes * sizeof(size_t),
                           cudaMemcpyHostToDevice, cs(engine_.st_)), "KVMem compact strides");
        compact_planes_dirty_ = false;
    }
    if (moves.size() > compact_moves_cap_) {
        const size_t cap = std::max<size_t>(moves.size(), compact_moves_cap_ ? compact_moves_cap_ * 2 : 64);
        void* mdev = nullptr;
        ck(cudaMalloc(&mdev, cap * sizeof(KvmemRowMove)), "KVMem compact moves");
        compact_moves_dev_.reset(mdev);
        compact_moves_cap_ = cap;
    }
    ck(cudaMemcpyAsync(compact_moves_dev_.get(), moves.data(), moves.size() * sizeof(KvmemRowMove),
                       cudaMemcpyHostToDevice, cs(engine_.st_)), "KVMem compact moves");
    kvmem_compact_planes(static_cast<uint8_t* const*>(compact_planes_dev_.get()),
                         static_cast<const size_t*>(compact_strides_dev_.get()), int(n_planes),
                         static_cast<const KvmemRowMove*>(compact_moves_dev_.get()), int(moves.size()), engine_.st_);
    ck(cudaGetLastError(), "KVMem compact launch");
    ck(cudaStreamSynchronize(cs(engine_.st_)), "KVMem compact");
}
void KvmemMemory::copy_to_record(uint32_t id, kvmem::HostKvRecord& record, const uint8_t* src, uint64_t rows, uint64_t first) {
    uint64_t at = 0;
    for (const auto resident : resident_) { if (resident == id) break; at += block(uint32_t(resident)).valid_tokens; }
    const auto b = block(id);
    require(at >= first && at + b.valid_tokens <= first + rows, "KVMem spill source is outside the staged slice");
    at -= first;
    uint8_t* dst = record.writable_data();
    std::memset(dst, 0, record.size());
    size_t offset=0;
    for (const auto& plane:descriptor_.layout.planes) {
        const size_t row=size_t(plane.token_stride);
        std::memcpy(dst+plane.offset,src+offset+at*row,size_t(b.valid_tokens)*row);
        offset+=size_t(rows)*row;
    }
    record.seal();
}
void KvmemMemory::archive_resident() {
    uint64_t missing = 0;
    for (auto id : resident_) if (host_versions_[size_t(id)] != versions_[size_t(id)]) missing += descriptor_.layout.record_bytes;
    if (!missing) return;
    // Checkpoints need no simultaneous full-view copy. Reuse a bounded pinned
    // slice so a long resident prefix does not evict hundreds of MiB of model
    // pages from RAM. Actual view exchanges still stage their complete view.
    constexpr uint64_t chunk_rows = 4096;
    ensure_staging(std::min(visible_,chunk_rows),0);
    if (options_.verify) std::fprintf(stderr, "KVMEM_POLY archive frontier=%llu missing_bytes=%llu rows=%llu\n",
        (unsigned long long)stamp_.frontier, (unsigned long long)missing, (unsigned long long)visible_);
    const auto writes = io_stats().written_bytes;
    auto reserved = storage_->reserve(missing);
    // Reserving RAM can synchronously demote sealed records. Inject only after
    // the write completed, while the old Host sources and GPU view are intact.
    if (io_stats().written_bytes > writes) check_fault("disk_write");
    std::vector<std::pair<uint32_t, kvmem::HostKvRecord>> fresh;
    for (auto id : resident_)
        if (host_versions_[size_t(id)] != versions_[size_t(id)])
            fresh.emplace_back(uint32_t(id), reserved.allocate(size_t(descriptor_.layout.record_bytes)));
    // Checkpoint archiving needs only dirty blocks. Coalesce adjacent compact
    // rows, especially the one-page query tail, rather than downloading the
    // entire selected view again. Transfer packing still uses save_view().
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    uint64_t at = 0;
    for (auto id : resident_) {
        const auto b = block(uint32_t(id));
        if (host_versions_[size_t(id)] != versions_[size_t(id)]) {
            if (!ranges.empty() && ranges.back().first + ranges.back().second == at)
                ranges.back().second += b.valid_tokens;
            else ranges.emplace_back(at, b.valid_tokens);
        }
        at += b.valid_tokens;
    }
    size_t next = 0;
    for (uint64_t first=0;first<visible_;first+=chunk_rows) {
        const uint64_t rows=std::min(chunk_rows,visible_-first);
        const auto dirty=std::find_if(ranges.begin(),ranges.end(),[&](const auto& range) {
            return range.first<first+rows && range.first+range.second>first;
        });
        if(dirty==ranges.end())continue;
        auto* dst=out_;
        for(size_t p=0;p<payload_.size();++p) {
            const size_t row=descriptor_.layout.planes[p].token_stride;
            for(auto range=dirty;range!=ranges.end() && range->first<first+rows;++range) {
                const uint64_t begin=std::max(first,range->first),end=std::min(first+rows,range->first+range->second);
                ck(cudaMemcpyAsync(dst+(begin-first)*row,payload_[p]+begin*row,(end-begin)*row,
                    cudaMemcpyDeviceToHost,cs(engine_.st_)),"KVMem dirty archive");
                archive_dma.fetch_add((end-begin)*row,std::memory_order_relaxed);
            }
            dst+=size_t(rows)*row;
        }
        ck(cudaStreamSynchronize(cs(engine_.st_)), "KVMem dirty archive");
        for(auto range=dirty;range!=ranges.end() && range->first<first+rows;++range)
            captured_bytes_+=(std::min(first+rows,range->first+range->second)-std::max(first,range->first))*descriptor_.layout.record_bytes/block_tokens;
        // Native compact pages have block_tokens rows except the final partial page;
        // the slice boundary therefore never divides a record.
        for(size_t slot=size_t(first/block_tokens);slot<resident_.size() && slot*block_tokens<first+rows;++slot) {
            const auto id=resident_[slot];
            if(host_versions_[size_t(id)]==versions_[size_t(id)])continue;
            require(next<fresh.size() && fresh[next].first==id,"KVMem archive slice order changed");
            auto& item=fresh[next++];
            copy_to_record(item.first,item.second,out_,rows,first);
        }
    }
    require(next==fresh.size(),"KVMem archive omitted a dirty record");
    for(auto& item:fresh) {
        archive_[item.first] = std::move(item.second);
        if(item.first<origins_.size()) origins_[item.first].reset();
        host_versions_[item.first] = versions_[item.first];
    }
}

uint64_t KvmemMemory::archive_pending_bytes() const {
    uint64_t bytes = 0;
    for (auto id : resident_) if (host_versions_[size_t(id)] != versions_[size_t(id)])
        bytes += descriptor_.layout.record_bytes;
    return bytes;
}
uint64_t KvmemMemory::active_host_bytes() const {
    uint64_t bytes = 0;
    for (const auto& record : archive_) bytes += record.size();
    return bytes;
}
uint64_t KvmemMemory::host_entitlement() const {
    if (options_.sessions == 1) return payload_limit();
    const uint64_t own = active_host_bytes(), total = payload_bytes();
    require(own <= total, "KVMem active payload exceeds its shared Host charge");
    return payload_limit() - (total - own);
}

class KvmemTransfer final : public kvmem::MemoryTransfer {
    static constexpr uint64_t kSpillChunkRows = 4096;
    struct SpillItem {
        size_t staged_index;
        uint64_t gpu_row;
        uint64_t out_row;
        uint32_t rows;
    };
public:
    KvmemTransfer(KvmemMemory& owner, const kvmem::WorkingSetPlan& plan) : owner_(owner), plan_(plan) {
        require(!owner.transaction_ && owner.stamp_ == plan.expected, "KVMem transfer has a stale owner");
        const size_t row_bytes = owner.descriptor_.layout.record_bytes / owner.block_tokens;
        const size_t aligned_slice = std::max<size_t>(owner.block_tokens, (owner.restore_slice_bytes_ / row_bytes) / owner.block_tokens * owner.block_tokens);
        max_rows_ = std::min<size_t>(size_t(owner.capacity()), aligned_slice);
        uint64_t at = 0;
        for (auto id : owner.resident_) {
            old_.emplace(id,at);
            at += owner.block(uint32_t(id)).valid_tokens;
        }
        const auto writes = owner.io_stats().written_bytes;
        auto reservation = owner.storage_->reserve(uint64_t(plan.spill.size()) * owner.descriptor_.layout.record_bytes);
        if (owner.io_stats().written_bytes > writes) owner.check_fault("disk_write");
        for (const auto& b : plan.spill) staged_.emplace_back(uint32_t(b.id), reservation.allocate(size_t(owner.descriptor_.layout.record_bytes)));
        for (const auto& b : plan.restore) {
            require(b.id < owner.archive_.size() && owner.host_versions_[size_t(b.id)] == b.content_version,
                    "KVMem restore has no current Host source");
            leases_.emplace(b.id, owner.archive_[size_t(b.id)].lease());
        }
        const char* d2d_env = std::getenv("KVMEM_POLY_INPLACE_D2D");
        bool can_d2d = !owner.options_.verify && plan_.restore.empty() &&
                       !(d2d_env && std::atoi(d2d_env) == 0);
        if (can_d2d) {
            uint64_t prev_src_end = 0;
            uint64_t prev_dst_end = 0;
            bool have_prev = false;
            for (const auto& chosen : plan_.next.blocks) {
                const auto it = old_.find(chosen.block.id);
                if (it == old_.end() || chosen.compact_start > it->second ||
                    (have_prev && (it->second < prev_src_end || chosen.compact_start < prev_dst_end))) {
                    can_d2d = false;
                    break;
                }
                prev_src_end = it->second + chosen.block.valid_tokens;
                prev_dst_end = chosen.compact_start + chosen.block.valid_tokens;
                have_prev = true;
            }
        }
        if (can_d2d) {
            in_place_d2d_ = true;
            for (const auto& chosen : plan_.next.blocks) {
                const uint64_t src = old_.at(chosen.block.id);
                const uint64_t dst = chosen.compact_start;
                const uint32_t rows = chosen.block.valid_tokens;
                if (src == dst || !rows) continue;
                if (!d2d_moves_.empty() &&
                    uint64_t(d2d_moves_.back().src_row) + d2d_moves_.back().rows == src &&
                    uint64_t(d2d_moves_.back().dst_row) + d2d_moves_.back().rows == dst) {
                    d2d_moves_.back().rows += rows;
                } else {
                    d2d_moves_.push_back({uint32_t(src), uint32_t(dst), rows});
                }
            }
            spill_items_.reserve(plan_.spill.size());
            for (size_t i = 0; i < plan_.spill.size(); ++i) {
                const auto& b = plan_.spill[i];
                const auto it = old_.find(b.id);
                require(it != old_.end(), "KVMem spill block is not resident");
                spill_items_.push_back({i, it->second, 0, b.valid_tokens});
                spill_rows_ += b.valid_tokens;
            }
            std::sort(spill_items_.begin(), spill_items_.end(),
                      [](const SpillItem& a, const SpillItem& b) { return a.gpu_row < b.gpu_row; });
            owner.ensure_staging(std::min<uint64_t>(spill_rows_, kSpillChunkRows), 0);
        } else {
            owner.ensure_staging(owner.visible_, std::min(max_rows_, plan.next.visible_tokens));
        }
        owner.check_fault("prepare");
        // Stable VMM addresses remain engine-owned. Commit the physical
        // entitlement before starting any transfer, including future R rows.
        owner.engine_.cover(owner.capacity());
        owner.transaction_ = true;
    }
    ~KvmemTransfer() override { if (!finished_) abort(); }
    void start_spill() override {
        require(phase_ == 0 && !finished_, "KVMem spill started outside the prepared phase");
        if (in_place_d2d_) {
            size_t idx = 0;
            while (idx < spill_items_.size()) {
                size_t end_idx = idx;
                uint64_t chunk_rows = 0;
                while (end_idx < spill_items_.size() &&
                       (chunk_rows == 0 || chunk_rows + spill_items_[end_idx].rows <= kSpillChunkRows)) {
                    spill_items_[end_idx].out_row = chunk_rows;
                    chunk_rows += spill_items_[end_idx].rows;
                    ++end_idx;
                }
                struct Span { uint64_t gpu_row, out_row, rows; };
                std::vector<Span> spans;
                for (size_t k = idx; k < end_idx; ++k) {
                    const auto& it = spill_items_[k];
                    if (!spans.empty() &&
                        spans.back().gpu_row + spans.back().rows == it.gpu_row &&
                        spans.back().out_row + spans.back().rows == it.out_row) {
                        spans.back().rows += it.rows;
                    } else {
                        spans.push_back({it.gpu_row, it.out_row, it.rows});
                    }
                }
                auto* dst = owner_.out_;
                for (size_t p = 0; p < owner_.payload_.size(); ++p) {
                    const size_t row = size_t(owner_.descriptor_.layout.planes[p].token_stride);
                    for (const auto& sp : spans) {
                        ck(cudaMemcpyAsync(dst + sp.out_row * row, owner_.payload_[p] + sp.gpu_row * row,
                                           size_t(sp.rows) * row, cudaMemcpyDeviceToHost, cs(owner_.engine_.st_)),
                           "KVMem spill");
                    }
                    dst += size_t(chunk_rows) * row;
                }
                ck(cudaStreamSynchronize(cs(owner_.engine_.st_)), "KVMem spill");
                view_download_dma.fetch_add(chunk_rows * owner_.descriptor_.layout.record_bytes / owner_.block_tokens,
                                            std::memory_order_relaxed);
                for (size_t k = idx; k < end_idx; ++k) {
                    const auto& it = spill_items_[k];
                    auto& record = staged_[it.staged_index].second;
                    uint8_t* rec_dst = record.writable_data();
                    std::memset(rec_dst, 0, record.size());
                    size_t offset = 0;
                    for (const auto& plane : owner_.descriptor_.layout.planes) {
                        const size_t row = size_t(plane.token_stride);
                        std::memcpy(rec_dst + plane.offset, owner_.out_ + offset + it.out_row * row,
                                    size_t(it.rows) * row);
                        offset += size_t(chunk_rows) * row;
                    }
                    record.seal();
                }
                idx = end_idx;
            }
        } else {
            owner_.save_view(owner_.out_);
            for (auto& item : staged_) owner_.copy_to_record(item.first, item.second, owner_.out_, owner_.visible_);
        }
        owner_.check_fault("spill");
        phase_ = 1;
    }
    kvmem::TransferPoll poll() override {
        if (phase_ == 2) {
            if (!read_.ready()) return {kvmem::TransferStatus::Pending,{}};
            read_.wait(); // Surface read errors before writing this slice to the GPU.
            upload_slice();
            if (first_ < plan_.next.visible_tokens) {
                queue_slice();
                return {kvmem::TransferStatus::Pending,{}};
            }
            phase_ = 3;
        }
        return {phase_ ? kvmem::TransferStatus::Complete : kvmem::TransferStatus::Pending, {}};
    }
    void start_restore() override {
        require(phase_ == 1 && !finished_, "KVMem restore started before spill completed");
        if (in_place_d2d_) {
            require(owner_.stamp_ == plan_.expected, "KVMem restore belongs to a stale session");
            for (auto& item : staged_) {
                owner_.archive_[item.first] = std::move(item.second);
                if (item.first < owner_.origins_.size()) owner_.origins_[item.first].reset();
                owner_.host_versions_[item.first] = owner_.versions_[item.first];
            }
            staged_.clear();
            destructive_ = true;
            owner_.compact_view(d2d_moves_);
            owner_.check_fault("restore");
            phase_ = 3;
            return;
        }
        if (owner_.io_queue_) {
            queue_slice();
            phase_ = 2;
        } else {
            do {
                fill_restore();
                upload_slice();
            } while (first_ < plan_.next.visible_tokens);
            phase_ = 3;
        }
    }
    uint64_t slice_rows() const {
        return std::min(max_rows_,plan_.next.visible_tokens-first_);
    }
    void queue_slice() {
        const uint64_t bytes = std::max<uint64_t>(1,owner_.out_bytes_ + owner_.in_bytes_);
        read_ = owner_.io_queue_->submit(bytes,[this] { fill_restore(); });
        require(bool(read_),"KVMem cold-read queue exceeded its bounded capacity");
    }
    void fill_restore() {
        const auto rows = slice_rows();
        for (const auto& chosen : plan_.next.blocks) {
            const auto& b = chosen.block;
            const uint64_t begin = std::max<uint64_t>(first_,chosen.compact_start);
            const uint64_t end = std::min<uint64_t>(first_+rows,chosen.compact_start+b.valid_tokens);
            if (begin >= end) continue;
            const uint64_t block_row = begin-chosen.compact_start;
            size_t offset=0;
            for (size_t p = 0; p < owner_.descriptor_.layout.planes.size(); ++p) {
                const auto& plane=owner_.descriptor_.layout.planes[p];
                const size_t row=plane.token_stride;
                auto* dst = owner_.in_ + offset*rows + (begin-first_)*row;
                const auto found = old_.find(b.id);
                if (found != old_.end())
                    std::memcpy(dst, owner_.out_ + offset*owner_.visible_ + (found->second+block_row)*row, size_t(end-begin)*row);
                else {
                    if (!leases_.at(b.id).data()) owner_.check_fault("disk_read");
                    leases_.at(b.id).read(size_t(plane.offset)+block_row*row,dst,size_t(end-begin)*row);
                }
                offset+=row;
            }
        }
    }
    void upload_slice() {
        require(owner_.stamp_ == plan_.expected, "KVMem restore belongs to a stale session");
        // Publish current Host sources before any destructive device writes.
        for (auto& item : staged_) {
            owner_.archive_[item.first] = std::move(item.second);
            owner_.host_versions_[item.first] = owner_.versions_[item.first];
        }
        staged_.clear();
        destructive_ = true;
        const auto rows = slice_rows();
        owner_.restore_view(owner_.in_,first_,rows);
        if (owner_.options_.verify && rows) {
            const uint8_t* expected = owner_.in_;
            std::vector<uint8_t> plane_copy;
            for (size_t p = 0; p < owner_.payload_.size(); ++p) {
                const size_t stride = owner_.descriptor_.layout.planes[p].token_stride;
                plane_copy.resize(rows*stride);
                ck(cudaMemcpy(plane_copy.data(),owner_.payload_[p]+first_*stride,plane_copy.size(),
                              cudaMemcpyDeviceToHost),"KVMem restore verification");
                require(std::memcmp(expected,plane_copy.data(),plane_copy.size())==0,
                        "KVMem restored native bytes differ");
                view_download_dma.fetch_add(plane_copy.size(),std::memory_order_relaxed);
                expected += plane_copy.size();
            }
        }
        first_ += rows;
        owner_.check_fault("restore");
    }
    void publish(const kvmem::ExecutionView& view) override {
        require(phase_ == 3 && !finished_, "KVMem view published before restore completed");
        require(owner_.stamp_ == plan_.expected, "KVMem completion belongs to a stale session");
        owner_.check_fault("publish");
        require(view.stamp == plan_.next.stamp, "KVMem publish stamp differs from prepared plan");
        for (auto id : owner_.resident_) {
            owner_.selector_->set_block_gpu_slot(uint32_t(id), -1);
            owner_.selector_->set_block_tier(uint32_t(id), kvmem::KvTier::CPU, int32_t(id));
        }
        owner_.resident_.clear();
        for (const auto& b : view.blocks) owner_.resident_.push_back(b.block.id);
        owner_.visible_ = view.visible_tokens;
        owner_.clear_incomplete_idx_pool();
        owner_.stamp_ = view.stamp;
        std::vector<uint32_t> ids(owner_.resident_.begin(), owner_.resident_.end());
        for (size_t slot = 0; slot < ids.size(); ++slot) {
            owner_.selector_->set_block_tier(ids[slot], kvmem::KvTier::GPU);
            owner_.selector_->set_block_gpu_slot(ids[slot], int32_t(slot));
        }
        require(owner_.selector_->commit_resident_selection(ids), "KVMem selector rejected the published view");
        ++owner_.transfers_;
        owner_.transaction_ = false;
        finished_ = true;
        leases_.clear();
        owner_.trace("publish");
    }
    kvmem::AbortResult abort() noexcept override {
        if (finished_) return destructive_ ? kvmem::AbortResult::SessionInvalidated : kvmem::AbortResult::PreviousViewPreserved;
        if (read_) { read_.cancel(); try { read_.wait(); } catch (...) {} }
        const bool drained = cudaStreamSynchronize(cs(owner_.engine_.st_)) == cudaSuccess;
        leases_.clear(); staged_.clear();
        owner_.transaction_ = false;
        finished_ = true;
        if (destructive_ || !drained) { owner_.invalidate(); return kvmem::AbortResult::SessionInvalidated; }
        return kvmem::AbortResult::PreviousViewPreserved;
    }
private:
    KvmemMemory& owner_;
    kvmem::WorkingSetPlan plan_;
    std::vector<std::pair<uint32_t, kvmem::HostKvRecord>> staged_;
    std::unordered_map<uint64_t, kvmem::HostKvLease> leases_;
    std::unordered_map<uint64_t,uint64_t> old_;
    uint64_t max_rows_=0, first_=0;
    kvmem::StorageTicket read_;
    bool destructive_ = false, finished_ = false;
    bool in_place_d2d_ = false;
    uint64_t spill_rows_ = 0;
    std::vector<SpillItem> spill_items_;
    std::vector<KvmemRowMove> d2d_moves_;
    int phase_ = 0;
};

std::unique_ptr<kvmem::MemoryTransfer> KvmemMemory::prepare(const kvmem::WorkingSetPlan& plan) {
    require(!engine_.memory_window_ && !engine_.memory_drafting_, "cannot exchange a provisional KVMem window");
    require(plan.budget.selected_tokens == (restoring_view_?uint64_t(capacity()):options_.budget) &&
            plan.budget.reserve_tokens == (restoring_view_?0:options_.reserve) &&
            plan.budget.device_tokens == uint64_t(capacity()) && plan.budget.host_payload_bytes == host_entitlement(),
            "KVMem transfer budget differs from the bound backend");
    std::vector<uint64_t> chosen;
    for (const auto& b : plan.next.blocks) chosen.push_back(b.block.id);
    const auto checked = kvmem::plan_working_set(descriptor_, snapshot(), chosen, plan.mandatory, plan.budget);
    require(plan.expected == checked.expected && plan.next.stamp == checked.next.stamp &&
            plan.next.visible_tokens == checked.next.visible_tokens && plan.evict == checked.evict &&
            plan.spill == checked.spill && plan.restore == checked.restore &&
            plan.device_tokens_required == checked.device_tokens_required &&
            plan.host_payload_bytes_required == checked.host_payload_bytes_required,
            "KVMem transfer differs from the validated native plan");
    for (size_t i = 0; i < checked.next.blocks.size(); ++i)
        require(plan.next.blocks[i].block == checked.next.blocks[i].block &&
                plan.next.blocks[i].compact_start == checked.next.blocks[i].compact_start,
                "KVMem transfer has an invalid compact mapping");
    require(plan.device_tokens_required <= uint64_t(capacity()), "KVMem plan exceeds native allocation");
    return std::make_unique<KvmemTransfer>(*this, plan);
}
void KvmemMemory::exchange(const std::vector<uint64_t>& selected) {
    if (selected == resident_) return;
    kvmem::MemorySession session(shared_from_this());
    session.prepare(stamp_, selected, mandatory(),
        {restoring_view_?uint64_t(capacity()):options_.budget, restoring_view_?0:options_.reserve,
         uint64_t(capacity()), host_entitlement()});
    while (session.advance() != kvmem::MemoryPhase::Ready) {}
    session.publish();
}
int KvmemMemory::query_first(int64_t first, int n) const {
    return int(std::clamp<int64_t>(query_begin_ - first, 0, n));
}
int KvmemMemory::query_last(int64_t first, int n) const {
    return int(std::clamp<int64_t>(query_end_ - first, 0, n));
}
void KvmemMemory::begin_query(int64_t first, int64_t last) {
    require(first >= int64_t(stamp_.frontier) && last > first && last <= engine_.max_context() &&
            uint64_t(last-first)<=options_.query_max_tokens, "invalid KVMem query boundary");
    passive_capture_kind_ = PassiveCaptureKind::None;
    query_begin_ = first; query_end_ = last;
    query_base_stamp_ = stamp_;
    query_capture_ = true; query_frozen_ = false; query_tokens_ = 0;
    std::fill(query_sum_.begin(), query_sum_.end(), 0.f);
    query_frame_=kvmem::query_score_frame(stamp_.frontier,block_tokens,options_.budget/block_tokens,
        options_.sink/block_tokens,options_.recent/block_tokens,{});
    std::fprintf(stderr,"KVMEM_QUERY query_begin=%lld query_end=%lld prefix=%llu scorer=%s\n",
        (long long)first,(long long)last,(unsigned long long)stamp_.frontier,kvmem::query_scorer_name(options_.scorer));
}
void KvmemMemory::begin_passive_query_capture(int64_t first, int64_t last, PassiveCaptureKind kind) {
    require(kind != PassiveCaptureKind::None, "invalid passive capture kind");
    require(first >= int64_t(stamp_.frontier) && last > first && last <= engine_.max_context() &&
            uint64_t(last - first) <= options_.query_max_tokens, "invalid passive KVMem query boundary");
    passive_capture_kind_ = kind;
    query_begin_ = first;
    query_end_ = last;
    query_capture_ = true;
    query_frozen_ = false;
    query_tokens_ = 0;
    query_rows_.clear();
    std::fill(query_sum_.begin(), query_sum_.end(), 0.f);
}
void KvmemMemory::record_output_q(int accepted, const float* data, int window_stride, int active_layers) {
    if (!tool_refresh_.captures_output_q() || !data || accepted <= 0 || window_stride <= 0 || active_layers <= 0) return;
    const uint32_t layers = uint32_t(std::min<size_t>(size_t(active_layers), planes_.size()));
    const uint32_t max_rows = std::max<uint32_t>(1u, tool_refresh_.output_ring_max_rows);
    output_q_layers_ = layers;
    for (uint32_t row : capture_samples_) {
        if (row >= uint32_t(accepted) || row >= uint32_t(window_stride)) continue;
        auto sample = std::make_shared<std::vector<float>>(size_t(layers) * query_width_);
        for (uint32_t l = 0; l < layers; ++l) {
            const float* src = data + (size_t(l) * size_t(window_stride) + size_t(row)) * query_width_;
            std::memcpy(sample->data() + size_t(l) * query_width_, src, size_t(query_width_) * sizeof(float));
        }
        output_q_ring_.push_back(std::move(sample));
        if (output_q_ring_.size() > max_rows) {
            output_q_ring_.erase(output_q_ring_.begin(), output_q_ring_.begin() + std::ptrdiff_t(output_q_ring_.size() - max_rows));
        }
    }
}
kvmem::ToolRefreshTriggerDecision KvmemMemory::plan_tool_refresh(
    uint64_t projected_frontier, uint64_t new_input_tokens, bool will_be_complete_prefix) const noexcept {
    kvmem::ToolRefreshTriggerInput in;
    in.has_query = false;
    in.complete_prefix = will_be_complete_prefix;
    in.frontier = projected_frontier;
    in.last_recall_frontier = last_recall_frontier_;
    in.new_input_tokens = new_input_tokens;
    in.skipped_turns = skipped_tool_turns_;
    return kvmem::should_trigger_tool_refresh(tool_refresh_, in);
}
KvmemMemory::ToolRefreshReport KvmemMemory::refresh_for_tool_turn(uint64_t new_input_tokens) {
    ToolRefreshReport report;
    const auto t0 = std::chrono::steady_clock::now();
    const auto finish_ms = [&]() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    const auto decision = plan_tool_refresh(stamp_.frontier, new_input_tokens, complete_prefix());
    if (!decision.trigger) {
        report.reason = decision.reason;
        report.ms = finish_ms();
        return report;
    }
    const auto frame = kvmem::query_score_frame(
        stamp_.frontier, block_tokens, options_.budget / block_tokens,
        options_.sink / block_tokens, options_.recent / block_tokens, {});
    const size_t page_count = frame.starts.size();
    if (page_count == 0) {
        report.reason = "empty_frame";
        report.ms = finish_ms();
        return report;
    }

    std::vector<double> tool_scores, user_scores, asst_scores;
    uint32_t tool_rows = 0, user_rows = 0, asst_rows = 0;

    if (tool_tail_query_ && tool_tail_query_->rows > 0) {
        tool_rows = tool_tail_query_->rows;
        tool_scores = score_query_tensor(*tool_tail_query_, frame);
    }
    if (user_anchor_state_.has_primary()) {
        user_rows = user_anchor_state_.primary_rows();
        auto primary_scores = score_query_tensor(*user_anchor_state_.primary, frame);
        if (!user_anchor_state_.candidates.empty()) {
            std::vector<std::vector<double>> cand_scores;
            std::vector<kvmem::UserAnchorCandidateMeta> cand_metas;
            cand_scores.reserve(user_anchor_state_.candidates.size());
            cand_metas.reserve(user_anchor_state_.candidates.size());
            for (const auto& c : user_anchor_state_.candidates) {
                if (c.query && c.query->rows > 0) {
                    cand_scores.push_back(score_query_tensor(*c.query, frame));
                } else {
                    cand_scores.emplace_back(page_count, 0.0);
                }
                cand_metas.push_back(c.meta);
            }
            auto eval = kvmem::evaluate_user_anchor_candidates(
                page_count, frame.score_mask, tool_scores, primary_scores, cand_scores, cand_metas, tool_refresh_);
            user_scores = std::move(eval.blended_user_scores);
            for (size_t j = 0; j < user_anchor_state_.candidates.size() && j < cand_metas.size(); ++j) {
                user_anchor_state_.candidates[j].meta = cand_metas[j];
            }
            if (eval.evaluated) {
                ++user_anchor_state_.primary_meta.eval_count;
                if (eval.promote_idx >= 0 && size_t(eval.promote_idx) < user_anchor_state_.candidates.size()) {
                    const double align_c = size_t(eval.promote_idx) < eval.align_candidates.size()
                        ? eval.align_candidates[size_t(eval.promote_idx)] : 0.0;
                    auto promoted = std::move(user_anchor_state_.candidates[size_t(eval.promote_idx)]);
                    user_anchor_state_.candidates.erase(user_anchor_state_.candidates.begin() + eval.promote_idx);
                    reset_candidate_eval_streaks(user_anchor_state_.candidates);
                    user_anchor_state_.primary = std::move(promoted.query);
                    user_anchor_state_.primary_meta.source_tokens = promoted.meta.source_tokens;
                    user_anchor_state_.primary_meta.rows = user_anchor_state_.primary_rows();
                    user_anchor_state_.primary_meta.eval_count = std::max<uint32_t>(1u, promoted.meta.eval_count);
                    user_anchor_state_.primary_meta.created_frontier = promoted.meta.created_frontier;
                    user_anchor_state_.primary_meta.from_fallback = false;
                    std::fprintf(stderr,
                        "KVMEM_USER_ANCHOR action=promote reason=candidate_wins source=tool_refresh "
                        "primary_rows=%u align_p=%.4f align_c=%.4f wins=%u candidates=%zu\n",
                        user_anchor_state_.primary_rows(), eval.align_primary, align_c,
                        promoted.meta.win_streak, user_anchor_state_.candidates.size());
                } else {
                    std::vector<uint32_t> remove_indices;
                    if (eval.fold_idx >= 0 && size_t(eval.fold_idx) < user_anchor_state_.candidates.size()) {
                        const auto& fc = user_anchor_state_.candidates[size_t(eval.fold_idx)];
                        const auto& pq = user_anchor_state_.primary;
                        if (fc.query && fc.query->rows > 0 && pq && pq->rows > 0 &&
                            fc.query->layers == pq->layers && fc.query->width == pq->width) {
                            const uint32_t max_rows = std::max<uint32_t>(1u, tool_refresh_.user_max_tokens);
                            const uint32_t add_target = std::min(fc.query->rows, std::max<uint32_t>(1u, max_rows / 4u));
                            const uint32_t keep_target = std::min(pq->rows, max_rows > add_target ? max_rows - add_target : 0u);
                            const auto keep_idx = kvmem::subsample_row_indices(pq->rows, keep_target);
                            const auto add_idx = kvmem::subsample_row_indices(fc.query->rows, add_target);
                            if (!add_idx.empty()) {
                                auto folded = std::make_shared<StoredQueryTensor>();
                                folded->layers = pq->layers;
                                folded->rows = uint32_t(keep_idx.size() + add_idx.size());
                                folded->width = pq->width;
                                folded->data = kvmem::concat_layer_query_rows(
                                    pq->layers, pq->width,
                                    pq->data.data(), pq->rows, keep_idx,
                                    fc.query->data.data(), fc.query->rows, add_idx);
                                user_anchor_state_.primary = std::move(folded);
                                user_anchor_state_.primary_meta.rows = user_anchor_state_.primary_rows();
                                const double align_c = size_t(eval.fold_idx) < eval.align_candidates.size()
                                    ? eval.align_candidates[size_t(eval.fold_idx)] : 0.0;
                                std::fprintf(stderr,
                                    "KVMEM_USER_ANCHOR action=fold reason=candidate_tie_fold source=tool_refresh "
                                    "kept_rows=%u added_rows=%u saved_rows=%u align_p=%.4f align_c=%.4f evals=%u\n",
                                    uint32_t(keep_idx.size()), uint32_t(add_idx.size()),
                                    user_anchor_state_.primary_rows(), eval.align_primary, align_c, fc.meta.eval_count);
                            }
                        }
                        remove_indices.push_back(uint32_t(eval.fold_idx));
                    }
                    for (size_t k = 0; k < eval.expire_indices.size(); ++k) {
                        const uint32_t idx = eval.expire_indices[k];
                        if (idx >= user_anchor_state_.candidates.size()) continue;
                        const auto& ec = user_anchor_state_.candidates[idx];
                        const double align_c = idx < eval.align_candidates.size() ? eval.align_candidates[idx] : 0.0;
                        const char* reason = k < eval.expire_reasons.size() ? eval.expire_reasons[k] : "candidate_expired";
                        std::fprintf(stderr,
                            "KVMEM_USER_ANCHOR action=expire reason=%s source=tool_refresh "
                            "cand_rows=%u align_p=%.4f align_c=%.4f losses=%u evals=%u\n",
                            reason, ec.meta.rows, eval.align_primary, align_c, ec.meta.lose_streak, ec.meta.eval_count);
                        remove_indices.push_back(idx);
                    }
                    if (!remove_indices.empty()) {
                        std::sort(remove_indices.begin(), remove_indices.end(), std::greater<uint32_t>());
                        remove_indices.erase(std::unique(remove_indices.begin(), remove_indices.end()), remove_indices.end());
                        for (uint32_t idx : remove_indices) {
                            if (idx < user_anchor_state_.candidates.size()) {
                                user_anchor_state_.candidates.erase(user_anchor_state_.candidates.begin() + ptrdiff_t(idx));
                            }
                        }
                    }
                }
            }
        } else {
            user_scores = std::move(primary_scores);
            ++user_anchor_state_.primary_meta.eval_count;
        }
    }
    if (tool_refresh_.captures_output_q() && !output_q_ring_.empty() && output_q_layers_ > 0) {
        StoredQueryTensor asst_qt;
        asst_qt.layers = std::min<uint32_t>(output_q_layers_, uint32_t(planes_.size()));
        asst_qt.rows = uint32_t(output_q_ring_.size());
        asst_qt.width = query_width_;
        asst_qt.data.assign(planes_.size() * size_t(asst_qt.rows) * query_width_, 0.0f);
        for (uint32_t r = 0; r < asst_qt.rows; ++r) {
            if (!output_q_ring_[r]) continue;
            const auto& row_vec = *output_q_ring_[r];
            const uint32_t avail_layers = std::min<uint32_t>(asst_qt.layers, uint32_t(row_vec.size() / query_width_));
            for (uint32_t l = 0; l < avail_layers; ++l) {
                std::memcpy(asst_qt.data.data() + (size_t(l) * asst_qt.rows + r) * query_width_,
                            row_vec.data() + size_t(l) * query_width_,
                            size_t(query_width_) * sizeof(float));
            }
        }
        asst_rows = asst_qt.rows;
        asst_scores = score_query_tensor(asst_qt, frame);
    }

    report.tool_rows = tool_rows;
    report.user_rows = user_rows;
    report.asst_rows = asst_rows;

    auto blend = kvmem::blend_tool_refresh_scores(
        page_count, tool_scores, tool_rows, user_scores, user_rows, asst_scores, asst_rows, tool_refresh_);
    report.eff_tool = blend.eff_tool;
    report.eff_user = blend.eff_user;
    report.eff_asst = blend.eff_asst;
    if (!blend.has_signal) {
        report.reason = "no_signal";
        report.ms = finish_ms();
        tool_tail_query_.reset();
        std::fprintf(stderr,
            "KVMEM_QUERY source=tool_refresh mode=%s recall=0 reason=no_signal trigger=%s frontier=%llu pages=%u "
            "tool_rows=%u user_rows=%u asst_rows=%u ms=%.2f\n",
            kvmem::tool_refresh_mode_name(tool_refresh_.mode), decision.reason,
            (unsigned long long)stamp_.frontier, uint32_t(page_count),
            report.tool_rows, report.user_rows, report.asst_rows, report.ms);
        return report;
    }

    auto scores = std::move(blend.scores);
    if (options_.graph_alpha)
        scores = kvmem::propagate_query_scores(scores, frame, graph_, options_.graph_alpha);

    const auto prev_retrieval = selector_->retrieval_checkpoint();
    selector_->begin_retrieval_round();
    selector_->set_retrieval_scores(scores);
    const auto required = mandatory();
    const std::vector<uint32_t> small(required.begin(), required.end());
    const auto chosen_u32 = selector_->pick_topk_blocks(small);
    const std::vector<uint64_t> chosen(chosen_u32.begin(), chosen_u32.end());

    const auto diff = kvmem::diff_working_set(resident_, chosen);
    report.swapped_in = diff.swapped_in;
    report.swapped_out = diff.swapped_out;
    tool_tail_query_.reset();

    if (diff.swapped_in < tool_refresh_.min_swap_pages) {
        selector_->restore_retrieval(prev_retrieval);
        last_recall_frontier_ = stamp_.frontier;
        skipped_tool_turns_ = 0;
        report.refreshed = false;
        report.reason = "hysteresis";
        report.ms = finish_ms();
        std::fprintf(stderr,
            "KVMEM_QUERY source=tool_refresh mode=%s recall=0 reason=hysteresis trigger=%s frontier=%llu pages=%u "
            "tool_rows=%u user_rows=%u asst_rows=%u w=%.2f/%.2f/%.2f swapped_in=%u swapped_out=%u min_swap=%u ms=%.2f user_cands=%zu\n",
            kvmem::tool_refresh_mode_name(tool_refresh_.mode), decision.reason,
            (unsigned long long)stamp_.frontier, uint32_t(page_count),
            report.tool_rows, report.user_rows, report.asst_rows,
            report.eff_tool, report.eff_user, report.eff_asst,
            report.swapped_in, report.swapped_out, tool_refresh_.min_swap_pages, report.ms,
            user_anchor_state_.candidates.size());
        return report;
    }

    exchange(chosen);
    selector_->commit_retrieval_round();
    last_recall_frontier_ = stamp_.frontier;
    skipped_tool_turns_ = 0;
    report.refreshed = true;
    report.reason = decision.reason;
    report.ms = finish_ms();
    std::fprintf(stderr,
        "KVMEM_QUERY source=tool_refresh mode=%s recall=1 trigger=%s frontier=%llu pages=%u "
        "tool_rows=%u user_rows=%u asst_rows=%u w=%.2f/%.2f/%.2f swapped_in=%u swapped_out=%u ms=%.2f user_cands=%zu\n",
        kvmem::tool_refresh_mode_name(tool_refresh_.mode), decision.reason,
        (unsigned long long)stamp_.frontier, uint32_t(page_count),
        report.tool_rows, report.user_rows, report.asst_rows,
        report.eff_tool, report.eff_user, report.eff_asst,
        report.swapped_in, report.swapped_out, report.ms,
        user_anchor_state_.candidates.size());
    trace("tool_refresh");
    return report;
}
void KvmemMemory::log_resident_intervals() const {
    if (!std::getenv("KVMEM_POLY_TOOL_REFRESH_TRACE")) return;
    std::fprintf(stderr, "KVMEM_RESIDENT frontier=%llu visible=%llu pages=%zu intervals=",
        (unsigned long long)stamp_.frontier, (unsigned long long)visible_, resident_.size());
    for (size_t i = 0; i < resident_.size(); ) {
        size_t j = i;
        while (j + 1 < resident_.size() && resident_[j + 1] == resident_[j] + 1) ++j;
        if (i > 0) std::fputc(',', stderr);
        if (i == j) std::fprintf(stderr, "%llu", (unsigned long long)resident_[i]);
        else std::fprintf(stderr, "%llu-%llu", (unsigned long long)resident_[i], (unsigned long long)resident_[j]);
        i = j + 1;
    }
    std::fputc('\n', stderr);
}
void KvmemMemory::set_active_query(int64_t first, int64_t last) {
    require(first >= 0 && last > first && last <= engine_.max_context(), "invalid active KVMem query boundary");
    active_query_begin_ = first;
    active_query_end_ = last;
}
void KvmemMemory::start_request(bool preserve_output) {
    if (!preserve_output) feedback_.finish_output();
    replaying_=output_phase_=false;
    query_rows_.clear();
    require(stamp_.valid && !transaction_, "cannot start a query in an invalid KVMem session");
    query_begin_ = query_end_ = -1;
    active_query_begin_ = active_query_end_ = -1;
    query_capture_ = query_frozen_ = false;
    passive_capture_kind_ = PassiveCaptureKind::None;
    fallback_user_anchor_head_.reset();
    fallback_anchor_head_begin_ = fallback_anchor_head_end_ = -1;
    fallback_head_for_primary_ = true;
    tool_tail_query_.reset();
    allow_user_anchor_ = true;
    query_tokens_ = 0;
    std::fill(query_sum_.begin(), query_sum_.end(), 0.f);
}
KvmemCheckpoint KvmemMemory::checkpoint() {
    require(stamp_.valid && !transaction_ && !engine_.memory_window_ && !engine_.memory_drafting_ &&
            engine_.pos_ == int64_t(stamp_.frontier), "cannot checkpoint incomplete KVMem execution");
    archive_resident();
    KvmemCheckpoint cp;
    const bool trace_cost = std::getenv("KVMEM_POLY_STORAGE_METRICS") != nullptr;
    const auto manifest_start = trace_cost ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    cp.identity = {descriptor_.identity, descriptor_.layout, stamp_};
    // Published history retains its exact immutable physical sources, including
    // cold blocks. Numeric versions alone cannot prove identity after a branch.
    origins_.resize(archive_.size());
    std::vector<kvmem::KvSnapshot::Span> spans;
    spans.reserve(archive_.size());
    const size_t record_bytes = descriptor_.layout.record_bytes;
    for (size_t i=0;i<archive_.size();++i) {
        require(bool(archive_[i]) && host_versions_[i]==versions_[i], "checkpoint has no accepted KV source");
        if (!origins_[i] || origins_[i]->record().storage_identity()!=archive_[i].storage_identity()) {
            auto charge=reserve_metadata(sizeof(kvmem::SealedKvBlock));
            origins_[i]=std::shared_ptr<kvmem::SealedKvBlock>(new kvmem::SealedKvBlock(archive_[i]),
                [charge=std::move(charge)](kvmem::SealedKvBlock* block) mutable {delete block;charge.reset();});
        }
        spans.push_back({i,0,i*record_bytes,record_bytes});
    }
    if (!origins_.empty()) cp.kv=std::make_shared<kvmem::KvSnapshot>(origins_,std::move(spans),origins_.size()*record_bytes);
    cp.kv_versions=std::make_shared<const std::vector<uint64_t>>(versions_);
    const auto metadata=sizeof(KvmemCheckpoint)+sizeof(std::vector<uint64_t>)+cp.kv_versions->capacity()*sizeof(uint64_t)+(cp.kv?cp.kv->manifest_bytes():0);
    cp.metadata_reservation=reserve_metadata(metadata);
    checkpoint_view_bytes_+=cp.kv?cp.kv->size():0;
    if (options_.verify) std::fprintf(stderr, "KVMEM_POLY checkpoint frontier=%llu state_bytes=%llu\n",
        (unsigned long long)stamp_.frontier, (unsigned long long)engine_.state_bytes());
    // Keep the already-admitted native exchange margin available after capture.
    auto checkpoint_headroom=storage_->reserve(checkpoint_ram_required()-checkpoint_charge());
    const auto state_start = trace_cost ? std::chrono::steady_clock::now() : manifest_start;
    const size_t bytes = engine_.state_bytes();
    uint8_t* destination = nullptr;
    if (bytes && tiered_state()) {
        cp.state_record = storage_->allocate(bytes);
        destination = cp.state_record.writable_data();
    } else if (bytes) {
        cp.state_reservation = std::make_shared<kvmem::HostKvReservation>(storage_->reserve(bytes));
        cp.state.resize(bytes);
        destination = cp.state.data();
    }
    if (bytes && bytes == engine_.state_n_ * sizeof(float)) {
        ck(cudaMemcpyAsync(destination, engine_.state_, bytes, cudaMemcpyDeviceToHost, cs(engine_.st_)),
           "KVMem recurrent checkpoint");
        ck(cudaStreamSynchronize(cs(engine_.st_)), "KVMem recurrent checkpoint");
    } else if (bytes) {
        // Window rings are native state too. save_state() fences the stream
        // and serializes them in chronological order at the accepted frontier.
        engine_.save_state(destination);
    }
    if (options_.verify && bytes) {
        std::vector<uint8_t> reference(cp.state_size());
        engine_.save_state(reference.data());
        require(std::memcmp(reference.data(),destination,bytes)==0, "KVMem contiguous checkpoint differs from native layer checkpoints");
    }
    if (cp.state_record) cp.state_record.seal();
    state_capture_bytes_+=bytes;
    if (trace_cost) {
        const auto micros = [](auto elapsed) { return std::chrono::duration<double,std::micro>(elapsed).count(); };
        std::fprintf(stderr,"KVMEM_CHECKPOINT_COST frontier=%llu versions=%zu manifest=%zu manifest_admission_us=%.2f state=%zu capture_us=%.2f out=%zu in=%zu\n",
            (unsigned long long)stamp_.frontier,versions_.size()*sizeof(uint64_t),cp.kv?cp.kv->manifest_bytes():0,
            micros(state_start-manifest_start),bytes,micros(std::chrono::steady_clock::now()-state_start),out_bytes_,in_bytes_);
    }
    state_images.fetch_add(bytes,std::memory_order_relaxed);
    cp.mean_tail = statistics_->mean_checkpoint(uint32_t(stamp_.frontier));
    cp.retrieval = selector_->retrieval_checkpoint();
    cp.transfers = transfers_;
    cp.resident=resident_;cp.graph=graph_;cp.feedback=feedback_.snapshot();cp.output_samples=output_samples_;
    cp.saved_user_query=user_anchor_state_.primary;
    cp.user_anchor_state=user_anchor_state_;
    cp.output_q_ring=output_q_ring_;
    cp.output_q_layers=output_q_layers_;
    cp.last_recall_frontier=last_recall_frontier_;
    cp.skipped_tool_turns=skipped_tool_turns_;
    return cp;
}
bool KvmemMemory::freeze_and_rewind(const KvmemCheckpoint& cp,uint64_t prompt_end) {
    require(query_capture_ && query_tokens_==query_end_-query_begin_ && stamp_.frontier==uint64_t(query_end_),
            "KVMem Query probe is incomplete");
    require(cp.identity.stamp==query_base_stamp_ && cp.identity.backend==descriptor_.identity &&
            cp.identity.layout==descriptor_.layout && cp.identity.stamp.session==stamp_.session &&
            cp.identity.stamp.frontier==uint64_t(query_begin_) && cp.state_size()==engine_.state_bytes(),
            "KVMem Query checkpoint identity mismatch");
    query_capture_=false;
    save_user_query_from_current();
    const auto captured_anchor_state = user_anchor_state_;
    if (!prompt_end) prompt_end=uint64_t(query_end_);
    const auto plan=kvmem::query_replay_plan({uint64_t(query_begin_),uint64_t(query_end_)},
        cp.identity.stamp.frontier,prompt_end,options_.replay_max_tokens,block_tokens,
        std::min<uint64_t>(pages(cp.identity.stamp.frontier),options_.budget/block_tokens),
        uint64_t(capacity())/block_tokens,options_.mtp?uint32_t(engine_.max_window()):0);
    if (!plan.admitted) {
        std::fprintf(stderr,"KVMEM_QUERY replay=0 reason=%s begin=%llu end=%llu\n",plan.reason,
            (unsigned long long)plan.begin,(unsigned long long)plan.end);
        return false;
    }
    // Freeze scores over the exact pre-Query prefix, including its partial
    // Mean-K page. No probe suffix becomes a historical recall candidate.
    try {
        rewind_state(cp);
        if (captured_anchor_state.has_primary()) user_anchor_state_ = captured_anchor_state;
        selector_->begin_retrieval_round();
        query_frozen_=true;
        exchange(select(true));
        last_recall_frontier_ = cp.identity.stamp.frontier;
        skipped_tool_turns_ = 0;
    } catch (...) {
        invalidate();
        throw;
    }
    replaying_=true;
    std::fprintf(stderr,"KVMEM_QUERY replay=1 reason=%s begin=%llu end=%llu\n",plan.reason,
        (unsigned long long)plan.begin,(unsigned long long)plan.end);
    trace("query_rewind");
    return true;
}
void KvmemMemory::restore_prefix(const KvmemCheckpoint& cp) {
    require(stamp_.valid && !transaction_ && cp.identity.stamp.valid &&
            cp.identity.backend == descriptor_.identity && cp.identity.layout == descriptor_.layout &&
            cp.identity.stamp.session == stamp_.session && cp.identity.stamp.frontier <= stamp_.frontier &&
            cp.state_size() == engine_.state_bytes(), "KVMem history checkpoint identity mismatch");
    // The caller proved an identical token prefix and discarded checkpoints
    // after a fork. Later appends never change the KV bytes before this point.
    start_request();
    try {
        rewind_state(cp);
        check_fault("history_restore");
        std::vector<uint64_t> chosen;
        for (auto id:cp.resident) if (id<versions_.size()) chosen.push_back(id);
        // This restores an already accepted view, including any occupied R
        // rows. It makes no fresh append reservation; before() governs the next
        // execution. Cold retrieval still selects at most B and reserves R.
        restoring_view_=true;
        exchange(chosen);
        restoring_view_=false;
        trace("history_rewind");
    } catch (...) {
        restoring_view_=false;
        invalidate();
        throw;
    }
}
void KvmemMemory::recover_checkpoint(const KvmemCheckpoint& cp) {
    require(!transaction_ && !engine_.memory_window_ && !engine_.memory_drafting_ &&
            cp.identity.stamp.valid &&
            cp.identity.backend == descriptor_.identity && cp.identity.layout == descriptor_.layout &&
            cp.identity.stamp.session == stamp_.session && cp.identity.stamp.frontier <= stamp_.frontier &&
            cp.state_size() == engine_.state_bytes(), "KVMem cancel recovery checkpoint identity mismatch");
    // An interrupted Engine::read() may have partially overwritten device KV rows
    // and recurrent/SWA state before calling invalidate(). Never archive resident
    // GPU rows here; rebuild catalog and device state solely from the checkpoint's
    // immutable sealed KV snapshot and state image.
    try {
        rewind_state(cp, false);
        accepted_attention_.clear();
        stamp_.valid = true;
        start_request(true);
        check_fault("cancel_recover");
        std::vector<uint64_t> chosen;
        for (auto id : cp.resident) if (id < versions_.size()) chosen.push_back(id);
        restoring_view_ = true;
        exchange(chosen);
        restoring_view_ = false;
        trace("cancel_recover");
    } catch (...) {
        restoring_view_ = false;
        invalidate();
        throw;
    }
}
void KvmemMemory::rewind_state(const KvmemCheckpoint& cp, bool archive_current) {
    if (archive_current) archive_resident();
    truncate_catalog(cp);
    const auto& root = cp.state_root();
    const auto restore = [&](const uint8_t* bytes) {
        engine_.load_state(bytes, int64_t(stamp_.frontier));
        if (options_.verify && cp.state_size()) {
            std::vector<uint8_t> restored(engine_.state_bytes());
            engine_.save_state(restored.data());
            require(std::memcmp(restored.data(),bytes,restored.size())==0,
                    "KVMem recurrent checkpoint bytes differ after restore");
        }
    };
    if (root.state_record) {
        const auto lease = root.state_record.lease();
        if (const auto* resident = lease.data()) {
            restore(resident);
        } else {
            // Finish the cold read into admitted private RAM before loading
            // native model state. The immutable source survives read failure.
            auto staging = storage_->allocate(root.state_record.size());
            auto* bytes = staging.writable_data();
            check_fault("state_read");
            lease.read(0,bytes,staging.size());
            restore(bytes);
        }
    } else {
        restore(root.state.data());
    }
}
void KvmemMemory::truncate_catalog(const KvmemCheckpoint& cp) {
    const uint64_t frontier = cp.identity.stamp.frontier;
    const auto count = pages(frontier);
    resident_.erase(std::remove_if(resident_.begin(), resident_.end(), [count](uint64_t id) { return id >= count; }), resident_.end());
    require(cp.kv_versions && cp.kv_versions->size()==count && (!count || (cp.kv && cp.kv->blocks().size()==count && cp.kv->ready())),
            "checkpoint immutable KV manifest is incomplete");
    std::vector<kvmem::HostKvRecord> restored_archive;
    std::vector<std::shared_ptr<kvmem::SealedKvBlock>> restored_origins;
    if (count) {
        restored_origins=cp.kv->blocks();
        restored_archive.reserve(count);
        for (const auto& origin:restored_origins) restored_archive.push_back(origin->record());
    }
    archive_=std::move(restored_archive); origins_=std::move(restored_origins);
    versions_=*cp.kv_versions; host_versions_=versions_;
    // A different execution history may have overwritten resident GPU rows.
    // Reload the accepted image rather than trusting matching logical IDs.
    resident_.clear();
    stamp_.frontier = frontier;
    if (count && frontier % block_tokens) {
        ++versions_.back();
        if (archive_.back()) host_versions_.back() = versions_.back();
    }
    statistics_->truncate_to(uint32_t(frontier));
    statistics_->restore_mean_checkpoint(uint32_t(frontier), cp.mean_tail);
    selector_->truncate_to(uint32_t(frontier));
    selector_->restore_retrieval(cp.retrieval);
    for(uint32_t id=0;id<count;++id) {
        selector_->set_block_gpu_slot(id,-1);
        selector_->set_block_tier(id,kvmem::KvTier::CPU,int32_t(id));
    }
    graph_=cp.graph;feedback_.restore(cp.feedback);output_samples_=cp.output_samples;
    user_anchor_state_=restore_user_anchor_state(cp.saved_user_query, cp.user_anchor_state);
    fallback_user_anchor_head_.reset();
    fallback_anchor_head_begin_ = fallback_anchor_head_end_ = -1;
    fallback_head_for_primary_ = true;
    output_q_ring_=cp.output_q_ring;
    output_q_layers_=cp.output_q_layers;
    last_recall_frontier_=cp.last_recall_frontier;
    skipped_tool_turns_=cp.skipped_tool_turns;
    visible_ = 0;
    for (auto id : resident_) visible_ += block(uint32_t(id)).valid_tokens;
    clear_incomplete_idx_pool();
    ++stamp_.history_revision; ++stamp_.view_version; ++stamp_.execution_history;
}
KvmemParked KvmemMemory::park(const KvmemCheckpoint& cp) {
    require(stamp_.valid && !transaction_ && !engine_.memory_window_ && !engine_.memory_drafting_ && cp.identity.backend == descriptor_.identity &&
            cp.identity.layout == descriptor_.layout && cp.identity.stamp.session == stamp_.session &&
            cp.identity.stamp.frontier <= stamp_.frontier && cp.state_size() == engine_.state_bytes(),
            "KVMem parked checkpoint identity mismatch");
    // Allocate the empty next catalog before detaching any authoritative data.
    auto fresh_statistics = std::make_unique<kvmem::RawKvStore>(statistics_->config());
    auto fresh_selector = std::make_unique<kvmem::KvMemStore>(selector_->config());
    archive_resident();
    check_fault("session_park");
    truncate_catalog(cp);
    for (uint32_t id = 0; id < versions_.size(); ++id) {
        require(bool(archive_[id]) && host_versions_[id] == versions_[id], "KVMem parked history has no current Host source");
        selector_->set_block_gpu_slot(id, -1);
        selector_->set_block_tier(id, kvmem::KvTier::CPU, int32_t(id));
    }
    KvmemParked parked;
    parked.identity = {descriptor_.identity, descriptor_.layout, stamp_};
    parked.graph=graph_;parked.feedback=feedback_.snapshot();parked.output_samples=output_samples_;
    parked.saved_user_query=user_anchor_state_.primary;
    parked.user_anchor_state=user_anchor_state_;
    parked.output_q_ring=output_q_ring_;
    parked.output_q_layers=output_q_layers_;
    parked.last_recall_frontier=last_recall_frontier_;
    parked.skipped_tool_turns=skipped_tool_turns_;
    parked.statistics = std::move(statistics_);
    parked.selector = std::move(selector_);
    parked.archive = std::move(archive_);
    parked.origins = std::move(origins_);
    parked.versions = std::move(versions_);
    parked.host_versions = std::move(host_versions_);
    archive_.clear(); origins_.clear(); versions_.clear(); host_versions_.clear();
    statistics_ = std::move(fresh_statistics);
    selector_ = std::move(fresh_selector);
    resident_.clear();
    visible_ = 0;
    invalidate(); // Engine state belongs to the detached history until reset/enter.
    return parked;
}
KvmemParked KvmemMemory::fork(const KvmemParked& source) {
    require(source.identity.backend == descriptor_.identity && source.identity.layout == descriptor_.layout &&
            source.identity.stamp.valid && source.statistics && source.selector &&
            source.versions.size() == source.archive.size() && source.host_versions == source.versions,
            "KVMem fork source is incomplete or incompatible");
    KvmemParked result;
    result.identity = source.identity;
    result.identity.stamp.session = {next_session.fetch_add(1), 1};
    result.statistics = source.statistics->fork_mean_prefix(uint32_t(source.identity.stamp.frontier));
    result.selector = std::make_unique<kvmem::KvMemStore>(*source.selector);
    result.selector->restore_retrieval(source.selector->retrieval_checkpoint());
    result.origins = source.origins;
    result.versions = source.versions; result.host_versions = source.host_versions;
    result.graph = source.graph; result.feedback = source.feedback; result.output_samples = source.output_samples;
    result.saved_user_query = source.saved_user_query;
    result.user_anchor_state = source.user_anchor_state;
    result.output_q_ring = source.output_q_ring;
    result.output_q_layers = source.output_q_layers;
    result.last_recall_frontier = source.last_recall_frontier;
    result.skipped_tool_turns = source.skipped_tool_turns;
    result.archive.reserve(source.archive.size());
    for (const auto& record : source.archive) {
        require(bool(record), "KVMem fork source has a missing accepted record");
        result.archive.push_back(record.fork());
    }
    return result;
}
void KvmemMemory::enter(KvmemParked&& parked, const KvmemCheckpoint& cp) {
    require(!transaction_ && archive_.empty() && versions_.empty() && resident_.empty() &&
            parked.identity.backend == descriptor_.identity && parked.identity.layout == descriptor_.layout &&
            parked.identity.stamp.valid && parked.identity.stamp.session == cp.identity.stamp.session &&
            parked.identity.stamp.frontier >= cp.identity.stamp.frontier && parked.statistics && parked.selector &&
            parked.versions.size() == parked.archive.size() && parked.host_versions == parked.versions,
            "KVMem idle history is incompatible or the GPU owner was not detached");
    statistics_ = std::move(parked.statistics);
    selector_ = std::move(parked.selector);
    archive_ = std::move(parked.archive);
    origins_ = std::move(parked.origins);
    versions_ = std::move(parked.versions);
    host_versions_ = std::move(parked.host_versions);
    stamp_ = parked.identity.stamp;
    graph_=std::move(parked.graph);feedback_.restore(std::move(parked.feedback));output_samples_=parked.output_samples;
    user_anchor_state_=restore_user_anchor_state(parked.saved_user_query, parked.user_anchor_state);
    output_q_ring_=std::move(parked.output_q_ring);
    output_q_layers_=parked.output_q_layers;
    last_recall_frontier_=parked.last_recall_frontier;
    skipped_tool_turns_=parked.skipped_tool_turns;
    try {
        check_fault("session_enter");
        restore_prefix(cp);
        if (std::getenv("KVMEM_POLY_TOOL_REFRESH_TRACE")) {
            std::fprintf(stderr,
                "KVMEM_TOOL_REFRESH_RESTORE stage=enter frontier=%llu user_rows=%u asst_rows=%zu last_recall=%llu skipped=%u user_cands=%zu\n",
                (unsigned long long)stamp_.frontier,
                user_anchor_state_.primary_rows(),
                output_q_ring_.size(),
                (unsigned long long)last_recall_frontier_,
                skipped_tool_turns_,
                user_anchor_state_.candidates.size());
        }
        trace("session_enter");
    } catch (...) {
        invalidate();
        throw;
    }
}
void KvmemMemory::freeze_full_query() {
    // A proved complete resident pass has no Query consumer or replay.
    query_capture_=false;
}
void KvmemMemory::finish_query() {
    if (query_frozen_) {
        require(stamp_.frontier>=uint64_t(query_end_),"KVMem Query replay is incomplete");
        selector_->commit_retrieval_round();
        last_recall_frontier_ = stamp_.frontier;
        skipped_tool_turns_ = 0;
    }
    query_capture_=query_frozen_=replaying_=false;
    passive_capture_kind_ = PassiveCaptureKind::None;
    fallback_user_anchor_head_.reset();
    fallback_anchor_head_begin_ = fallback_anchor_head_end_ = -1;
    fallback_head_for_primary_ = true;
    tool_tail_query_.reset();
    output_phase_=true;
    trace("query_complete");
}
void KvmemMemory::prepare_capture(const int32_t* tokens,int n) {
    require(n>0 && n<=capacity() && tokens,"invalid native statistics frame");
    capture_begin_=int64_t(stamp_.frontier);
    capture_tokens_.assign(tokens,tokens+n);
    capture_map_.assign(size_t(n),-1);
    capture_pages_.clear();accepted_attention_.clear();capture_samples_.clear();
    for(auto id:resident_)capture_pages_.push_back(id*block_tokens);
    for(uint32_t id=pages(stamp_.frontier);id<pages(stamp_.frontier+uint64_t(n));++id)
        capture_pages_.push_back(uint64_t(id)*block_tokens);
    require(capture_pages_.size()==pages(visible_+uint64_t(n)),"native statistics physical page geometry differs");
    if(!replaying_) {
        if(output_phase_)capture_samples_=kvmem::accepted_output_samples(output_samples_,tokens,uint32_t(n),think_open_,think_close_,16,options_.sample_thinking).rows;
        else capture_samples_=kvmem::prefill_sample_rows(stamp_.frontier,uint32_t(n),feedback_.snapshot().prefill_end,
            visible_,uint64_t(capacity()),1024,128,block_tokens);
    }
    for(size_t i=0;i<capture_samples_.size();++i)capture_map_.at(capture_samples_[i])=int32_t(i);
}
void KvmemMemory::accept_capture(int n,const float* mass,uint32_t stride) {
    require(n>0 && size_t(n)<=capture_tokens_.size() && capture_begin_==int64_t(stamp_.frontier),
            "native attention statistics do not match accepted tokens");
    for(size_t sample=0;sample<capture_samples_.size();++sample) {
        if(capture_samples_[sample]>=uint32_t(n))continue;
        kvmem::AcceptedAttentionRow row;
        row.source_position=uint64_t(capture_begin_)+capture_samples_[sample];
        for(size_t page=0;page<capture_pages_.size();++page) {
            const double value=mass[sample*stride+page];
            require(std::isfinite(value) && value>=0,"native attention feedback is non-finite");
            if(value>0)row.mass.push_back({capture_pages_[page],value});
        }
        double total=0;for(const auto& edge:row.mass)total+=edge.mass;
        if(!row.mass.empty() && std::abs(total-1)>.005)
            throw std::runtime_error("native attention sample mass="+std::to_string(total)+
                " at token="+std::to_string(row.source_position)+" does not cover its complete visible window");
        if(!row.mass.empty())accepted_attention_.push_back(std::move(row));
    }
    if(output_phase_) {
        const auto accepted=kvmem::accepted_output_samples(output_samples_,capture_tokens_.data(),uint32_t(n),think_open_,think_close_,16,options_.sample_thinking);
        output_samples_=accepted.state;
        for(const auto& row:accepted_attention_)feedback_.observe_output(row.mass);
    } else {
        for(int i=0;i<n;++i) {
            if(capture_tokens_[size_t(i)]==think_open_)output_samples_.thinking=true;
            if(capture_tokens_[size_t(i)]==think_close_)output_samples_.thinking=false;
        }
        if(!replaying_ && !accepted_attention_.empty())
            feedback_.observe_prefill(uint64_t(capture_begin_),uint64_t(capture_begin_)+uint64_t(n),uint32_t(n),
                accepted_attention_,capture_pages_);
    }
    graph_.include_feedback(feedback_.snapshot().bytes());
}
void KvmemMemory::trace(const char* event) const {
    if (!options_.verify) return;
    std::fprintf(stderr, "KVMEM_POLY event=%s frontier=%llu visible=%llu capacity=%d host_bytes=%llu query_tokens=%d selected=",
        event, (unsigned long long)stamp_.frontier, (unsigned long long)visible_, capacity(),
        (unsigned long long)storage_->charged_bytes(), query_tokens_);
    for (size_t i = 0; i < resident_.size(); ++i) std::fprintf(stderr, "%s%llu", i ? "," : "", (unsigned long long)resident_[i]);
    std::fprintf(stderr, "\n");
}
void KvmemMemory::storage_metrics() const {
    if (!std::getenv("KVMEM_POLY_STORAGE_METRICS")) return;
    const auto io=io_stats();
    std::fprintf(stderr,"KVMEM_NATIVE_IO scope=process archive_d2h_bytes=%llu view_d2h_bytes=%llu view_h2d_bytes=%llu state_image_bytes=%llu\n",
        (unsigned long long)archive_dma.load(),(unsigned long long)view_download_dma.load(),
        (unsigned long long)view_upload_dma.load(),(unsigned long long)state_images.load());
    std::fprintf(stderr,"KVMEM_SNAPSHOT capture_bytes=%llu logical_view_bytes=%llu state_capture_bytes=%llu staging_bytes=%llu restore_staging=bounded_rows state_storage=%s\n",
        (unsigned long long)captured_bytes_,(unsigned long long)checkpoint_view_bytes_,
        (unsigned long long)state_capture_bytes_,(unsigned long long)(out_bytes_+in_bytes_),tiered_state()?"tiered_record":"reserved_ram");
    std::fprintf(stderr,"KVMEM_STORAGE host_bytes=%llu host_limit=%llu disk_bytes=%llu disk_limit=%llu read_bytes=%llu written_bytes=%llu errors=%llu\n",
        (unsigned long long)host_bytes(),(unsigned long long)host_limit(),(unsigned long long)disk_bytes(),
        (unsigned long long)disk_limit(),(unsigned long long)io.read_bytes,(unsigned long long)io.written_bytes,(unsigned long long)io.errors);
}
void KvmemMemory::check_fault(const char* stage) {
    if (!fault_used_ && fault_ == stage) {
        fault_used_ = true;
        throw kvmem::MemoryError(kvmem::MemoryErrorCode::TransferFailed, std::string("injected KVMem failure at ") + stage);
    }
}
} // namespace strata::poly
