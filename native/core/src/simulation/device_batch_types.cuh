// Internal GPU execution control. No physics or UI policy lives here.
struct DeviceBatchState {
    std::uint64_t gas_passes = 0;
    double time = 0., end = 0., max_dt = 0., cap = 0., evaluation_time = 0.;
    double before = 0., duration = 0., interval = 0., last_dt = 0.;
    double minimum_regular_step = 0.;
    std::uint64_t heat_sequence = 0;
    unsigned steps = 0, capacity = 0, retries = 0, total_retries = 0;
    unsigned floor_activations = 0, aligned_short_steps = 0, floor_bounded_retries = 0;
    int fracture_steps = 1, stage = 0, error = 0;
    StepResult failed{};
};
struct BatchSampleHeader { double time, dt; };

// Each capture segment extends a graph in order. Conditional bodies are
// separate graphs; kernels set their handles on-device, never through a host callback.
class GraphSequence {
    cudaGraph_t graph_;
    std::vector<cudaGraphNode_t> leaves_;
  public:
    explicit GraphSequence(cudaGraph_t graph) : graph_(graph) {}
    template<class F> void capture(F&& f) {
        check(cudaStreamBeginCaptureToGraph(cudaStreamPerThread, graph_, leaves_.data(), nullptr,
                                            leaves_.size(), cudaStreamCaptureModeThreadLocal), "batch capture begin");
        try { f(); }
        catch (...) {
            cudaGraph_t ignored{};
            cudaStreamEndCapture(cudaStreamPerThread, &ignored);
            throw;
        }
        cudaGraph_t captured{};
        check(cudaStreamEndCapture(cudaStreamPerThread, &captured), "batch capture end");
        std::size_t size = 0;
        check(cudaGraphGetNodes(graph_, nullptr, &size), "batch graph nodes");
        std::vector<cudaGraphNode_t> nodes(size);
        check(cudaGraphGetNodes(graph_, nodes.data(), &size), "batch graph nodes");
        leaves_.clear();
        for (auto n : nodes) {
            std::size_t dependents = 0;
#if CUDART_VERSION >= 13000
            check(cudaGraphNodeGetDependentNodes(n, nullptr, nullptr, &dependents), "batch graph dependencies");
#else
            check(cudaGraphNodeGetDependentNodes(n, nullptr, &dependents), "batch graph dependencies");
#endif
            if (!dependents) leaves_.push_back(n);
        }
    }
    GraphSequence conditional(cudaGraphConditionalHandle handle, cudaGraphConditionalNodeType kind) {
        cudaGraphNodeParams p{};
        p.type = cudaGraphNodeTypeConditional;
        p.conditional.handle = handle;
        p.conditional.type = kind;
        p.conditional.size = 1;
        cudaGraphNode_t node{};
#if CUDART_VERSION >= 13000
        check(cudaGraphAddNode(&node, graph_, leaves_.data(), nullptr, leaves_.size(), &p), "batch conditional");
#else
        check(cudaGraphAddNode(&node, graph_, leaves_.data(), leaves_.size(), &p), "batch conditional");
#endif
        leaves_ = {node};
        return GraphSequence(p.conditional.phGraph_out[0]);
    }
};

struct DeviceBatchExecution {
    static constexpr unsigned maximum_samples = 64;
    gpu::DeviceBuffer<DeviceBatchState> clock{1};
    gpu::DeviceBuffer<HeatingControlLaw> heaters;
    gpu::DeviceBuffer<HeatingProtocolState> heating, heating_candidate;
    gpu::DeviceBuffer<unsigned char> samples;
    std::vector<unsigned char> host;
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    cudaGraphConditionalHandle run{}, retry{}, first_valid{}, proposal_valid{}, mass{}, commit{};
    RuntimeParameters runtime;
    double safety;
    std::size_t sample_bytes;
    DeviceBatchExecution(std::size_t heaters_count, std::size_t bytes, RuntimeParameters r, double s)
        : heaters(heaters_count), heating(heaters_count), heating_candidate(heaters_count),
          samples(sizeof(DeviceBatchState) + heaters_count*sizeof(HeatingProtocolState) + maximum_samples*bytes),
          runtime(r), safety(s), sample_bytes(bytes) {
        check(cudaGraphCreate(&graph, 0), "batch graph create");
        for (auto* h : {&run, &retry, &first_valid, &proposal_valid, &mass, &commit})
            check(cudaGraphConditionalHandleCreate(h, graph, 0, cudaGraphCondAssignDefault), "batch handle");
    }
    ~DeviceBatchExecution() {
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
    }
    std::size_t header_bytes() const { return sizeof(DeviceBatchState) + heating.n*sizeof(HeatingProtocolState); }
};
