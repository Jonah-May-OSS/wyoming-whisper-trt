// The TensorRT runtime has a C++ ABI. Keep plan ownership, shape checks and
// the captured sequence of device operations on this side of the boundary.
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <stdexcept>
using namespace nvinfer1;
namespace {
struct Log final : ILogger {
  void log(Severity s, char const *msg) noexcept override {
    if (s <= Severity::kERROR) std::fprintf(stderr, "%s\n", msg);
  }
} logger;
void require(bool ok, const char *msg) {
  if (!ok) throw std::runtime_error(msg);
}
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void *lean_library() {
  static auto lib = dlopen("libnvinfer_lean.so.11", RTLD_NOW | RTLD_LOCAL);
  require(lib, "cannot open TensorRT 11 lean runtime");
  return lib;
}
int library_version(const char *symbol) {
  auto version = reinterpret_cast<int (*)()>(dlsym(lean_library(), symbol));
  require(version != nullptr, symbol);
  return version();
}

struct Runtime {
  cudaStream_t stream{};
  cudaGraphExec_t graph{};
  void *scratch{};
  std::unique_ptr<IRuntime> runtime;
  std::array<std::unique_ptr<ICudaEngine>,4> engines;
  std::array<std::unique_ptr<IExecutionContext>,4> contexts;
  Runtime() {
    auto create = reinterpret_cast<decltype(&createInferRuntime_INTERNAL)>(
        dlsym(lean_library(), "createInferRuntime_INTERNAL"));
    require(create, "missing TensorRT factory");
    runtime.reset(static_cast<IRuntime *>(create(&logger, NV_TENSORRT_VERSION)));
    require(runtime != nullptr,"cannot create TensorRT runtime");
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  }
  ~Runtime() {
    cudaStreamSynchronize(stream);
    if (graph) cudaGraphExecDestroy(graph);
    for (auto &c: contexts) c.reset();
    if (scratch) cudaFree(scratch);
    cudaStreamDestroy(stream);
  }
  void prepare() {
    int64_t size=0;
    for (auto &e: engines) {
      require(e != nullptr, "missing engine");
      size=std::max(size,e->getDeviceMemorySizeV2());
    }
    if (size) check(cudaMalloc(&scratch,size));
    for (size_t i=0;i<engines.size();++i) {
      auto &c=contexts[i];
      c.reset(engines[i]->createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED));
      require(c != nullptr,"cannot create TensorRT context");
      c->setDeviceMemoryV2(scratch,size);
    }
  }
  void enqueue(int i) {
    require(contexts.at(i)->enqueueV3(stream),"TensorRT enqueue failed");
  }
};
template<class F> bool guard(F f) noexcept {
  try { f(); return true; }
  catch(const std::exception &err) {
    std::fprintf(stderr,"TensorRT: %s\n",err.what()); return false;
  }
}
}
extern "C" {
bool trt_device_identity(char *gpu, size_t gpu_size, int *sm, int *version) noexcept {
  return guard([&]{
    check(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
    int device{};
    check(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, device));
    const int written = std::snprintf(gpu, gpu_size, "%s", prop.name);
    require(written >= 0 && static_cast<size_t>(written) < gpu_size,
            "invalid CUDA device name");
    *sm = 10*prop.major + prop.minor;
    version[0] = library_version("getInferLibMajorVersion");
    version[1] = library_version("getInferLibMinorVersion");
    version[2] = library_version("getInferLibPatchVersion");
    version[3] = library_version("getInferLibBuildVersion");
  });
}
Runtime *trt_open() noexcept {
  Runtime *r=nullptr;
  guard([&]{r=new Runtime();});
  return r;
}
void trt_close(Runtime *r) noexcept {delete r;}
bool trt_load(Runtime *r, int i, const void *data,size_t n) noexcept {
  return guard([&]{
    auto &engine=r->engines.at(i);
    engine.reset(r->runtime->deserializeCudaEngine(data,n));
    require(engine!=nullptr,"cannot deserialize plan");
  });
}
bool trt_prepare(Runtime *r, cudaStream_t *stream) noexcept {
  return guard([&]{
    r->prepare();
    *stream=r->stream;
  });
}
bool trt_bind(Runtime *r,int i,const char *name,void *ptr,const int64_t *shape,
              int rank,bool integer,bool input) noexcept {
  return guard([&]{
    auto &e=*r->engines.at(i);
    auto &c=*r->contexts.at(i);
    require(e.getTensorIOMode(name)==(input?TensorIOMode::kINPUT:TensorIOMode::kOUTPUT),name);
    require(e.getTensorLocation(name)==TensorLocation::kDEVICE &&
            e.getTensorFormat(name)==TensorFormat::kLINEAR &&
            e.getTensorDataType(name)==(integer?DataType::kINT64:DataType::kFLOAT),name);
    Dims d{};
    require(rank>0 && rank<=Dims::MAX_DIMS,"invalid rank");
    d.nbDims=rank;
    std::copy_n(shape,rank,d.d);
    if (input) require(c.setInputShape(name,d),name);
    auto actual=c.getTensorShape(name);
    require(actual.nbDims==rank && std::equal(shape,shape+rank,actual.d),name);
    require(c.setTensorAddress(name,ptr),name);
  });
}
bool trt_enqueue(Runtime *r,int i) noexcept {
  return guard([&]{r->enqueue(i);});
}
bool trt_step(Runtime *r,void *token,const void *next,bool capture) noexcept {
  return guard([&]{
    if (r->graph) { check(cudaGraphLaunch(r->graph,r->stream)); return; }
    auto body=[&]{
      r->enqueue(3);
      check(cudaMemcpyAsync(token,next,sizeof(int64_t),cudaMemcpyDeviceToDevice,r->stream));
    };
    if (!capture) {body(); return;}
    for(int j=0;j<3;++j) body();
    check(cudaStreamSynchronize(r->stream));
    check(cudaStreamBeginCapture(r->stream,cudaStreamCaptureModeThreadLocal));
    cudaGraph_t graph{};
    try {body();} catch (...) {
      cudaStreamEndCapture(r->stream,&graph);
      if (graph) cudaGraphDestroy(graph);
      throw;
    }
    check(cudaStreamEndCapture(r->stream,&graph));
    auto status=cudaGraphInstantiate(&r->graph,graph,0);
    cudaGraphDestroy(graph);
    check(status);
  });
}
}
