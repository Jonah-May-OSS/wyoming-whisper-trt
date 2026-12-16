// Own all TensorRT interfaces here. A successful call returns two immutable
// IHostMemory buffers, released by Rust after streaming them to disk.
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

using namespace nvinfer1;

namespace {
struct Log final : ILogger {
  void log(Severity level, const char *message) noexcept override {
    if (level <= Severity::kWARNING)
      std::fprintf(stderr, "TensorRT: %s\n", message);
  }
};
Log logger;

void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

template <typename F> bool guard(F run) noexcept {
  try {
    run();
    return true;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "TensorRT: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "TensorRT: unexpected exception\n");
  }
  return false;
}
} // namespace

struct Input {
  const char *name;
  int rank;
  const int64_t *dims[3];
};

struct Buffer {
  const void *data;
  size_t size;
  IHostMemory *owner;
};

extern "C" {
void release_buffer(Buffer *buffer) noexcept { delete buffer->owner; }

bool device_info(char *name, size_t size, int *sm, int *version) noexcept {
  return guard([&] {
    cudaDeviceProp prop{};
    auto status = cudaGetDeviceProperties(&prop, 0);
    require(status == cudaSuccess, cudaGetErrorString(status));
    int n = std::snprintf(name, size, "%s", prop.name);
    require(n > 0 && static_cast<size_t>(n) < size, "invalid CUDA device name");
    *sm = prop.major * 10 + prop.minor;
    version[0] = getInferLibMajorVersion();
    version[1] = getInferLibMinorVersion();
    version[2] = getInferLibPatchVersion();
    version[3] = getInferLibBuildVersion();
  });
}

bool compile_onnx(const char *path, const Input *inputs, int ninputs,
                  const char *const *outputs, int noutputs, size_t workspace,
                  int optimization, const void *timing, size_t timing_size,
                  Buffer *plan, Buffer *updated) noexcept {
  return guard([&] {
    std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
    require(builder != nullptr, "cannot create builder");
    std::unique_ptr<INetworkDefinition> net(builder->createNetworkV2(0));
    require(net != nullptr, "cannot create network");
    std::unique_ptr<nvonnxparser::IParser> parser(
        nvonnxparser::createParser(*net, logger));
    require(parser != nullptr, "cannot create parser");
    parser->setFlag(nvonnxparser::OnnxParserFlag::kNATIVE_INSTANCENORM);
    if (!parser->parseFromFile(path, static_cast<int>(ILogger::Severity::kWARNING))) {
      for (int i = 0; i < parser->getNbErrors(); ++i)
        std::fprintf(stderr, "%s\n", parser->getError(i)->desc());
      throw std::runtime_error("cannot parse ONNX graph");
    }
    require(net->getNbInputs() == ninputs && net->getNbOutputs() == noutputs,
            "ONNX tensor count does not match manifest");
    for (int i = 0; i < noutputs; ++i) {
      bool found = false;
      for (int j = 0; j < noutputs; ++j)
        found |= std::strcmp(net->getOutput(j)->getName(), outputs[i]) == 0;
      require(found, "unexpected ONNX output name");
    }

    auto *profile = builder->createOptimizationProfile();
    require(profile != nullptr, "cannot create profile");
    for (int i = 0; i < ninputs; ++i) {
      const auto &input = inputs[i];
      const ITensor *tensor = nullptr;
      for (int j = 0; j < ninputs; ++j)
        if (std::strcmp(net->getInput(j)->getName(), input.name) == 0)
          tensor = net->getInput(j);
      require(tensor != nullptr, "unexpected ONNX input name");
      const Dims declared = tensor->getDimensions();
      require(input.rank == declared.nbDims && input.rank <= Dims::MAX_DIMS,
              "ONNX rank does not match profile");
      for (int s = 0; s < 3; ++s) {
        Dims shape{};
        shape.nbDims = input.rank;
        for (int d = 0; d < input.rank; ++d) {
          shape.d[d] = input.dims[s][d];
          require(declared.d[d] == -1 || declared.d[d] == shape.d[d],
                  "ONNX shape does not match profile");
        }
        require(profile->setDimensions(input.name, static_cast<OptProfileSelector>(s), shape),
                "invalid shape profile");
      }
    }
    std::unique_ptr<ITimingCache> cache;
    std::unique_ptr<IBuilderConfig> cfg(builder->createBuilderConfig());
    require(cfg != nullptr, "cannot create builder config");
    require(profile->isValid() && cfg->addOptimizationProfile(profile) == 0,
            "cannot attach optimization profile");
    cfg->setFlag(BuilderFlag::kVERSION_COMPATIBLE);
    cfg->setFlag(BuilderFlag::kEXCLUDE_LEAN_RUNTIME);
    cfg->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, workspace);
    require(cfg->getMemoryPoolLimit(MemoryPoolType::kWORKSPACE) == workspace,
            "invalid TensorRT workspace limit");
    if (optimization >= 0)
      cfg->setBuilderOptimizationLevel(optimization);
    cache.reset(cfg->createTimingCache(timing, timing_size));
    if (!cache || !cfg->setTimingCache(*cache, false)) {
      cache.reset(cfg->createTimingCache(nullptr, 0));
      require(cache && cfg->setTimingCache(*cache, false), "cannot create timing cache");
    }
    std::unique_ptr<IHostMemory> bytes(builder->buildSerializedNetwork(*net, *cfg));
    require(bytes && bytes->size(), "engine build failed");
    std::unique_ptr<IHostMemory> saved(cache->serialize());
    require(saved && saved->size(), "timing cache serialization failed");
    *plan = {bytes->data(), bytes->size(), bytes.release()};
    *updated = {saved->data(), saved->size(), saved.release()};
  });
}
}
