#include <cuda_runtime.h>
#include <infini/ops.h>
#include <infini/rt.h>
#include <infini/rt/device_guard.h>

#include <base/flash_attn_with_kvcache.h>
#include <base/paged_decode_attn_int8.h>
#include <base/reshape_and_cache_flash.h>
#include <base/reshape_and_cache_int8.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

infini::ops::DataType parse_dtype(int dtype_code) {
  switch (dtype_code) {
    case 0:
      return infini::ops::DataType::kFloat16;
    case 1:
      return infini::ops::DataType::kBFloat16;
    case 2:
      return infini::ops::DataType::kFloat32;
    case 3:
      return infini::ops::DataType::kInt8;
    case 4:
      return infini::ops::DataType::kInt32;
    case 5:
      return infini::ops::DataType::kInt64;
    default:
      throw std::invalid_argument("Unsupported dtype_code");
  }
}

infini::ops::Tensor make_tensor(void* ptr, const int64_t* shape,
                                const int64_t* strides, int ndim,
                                infini::ops::DataType dtype, int device_index) {
  infini::ops::Tensor::Shape s(ndim);
  infini::ops::Tensor::Strides st(ndim);
  for (int i = 0; i < ndim; ++i) {
    s[i] = static_cast<std::size_t>(shape[i]);
    st[i] = static_cast<infini::ops::Tensor::Stride>(strides[i]);
  }
  infini::ops::Device dev{infini::ops::Device::Type::kNvidia, device_index};
  return infini::ops::Tensor(ptr, s, dtype, dev, st);
}

class AsyncWorkspaceHandle final : public infini::ops::Handle {
 public:
  explicit AsyncWorkspaceHandle(void* stream_ptr) : stream_(stream_ptr) {
    set_stream(stream_ptr);
  }

  WorkspaceLease acquire_workspace(std::size_t bytes) const override {
    if (!bytes) {
      return {};
    }
    void* ptr = nullptr;
    auto stream = static_cast<cudaStream_t>(stream_);
    cudaError_t err = cudaMallocAsync(&ptr, bytes, stream);
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("cudaMallocAsync failed: ") +
                               cudaGetErrorString(err));
    }
    std::shared_ptr<void> owner(ptr, [stream](void* p) {
      if (p) {
        cudaFreeAsync(p, stream);
      }
    });
    return {std::move(owner), bytes};
  }

  std::unique_ptr<infini::ops::Handle> Clone() const override {
    return std::make_unique<infini::ops::Handle>(*this);
  }

 private:
  void* stream_{nullptr};
};

}  // namespace

extern "C" {

int run_reshape_and_cache_int8(
    void* key_ptr, const int64_t* key_shape, const int64_t* key_strides,
    void* val_ptr, const int64_t* val_shape, const int64_t* val_strides,
    void* slot_ptr, int64_t num_tokens, void* k_cache_ptr,
    const int64_t* k_cache_shape, const int64_t* k_cache_strides,
    void* v_cache_ptr, const int64_t* v_cache_shape,
    const int64_t* v_cache_strides, void* k_scales_ptr,
    const int64_t* k_scales_shape, const int64_t* k_scales_strides,
    void* v_scales_ptr, const int64_t* v_scales_shape,
    const int64_t* v_scales_strides, int kv_dtype_code, int device_index,
    void* stream_ptr) {
  try {
    infini::rt::DeviceGuard guard{infini::ops::Device::Type::kNvidia,
                                  device_index, true};
    auto kv_dtype = parse_dtype(kv_dtype_code);
    int64_t slot_shape[1] = {num_tokens};
    int64_t slot_strides[1] = {1};

    auto key = make_tensor(key_ptr, key_shape, key_strides, 3, kv_dtype,
                           device_index);
    auto val = make_tensor(val_ptr, val_shape, val_strides, 3, kv_dtype,
                           device_index);
    auto slots = make_tensor(slot_ptr, slot_shape, slot_strides, 1,
                             infini::ops::DataType::kInt64, device_index);
    auto k_cache =
        make_tensor(k_cache_ptr, k_cache_shape, k_cache_strides, 4,
                    infini::ops::DataType::kInt8, device_index);
    auto v_cache =
        make_tensor(v_cache_ptr, v_cache_shape, v_cache_strides, 4,
                    infini::ops::DataType::kInt8, device_index);
    auto k_scales =
        make_tensor(k_scales_ptr, k_scales_shape, k_scales_strides, 3,
                    infini::ops::DataType::kFloat16, device_index);
    auto v_scales =
        make_tensor(v_scales_ptr, v_scales_shape, v_scales_strides, 3,
                    infini::ops::DataType::kFloat16, device_index);

    infini::ops::Handle handle;
    handle.set_stream(stream_ptr);
    auto cfg = infini::ops::ReshapeAndCacheInt8::DefaultConfig(
        infini::ops::Device::Type::kNvidia);
    infini::ops::ReshapeAndCacheInt8::Call(handle, cfg, key, val, slots,
                                           k_cache, v_cache, k_scales,
                                           v_scales);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[ops_test_bridge] ReshapeAndCacheInt8 error: %s\n",
                 e.what());
    return -1;
  }
}

int run_reshape_and_cache_flash(
    void* key_ptr, const int64_t* key_shape, const int64_t* key_strides,
    void* val_ptr, const int64_t* val_shape, const int64_t* val_strides,
    void* slot_ptr, int64_t num_tokens, void* k_cache_ptr,
    const int64_t* k_cache_shape, const int64_t* k_cache_strides,
    void* v_cache_ptr, const int64_t* v_cache_shape,
    const int64_t* v_cache_strides, int kv_dtype_code, int device_index,
    void* stream_ptr) {
  try {
    infini::rt::DeviceGuard guard{infini::ops::Device::Type::kNvidia,
                                  device_index, true};
    auto kv_dtype = parse_dtype(kv_dtype_code);
    int64_t slot_shape[1] = {num_tokens};
    int64_t slot_strides[1] = {1};

    auto key = make_tensor(key_ptr, key_shape, key_strides, 3, kv_dtype,
                           device_index);
    auto val = make_tensor(val_ptr, val_shape, val_strides, 3, kv_dtype,
                           device_index);
    auto slots = make_tensor(slot_ptr, slot_shape, slot_strides, 1,
                             infini::ops::DataType::kInt64, device_index);
    auto k_cache = make_tensor(k_cache_ptr, k_cache_shape, k_cache_strides, 4,
                               kv_dtype, device_index);
    auto v_cache = make_tensor(v_cache_ptr, v_cache_shape, v_cache_strides, 4,
                               kv_dtype, device_index);
    infini::ops::Device dev{infini::ops::Device::Type::kNvidia, device_index};
    infini::ops::Tensor dummy_scale{nullptr, {1},
                                    infini::ops::DataType::kFloat32, dev};
    std::string mode{"auto"};

    infini::ops::Handle handle;
    handle.set_stream(stream_ptr);
    auto cfg = infini::ops::ReshapeAndCacheFlash::DefaultConfig(
        infini::ops::Device::Type::kNvidia);
    infini::ops::ReshapeAndCacheFlash::Call(handle, cfg, key, val, slots,
                                            dummy_scale, dummy_scale, mode,
                                            k_cache, v_cache);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[ops_test_bridge] ReshapeAndCacheFlash error: %s\n",
                 e.what());
    return -1;
  }
}

int64_t query_paged_decode_attn_int8_workspace(
    const int64_t* q_shape, const int64_t* q_strides,
    const int64_t* kc_shape, const int64_t* kc_strides,
    const int64_t* ks_shape, const int64_t* ks_strides,
    const int64_t* bt_shape, const int64_t* bt_strides,
    int64_t batch_size, double scale, int q_dtype_code, int impl_idx,
    int device_index) {
  try {
    infini::rt::DeviceGuard guard{infini::ops::Device::Type::kNvidia,
                                  device_index, true};
    auto q_dtype = parse_dtype(q_dtype_code);
    int64_t cl_shape[1] = {batch_size};
    int64_t cl_strides[1] = {1};
    auto q = make_tensor(nullptr, q_shape, q_strides, 3, q_dtype, device_index);
    auto kc = make_tensor(nullptr, kc_shape, kc_strides, 4,
                          infini::ops::DataType::kInt8, device_index);
    auto ks = make_tensor(nullptr, ks_shape, ks_strides, 3,
                          infini::ops::DataType::kFloat16, device_index);
    auto bt = make_tensor(nullptr, bt_shape, bt_strides, 2,
                          infini::ops::DataType::kInt32, device_index);
    auto cl = make_tensor(nullptr, cl_shape, cl_strides, 1,
                          infini::ops::DataType::kInt32, device_index);
    auto out = make_tensor(nullptr, q_shape, q_strides, 3, q_dtype, device_index);
    auto cfg = infini::ops::PagedDecodeAttnInt8::DefaultConfig(
        infini::ops::Device::Type::kNvidia);
    if (impl_idx >= 0) {
      cfg.set_implementation_index(static_cast<std::size_t>(impl_idx));
    }
    auto inst = infini::ops::PagedDecodeAttnInt8::Make(
        cfg, q, kc, kc, ks, ks, bt, cl, scale, out);
    return static_cast<int64_t>(inst->workspace_size_in_bytes());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[ops_test_bridge] workspace query error: %s\n",
                 e.what());
    return -1;
  }
}

int run_paged_decode_attn_int8(
    void* q_ptr, const int64_t* q_shape, const int64_t* q_strides,
    void* kc_ptr, const int64_t* kc_shape, const int64_t* kc_strides,
    void* vc_ptr, const int64_t* vc_shape, const int64_t* vc_strides,
    void* ks_ptr, const int64_t* ks_shape, const int64_t* ks_strides,
    void* vs_ptr, const int64_t* vs_shape, const int64_t* vs_strides,
    void* bt_ptr, const int64_t* bt_shape, const int64_t* bt_strides,
    void* cl_ptr, int64_t batch_size, double scale,
    void* out_ptr, const int64_t* out_shape, const int64_t* out_strides,
    void* ws_ptr, int64_t ws_bytes, int q_dtype_code, int impl_idx,
    int device_index, void* stream_ptr) {
  try {
    infini::rt::DeviceGuard guard{infini::ops::Device::Type::kNvidia,
                                  device_index, true};
    auto q_dtype = parse_dtype(q_dtype_code);
    int64_t cl_shape[1] = {batch_size};
    int64_t cl_strides[1] = {1};

    auto q = make_tensor(q_ptr, q_shape, q_strides, 3, q_dtype, device_index);
    auto kc = make_tensor(kc_ptr, kc_shape, kc_strides, 4,
                          infini::ops::DataType::kInt8, device_index);
    auto vc = make_tensor(vc_ptr, vc_shape, vc_strides, 4,
                          infini::ops::DataType::kInt8, device_index);
    auto ks = make_tensor(ks_ptr, ks_shape, ks_strides, 3,
                          infini::ops::DataType::kFloat16, device_index);
    auto vs = make_tensor(vs_ptr, vs_shape, vs_strides, 3,
                          infini::ops::DataType::kFloat16, device_index);
    auto bt = make_tensor(bt_ptr, bt_shape, bt_strides, 2,
                          infini::ops::DataType::kInt32, device_index);
    auto cl = make_tensor(cl_ptr, cl_shape, cl_strides, 1,
                          infini::ops::DataType::kInt32, device_index);
    auto out =
        make_tensor(out_ptr, out_shape, out_strides, 3, q_dtype, device_index);

    auto cfg = infini::ops::PagedDecodeAttnInt8::DefaultConfig(
        infini::ops::Device::Type::kNvidia);
    if (impl_idx >= 0) {
      cfg.set_implementation_index(static_cast<std::size_t>(impl_idx));
    }

    if (ws_ptr != nullptr && ws_bytes > 0) {
      infini::ops::Handle handle;
      handle.set_stream(stream_ptr);
      handle.set_workspace(ws_ptr);
      handle.set_workspace_size_in_bytes(static_cast<std::size_t>(ws_bytes));
      infini::ops::PagedDecodeAttnInt8::Call(handle, cfg, q, kc, vc, ks, vs, bt,
                                             cl, scale, out);
    } else {
      AsyncWorkspaceHandle handle(stream_ptr);
      infini::ops::PagedDecodeAttnInt8::Call(handle, cfg, q, kc, vc, ks, vs, bt,
                                             cl, scale, out);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[ops_test_bridge] PagedDecodeAttnInt8 error: %s\n",
                 e.what());
    return -1;
  }
}

int run_flash_attn_with_kvcache(
    void* q_ptr, const int64_t* q_shape, const int64_t* q_strides,
    void* kc_ptr, const int64_t* kc_shape, const int64_t* kc_strides,
    void* vc_ptr, const int64_t* vc_shape, const int64_t* vc_strides,
    void* bt_ptr, const int64_t* bt_shape, const int64_t* bt_strides,
    void* cl_ptr, int64_t batch_size, double scale,
    void* out_ptr, const int64_t* out_shape, const int64_t* out_strides,
    int q_dtype_code, int device_index, void* stream_ptr) {
  try {
    infini::rt::DeviceGuard guard{infini::ops::Device::Type::kNvidia,
                                  device_index, true};
    auto q_dtype = parse_dtype(q_dtype_code);
    int64_t cl_shape[1] = {batch_size};
    int64_t cl_strides[1] = {1};

    auto q = make_tensor(q_ptr, q_shape, q_strides, 4, q_dtype, device_index);
    auto kc = make_tensor(kc_ptr, kc_shape, kc_strides, 4, q_dtype, device_index);
    auto vc = make_tensor(vc_ptr, vc_shape, vc_strides, 4, q_dtype, device_index);
    auto bt = make_tensor(bt_ptr, bt_shape, bt_strides, 2,
                          infini::ops::DataType::kInt32, device_index);
    auto cl = make_tensor(cl_ptr, cl_shape, cl_strides, 1,
                          infini::ops::DataType::kInt32, device_index);
    auto out =
        make_tensor(out_ptr, out_shape, out_strides, 4, q_dtype, device_index);

    AsyncWorkspaceHandle handle(stream_ptr);
    infini::ops::FlashAttnWithKvcacheConfig cfg(0);
    cfg.set_implementation_index(infini::ops::Config::kAutomaticImplementation);
    const std::optional<infini::ops::Tensor> none;
    const std::vector<int64_t> window{-1, -1};
    infini::ops::FlashAttnWithKvcache::Call(
        handle, cfg, q, kc, vc, none, none, none, none,
        std::optional<infini::ops::Tensor>{cl}, none, none,
        std::optional<infini::ops::Tensor>{bt}, none,
        std::optional<double>{scale}, true, window, double{0.0}, true,
        int64_t{0}, false, out, none);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[ops_test_bridge] FlashAttnWithKvcache error: %s\n",
                 e.what());
    return -1;
  }
}

}  // extern "C"
