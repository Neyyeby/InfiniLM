#include <cuda_runtime.h>
#include <infini/ops.h>
#include <infini/rt.h>
#include <infini/rt/device_guard.h>

#include <base/reshape_and_cache_flash.h>
#include <base/reshape_and_cache_int8.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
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

}  // extern "C"
