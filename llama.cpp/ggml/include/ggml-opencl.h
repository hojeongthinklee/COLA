#ifndef GGML_OPENCL_H
#define GGML_OPENCL_H

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

//
// backend API
//
GGML_BACKEND_API ggml_backend_t ggml_backend_opencl_init(void);
GGML_BACKEND_API bool ggml_backend_is_opencl(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_opencl_buffer_type(void);
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_opencl_host_buffer_type(void);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_opencl_reg(void);

// KV prefix streaming provider for llama_set_kv_prefix (GGML_OPENCL_STREAM_KV=<kvst> + GGML_OPENCL_STREAM_KV_HOMES=n):
// layer il's streamed prefix length and its K / V^T prefix tensors, 0 when the layer keeps its KV in the cache.
GGML_BACKEND_API int32_t ggml_backend_opencl_kv_prefix(void * ud, int il, struct ggml_tensor ** k, struct ggml_tensor ** v);
// Resident mode (GGML_OPENCL_STREAM_RESIDENT): change the resident weight layers at run time; dropped layers free their GPU memory.
GGML_BACKEND_API int32_t ggml_backend_opencl_stream_set_resident(const int32_t * layers, int32_t n);

#ifdef  __cplusplus
}
#endif

#endif // GGML_OPENCL_H
