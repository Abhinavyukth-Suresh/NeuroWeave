#pragma once
#include <stddef.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

/* Internal ABI. Buffers are owned by the Python plan for its entire lifetime.
   Dimensions and storage must be validated before submitting the tape. */
typedef struct {
    int kind, m, k, n, t, u, v, mode;
    float *x,*w,*b,*y,*dx,*dw,*db,*dy,*aux,*extra,*pack,*state,*ds,*next,*dn;
} Op;
API int pn_width(void);
API size_t pn_size(void);
API void pn_pack(Op *o);
API void pn_linear(Op *o,int reps,int repack);
API void pn_run(Op *ops,int count,int train,int backward);
API void pn_sgd(float *x,const float *g,size_t n,float rate);

/* SGD, Adagrad, RMSprop, Adam and AdamW. bc = 1-beta^step. */
API void pn_update(float *restrict x,const float *restrict g,
                   float *restrict m,float *restrict v,size_t n,
                   int kind,float lr,float b1,float b2,float eps,
                   float decay,float bc1,float bc2,int nesterov);
