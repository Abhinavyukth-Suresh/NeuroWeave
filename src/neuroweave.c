#include "neuroweave.h"
#include <math.h>
#include <string.h>
#include <stdint.h>

#if defined(__AVX512F__) && !defined(NW_BASELINE)
#define L 16
#elif defined(__AVX2__) && !defined(NW_BASELINE)
#define L 8
#else
#define L 4
#endif
#define P (2*L)
typedef float Vec __attribute__((vector_size(L*4)));
static inline Vec load(const float *p){ Vec x; memcpy(&x,p,sizeof(x)); return x; }
static inline void store(float *p,Vec x){ memcpy(p,&x,sizeof(x)); }
API int nw_width(void){return L;}
API size_t nw_size(void){return sizeof(Op);}

API void nw_pack(Op *o){
    int n=o->n,k=o->k;
    for(int j=0;j<n;j+=P){
        int len=n-j<P?n-j:P;
        for(int p=0;p<k;p++){
            float *d=o->pack+(size_t)j*k+p*P;
            memcpy(d,o->w+(size_t)p*n+j,len*4);
            if(len<P) memset(d+len,0,(P-len)*4);
        }
    }
}
static inline float relu(float x){return x<0?0:x;}
/* Each depth step loads two vectors shared by R rows. Keep the sums in
   registers until bias, multiplication and optional ReLU are complete. */
static inline __attribute__((always_inline))
void tile(Op *o,int i,int j,int R,int packed){
    int n=o->n,k=o->k,ld=packed?P:n;
    const float *w=o->w+j;
    if(packed) w=o->pack+(size_t)j*k;
    int len=n-j<P?n-j:P;
    float tail[P]={0};
    const float *bias=o->b+j;
    if(len<P){memcpy(tail,bias,len*4);bias=tail;}
    Vec a[8],b[8];
    for(int r=0;r<R;r++){a[r]=load(bias); b[r]=load(bias+L);}
    for(int p=0;p<k;p++){
        Vec v=load(w+(size_t)p*ld),u=load(w+(size_t)p*ld+L);
        #pragma GCC unroll 8
        for(int r=0;r<R;r++){
            float s=o->x[(size_t)(i+r)*k+p];
            a[r]+=v*s; b[r]+=u*s;
        }
    }
    for(int r=0;r<R;r++){
        float *y=o->y+(size_t)(i+r)*n+j;
        float *d=len<P?tail:y;
        store(d,a[r]); store(d+L,b[r]);
        if(o->t) for(int z=0;z<P;z++) d[z]=relu(d[z]);
        if(len<P) memcpy(y,d,len*4);
    }
}
static void plain(Op *o,int start){
    int n=o->n,k=o->k;
    for(int i=0;i<o->m;i++){
        float *restrict y=o->y+(size_t)i*n;
        memcpy(y+start,o->b+start,(n-start)*4);
        for(int p=0;p<k;p++){
            float s=o->x[(size_t)i*k+p];
            const float *w=o->w+(size_t)p*n;
            for(int j=start;j<n;j++) y[j]+=s*w[j];
        }
        if(o->t) for(int j=start;j<n;j++) y[j]=relu(y[j]);
    }
}
static void linear(Op *o){
    if(!o->mode){plain(o,0);return;}
    int m=o->m,n=o->n,end=o->mode==1?n-n%P:n;
    for(int j=0;j<end;j+=P){
        int i=0;
        if(o->mode==1){
            for(;i+4<=m;i+=4) tile(o,i,j,4,0);
            for(;i<m;i++) tile(o,i,j,1,0);
        }else{
            if(o->mode==3)
                for(;i+8<=m;i+=8) tile(o,i,j,8,1);
            for(;i+4<=m;i+=4) tile(o,i,j,4,1);
            for(;i<m;i++) tile(o,i,j,1,1);
        }
    }
    if(end<n) plain(o,end);
}
API void nw_linear(Op *o,int reps,int repack){
    for(int i=0;i<reps;i++){
        if(repack && o->mode>=2) nw_pack(o);
        linear(o);
    }
}
static inline float reduce(Vec v){
    for(int s=L/2;s;s/=2)
        for(int j=0;j<s;j++) v[j]+=v[j+s];
    return v[0];
}
static inline float dot(const float *x,const float *w,int n){
    Vec acc={0}; int i=0;
    for(;i+L<=n;i+=L) acc+=load(x+i)*load(w+i);
    float s=reduce(acc);
    for(;i<n;i++) s+=x[i]*w[i];
    return s;
}
/* C += A @ B. A can be transposed by exchanging its row and depth
   strides. Used by both backward products, without allocating A.T. */
static inline __attribute__((always_inline))
void grad_tile(const float *a,const float *b,float *c,int k,int ar,int ap,
               int bp,int ld,int rows){
    Vec f[8],g[8];
    for(int r=0;r<rows;r++){
        f[r]=load(c+r*ld);
        g[r]=load(c+r*ld+L);
    }
    for(int t=0;t<k;t++){
        Vec v=load(b+t*bp),w=load(b+t*bp+L);
        #pragma GCC unroll 8
        for(int r=0;r<rows;r++){
            float x=a[r*ar+t*ap];
            f[r]+=v*x;
            g[r]+=w*x;
        }
    }
    for(int r=0;r<rows;r++){
        store(c+r*ld,f[r]); store(c+r*ld+L,g[r]);
    }
}
static inline void grad_rows(const float *a,const float *b,float *c,int m,int k,
                             int ar,int ap,int bp,int ld){
    int i=0;
#if L==16
    for(;i+8<=m;i+=8) grad_tile(a+i*ar,b,c+i*ld,k,ar,ap,bp,ld,8);
#endif
    for(;i+4<=m;i+=4) grad_tile(a+i*ar,b,c+i*ld,k,ar,ap,bp,ld,4);
    for(;i<m;i++) grad_tile(a+i*ar,b,c+i*ld,k,ar,ap,bp,ld,1);
}
static void linear_grad(Op *o){
    int m=o->m,k=o->k,n=o->n;
    for(int i=0;i<m;i++){
        float *g=o->dy+(size_t)i*n;
        if(o->t) for(int j=0;j<n;j++) if(o->y[(size_t)i*n+j]<=0) g[j]=0;
        for(int j=0;j<n;j++) o->db[j]+=g[j];
    }
    /* dW = X.T @ dY. Keep output panels in registers across the batch. */
    int j=0;
    for(;j+P<=n;j+=P)
        grad_rows(o->x,o->dy+j,o->dw+j,k,m,1,k,n,n);
    if(j<n) for(int p=0;p<k;p++) for(int i=0;i<m;i++){
        float x=o->x[i*k+p];
        for(int t=j;t<n;t++) o->dw[p*n+t]+=x*o->dy[i*n+t];
    }
    /* dX = dY @ W.T. Transpose only a 128-by-P slice into local storage
       for reuse across a batch. Tiny batches avoid the transpose. */
    int p=0;
    if(m>=12){
        float buf[128*P];
        for(;p+P<=k;p+=P) for(int a=0;a<n;a+=128){
            int len=n-a<128?n-a:128;
            for(int r=0;r<P;r++) for(int t=0;t<len;t++)
                buf[t*P+r]=o->w[(p+r)*n+a+t];
            grad_rows(o->dy+a,buf,o->dx+p,m,len,n,1,P,k);
        }
    }
    for(int i=0;i<m;i++) for(int r=p;r<k;r++)
        o->dx[i*k+r]+=dot(o->dy+i*n,o->w+r*n,n);
}
/* Range reduction for non-positive exponentials. Clamp below -80 where
   contributions are negligible for FP32 gates and normalized probabilities.
   Requires IEEE binary32 and round-to-nearest. */
typedef int32_t IV __attribute__((vector_size(L*4)));
static inline Vec selectv(IV mask,Vec a,Vec b){
    return (Vec)((mask & (IV)a) | (~mask & (IV)b));
}
static inline Vec negative_exp(Vec x){
    const Vec zero={0};
    x=selectv(x < -80.f,zero-80.f,x);
    IV nan=x!=x;
    x=selectv(nan,zero,x);
    Vec f=x*1.44269504089f;
    Vec m=(f+12582912.f)-12582912.f;
    Vec r=(x-m*0.693359375f)+m*0.00021219444005469f;
    Vec val=1.f+r*(1.f+r*(0.5f+r*(0.1666666716f+r*(0.0416666679f+
            r*(0.0083333338f+r*(0.0013888889f+r*0.0001984127f))))));
    IV exponent=(__builtin_convertvector(m,IV)+127)<<23;
    return selectv(nan,zero+NAN,val*(Vec)exponent);
}
static inline Vec vsig(Vec a){
    IV neg=a<0.f;
    Vec v=negative_exp(selectv(neg,a,-a));
    return selectv(neg,v,((Vec){0})+1.f)/(1.f+v);
}
static inline Vec vtanh(Vec a){
    IV neg=a<0.f;
    Vec u=selectv(neg,a,-a);
    Vec v=negative_exp(2.f*u);
    Vec h=(1.f-v)/(1.f+v);
    Vec t=a*a;
    Vec small=a*(1.f+t*(-0.33333333f+t*0.13333333f));
    return selectv(u > -0.05f,small,selectv(neg,-h,h));
}
static inline float vsum(Vec v){
    float sum=0;
    for(int i=0;i<L;i++) sum+=v[i];
    return sum;
}
static inline float sigmoid(float x){return 1.f/(1.f+expf(-x));}
static void activate(Op *o,int back){
    for(int i=0;i<o->m;i++){
        size_t off=(size_t)i*o->n;
        float *x=o->x+off,*y=o->y+off,*g=o->dy+off,*d=o->dx+off;
        if(o->t==6){
            float s=0;
            if(back){
                s=dot(y,g,o->n);
                for(int j=0;j<o->n;j++) d[j]+=y[j]*(g[j]-s);
            }else{
                float mx=x[0];
                for(int j=1;j<o->n;j++) if(x[j]>mx) mx=x[j];
                for(int j=0;j<o->n;j++) s+=(y[j]=expf(x[j]-mx));
                for(int j=0;j<o->n;j++) y[j]/=s;
            }
            continue;
        }
        for(int j=0;j<o->n;j++){
            float a=x[j],f=0,h=0;
            switch(o->t){
                case 1:f=relu(a);h=a>0;break;
                case 2:f=back?y[j]:tanhf(a);h=1-f*f;break;
                case 3:f=back?y[j]:sigmoid(a);h=f*(1-f);break;
                case 4:{float s=sigmoid(a); f=a*s; h=s+a*s*(1-s);break;}
                case 5:{float s=0.5f*(1+erff(a*0.7071067812f)); f=a*s;
                        h=s+a*0.3989422804f*expf(-0.5f*a*a);break;}
                case 7:h=a>0?1:0.01f; f=h*a;break;
            }
            if(back) d[j]+=g[j]*h; else y[j]=f;
        }
    }
}
/* Last-axis batch normalization. state holds moving mean and variance.
   aux stores inverse standard deviation and standardized activations. */
static void norm(Op *o,int train,int back){
    int m=o->m,n=o->n;
    if(!train && !back){
        float *scale=o->aux,*bias=o->aux+n;
        for(int j=0;j<n;j++){
            scale[j]=o->w[j]/sqrtf(o->state[n+j]+1e-5f);
            bias[j]=o->b[j]-scale[j]*o->state[j];
        }
        for(int i=0;i<m;i++){
            const float *x=o->x+i*n;
            float *restrict y=o->y+i*n;
            for(int j=0;j<n;j++) y[j]=scale[j]*x[j]+bias[j];
        }
        return;
    }
    for(int j=0;j<n;j++){
        float *z=o->aux+n;
        if(back){
            float a=0,b=0;
            for(int i=0;i<m;i++){
                size_t l=(size_t)i*n+j;
                a+=o->dy[l]; b+=o->dy[l]*z[l];
            }
            o->db[j]+=a; o->dw[j]+=b;
            for(int i=0;i<m;i++){
                size_t l=(size_t)i*n+j;
                o->dx[l]+=o->w[j]*o->aux[j]*(o->dy[l]-(a+b*z[l])/m);
            }
        }else{
            double mean=o->state[j],var=o->state[n+j];
            if(train){
                mean=var=0;
                for(int i=0;i<m;i++) mean+=o->x[(size_t)i*n+j];
                mean/=m;
                for(int i=0;i<m;i++){
                    double a=o->x[(size_t)i*n+j]-mean;
                    var+=a*a;
                }
                var/=m;
                o->state[j]=0.9f*o->state[j]+0.1f*mean;
                o->state[n+j]=0.9f*o->state[n+j]+0.1f*var*(m>1?(double)m/(m-1):1);
            }
            float inv=o->aux[j]=1.f/sqrtf((float)var+1e-5f);
            for(int i=0;i<m;i++){
                size_t l=(size_t)i*n+j;
                z[l]=(o->x[l]-mean)*inv;
                o->y[l]=z[l]*o->w[j]+o->b[j];
            }
        }
    }
}
/* Lower NHWC patches to rows. Reverse scatters overlapping gradients. */
static void patches(Op *o,int back){
    int B=o->m,H=o->k,W=o->n,C=o->t,K=o->u,S=o->v,pad=o->mode;
    int oh=(H+2*pad-K)/S+1,ow=(W+2*pad-K)/S+1;
    size_t j=0;
    for(int b=0;b<B;b++) for(int r=0;r<oh;r++) for(int c=0;c<ow;c++)
        for(int a=0;a<K;a++) for(int d=0;d<K;d++,j+=C){
            int h=r*S+a-pad,w=c*S+d-pad;
            if(h<0||h>=H||w<0||w>=W){
                if(!back) memset(o->y+j,0,C*4);
                continue;
            }
            size_t i=(((size_t)b*H+h)*W+w)*C;
            if(back) for(int f=0;f<C;f++) o->dx[i+f]+=o->dy[j+f];
            else memcpy(o->y+j,o->x+i,C*4);
        }
}
static void swap_axes(Op *o,int back){
    for(int i=0;i<o->m;i++) for(int j=0;j<o->k;j++){
        size_t a=((size_t)i*o->k+j)*o->n,b=((size_t)j*o->m+i)*o->n;
        if(back) for(int p=0;p<o->n;p++) o->dx[a+p]+=o->dy[b+p];
        else memcpy(o->y+b,o->x+a,o->n*4);
    }
}
/* Two fused gate projections, x and recurrent w. GRU uses reset-after.
   Gate order: r,z,n or i,f,g,o. */
static void step(Op *o,int back){
    int H=o->n,G=o->t;
    for(int i=0;i<o->m;i++){
        int j=0;
        if(!back) for(;j+L<=H;j+=L){
            size_t q=(size_t)i*H+j,p=(size_t)i*G*H+j;
            const float *x=o->x+p,*w=o->w+p;
            float *s=o->aux+p;
            Vec g=load(x)+load(w);
            if(G==1){store(o->y+q,vtanh(g));continue;}
            Vec a=vsig(g),b=vsig(load(x+H)+load(w+H));
            store(s,a); store(s+H,b);
            Vec v=vtanh(load(x+2*H)+(G==3?a*load(w+2*H):load(w+2*H)));
            store(s+2*H,v);
            if(G==3) store(o->y+q,(1.f-b)*v+b*load(o->b+q));
            else{
                Vec z=vsig(load(x+3*H)+load(w+3*H));
                Vec c=b*load(o->state+q)+a*v;
                store(s+3*H,z); store(o->next+q,c);
                store(o->y+q,z*vtanh(c));
            }
        }
        for(;j<H;j++){
        size_t q=(size_t)i*H+j,p=(size_t)i*G*H+j;
        const float *x=o->x+p,*w=o->w+p;
        float *dx=o->dx+p,*dw=o->dw+p,*s=o->aux+p;
        if(!back){
            if(G==1){o->y[q]=tanhf(x[0]+w[0]);continue;}
            float a=s[0]=sigmoid(x[0]+w[0]), b=s[H]=sigmoid(x[H]+w[H]);
            if(G==3){
                float v=s[2*H]=tanhf(x[2*H]+a*w[2*H]);
                o->y[q]=(1-b)*v+b*o->b[q];
            }else{
                float v=s[2*H]=tanhf(x[2*H]+w[2*H]);
                float z=s[3*H]=sigmoid(x[3*H]+w[3*H]);
                o->next[q]=b*o->state[q]+a*v;
                o->y[q]=z*tanhf(o->next[q]);
            }
        }else{
            float g=o->dy[q];
            if(G==1){
                float d=g*(1-o->y[q]*o->y[q]); dx[0]+=d; dw[0]+=d;continue;
            }
            float a=s[0],b=s[H],v=s[2*H],da,db,dv;
            if(G==3){
                dv=g*(1-b)*(1-v*v);
                da=dv*w[2*H]*a*(1-a);
                db=g*(o->b[q]-v)*b*(1-b);
                o->db[q]+=g*b;
                dw[2*H]+=dv*a;
            }else{
                float z=s[3*H],u=tanhf(o->next[q]);
                float dc=o->dn[q]+g*z*(1-u*u),dz=g*u*z*(1-z);
                da=dc*v*a*(1-a); db=dc*o->state[q]*b*(1-b);
                dv=dc*a*(1-v*v);
                o->ds[q]+=dc*b;
                dx[3*H]+=dz; dw[3*H]+=dz; dw[2*H]+=dv;
            }
            dx[0]+=da;dw[0]+=da;dx[H]+=db;dw[H]+=db;dx[2*H]+=dv;
        }
    }
    }
}
/* Interleaved heads in [batch,time,model]. Cache probabilities for backward. */
static void attention(Op *o,int back){
    int T=o->k,D=o->n,H=o->t,d=D/H;
    float scale=1.f/sqrtf((float)d);
    for(int b=0;b<o->m;b++) for(int h=0;h<H;h++) for(int i=0;i<T;i++){
        size_t base=(size_t)b*T*D+h*d, a=base+(size_t)i*D;
        float *prob=o->aux+(((size_t)b*H+h)*T+i)*T;
        int len=o->u?i+1:T;
        if(!back){
            float mx=-INFINITY,sum=0;
            for(int j=0;j<len;j++){
                const float *key=o->w+base+(size_t)j*D;
                float val=prob[j]=(d==P?dot(o->x+a,key,P):dot(o->x+a,key,d))*scale;
                if(val>mx) mx=val;
            }
            int u=0;
            Vec vs={0};
            for(;u+L<=len;u+=L){
                Vec e=negative_exp(load(prob+u)-mx);
                vs+=e; store(prob+u,e);
            }
            sum=vsum(vs);
            for(;u<len;u++) sum+=(prob[u]=expf(prob[u]-mx));
            if(d==P){
                Vec y0={0},y1={0};
                float inv=1.f/sum;
                for(int j=0;j<len;j++){
                    float z=(prob[j]*=inv);
                    const float *v=o->b+base+(size_t)j*D;
                    y0+=load(v)*z; y1+=load(v+L)*z;
                }
                store(o->y+a,y0); store(o->y+a+L,y1);
                continue;
            }
            memset(o->y+a,0,d*4);
            for(int j=0;j<len;j++){
                float s=(prob[j]/=sum);
                const float *v=o->b+base+(size_t)j*D;
                for(int r=0;r<d;r++) o->y[a+r]+=s*v[r];
            }
        }else{
            float avg=dot(o->dy+a,o->y+a,d);
            for(int j=0;j<len;j++){
                size_t l=base+(size_t)j*D;
                float ds=scale*prob[j]*(dot(o->dy+a,o->b+l,d)-avg);
                for(int r=0;r<d;r++){
                    o->dx[a+r]+=ds*o->w[l+r];
                    o->dw[l+r]+=ds*o->x[a+r];
                    o->db[l+r]+=prob[j]*o->dy[a+r];
                }
            }
        }
    }
}
API void nw_run(Op *ops,int count,int train,int backward){
    for(int i=0;i<count;i++){
        Op *o=ops+(backward?count-1-i:i);
        switch(o->kind){
            case 1: if(backward) linear_grad(o); else linear(o);break;
            case 2: activate(o,backward);break;
            case 3: norm(o,train,backward);break;
            case 4: patches(o,backward);break;
            case 5: swap_axes(o,backward);break;
            case 6: step(o,backward);break;
            case 7: attention(o,backward);break;
        }
    }
}
API void nw_sgd(float *x,const float *g,size_t n,float rate){
    for(size_t i=0;i<n;i++) x[i]-=rate*g[i];
}

/* SGD, Adagrad, RMSprop, Adam and AdamW. bc = 1-beta^step. */
API void nw_update(float *restrict x,const float *restrict g,
                   float *restrict m,float *restrict v,size_t n,
                   int kind,float lr,float b1,float b2,float eps,
                   float decay,float bc1,float bc2,int nesterov){
    if(kind==0){
        for(size_t i=0;i<n;i++){
            m[i]=b1*m[i]+g[i];
            x[i]-=lr*(nesterov?g[i]+b1*m[i]:m[i]);
        }
    }else if(kind==1){
        for(size_t i=0;i<n;i++){
            v[i]+=g[i]*g[i];
            x[i]-=lr*g[i]/(sqrtf(v[i])+eps);
        }
    }else if(kind==2){
        for(size_t i=0;i<n;i++){
            v[i]=b2*v[i]+(1.f-b2)*g[i]*g[i];
            m[i]=b1*m[i]+g[i]/(sqrtf(v[i])+eps);
            x[i]-=lr*m[i];
        }
    }else{
        for(size_t i=0;i<n;i++){
            m[i]=b1*m[i]+(1.f-b1)*g[i];
            v[i]=b2*v[i]+(1.f-b2)*g[i]*g[i];
            if(kind==4) x[i]*=1.f-lr*decay;
            x[i]-=(lr/bc1)*m[i]/(sqrtf(v[i]/bc2)+eps);
        }
    }
}
